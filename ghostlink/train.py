"""Training utilities for neural models and tree/linear baselines."""
from __future__ import annotations

import random
from dataclasses import dataclass

import numpy as np
import torch
import torch.nn.functional as F
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score
from sklearn.preprocessing import StandardScaler
from torch_geometric.utils import to_undirected
from xgboost import XGBClassifier

from .data import TEST_STEPS, TRAIN_STEPS, VAL_STEPS
from .models import NodeClassifier

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def standardize(x: np.ndarray, fit_idx: np.ndarray) -> np.ndarray:
    scaler = StandardScaler().fit(x[fit_idx])
    return np.clip(scaler.transform(x), -10, 10).astype(np.float32)


@dataclass
class GNNConfig:
    hidden: int = 128
    layers: int = 2
    dropout: float = 0.3
    lr: float = 5e-3
    weight_decay: float = 5e-4
    epochs: int = 300
    patience: int = 40
    class_weighting: bool = True


def _csr(rows, cols, vals, n):
    m = torch.sparse_coo_tensor(torch.stack([rows, cols]), vals, (n, n)).coalesce()
    return m.to_sparse_csr()


class GraphTensors:
    """Features, edges and (lazily built) normalised propagation operators on the GPU.

    Elliptic has no edges between different time steps, so the induced subgraph
    of any set of time steps is *exactly* the part of the graph a node can see.
    ``induced`` exploits this to train on the training steps only, which gives
    identical results to full-graph training at a fraction of the memory.
    """

    def __init__(self, x, edge_index: np.ndarray, y: np.ndarray, timestep: np.ndarray):
        self.x = torch.as_tensor(x, dtype=torch.float32, device=DEVICE)
        self.n = self.x.shape[0]
        self.edge_index_np = edge_index
        self.timestep = timestep
        self.y_np = y
        self.y = torch.as_tensor(np.where(y < 0, 0, y), dtype=torch.long, device=DEVICE)
        self.edge_directed = torch.as_tensor(edge_index, dtype=torch.long, device=DEVICE)
        self._undirected = None
        self._ops = {}
        self._subs = {}

    @property
    def edge_undirected(self):
        if self._undirected is None:
            self._undirected = to_undirected(self.edge_directed, num_nodes=self.n)
        return self._undirected

    def _pair(self, rows, cols, vals):
        return _csr(rows, cols, vals, self.n), _csr(cols, rows, vals, self.n)

    def op(self, name: str):
        if name not in self._ops:
            n = self.n
            src, dst = self.edge_directed
            ones = torch.ones(src.numel(), device=DEVICE)
            if name == "in_mean":      # P_in[v, u] = 1 / in_deg(v)   (who funded v)
                deg = torch.bincount(dst, minlength=n).float().clamp(min=1)
                self._ops[name] = self._pair(dst, src, ones / deg[dst])
            elif name == "out_mean":   # P_out[v, w] = 1 / out_deg(v) (whom v paid)
                deg = torch.bincount(src, minlength=n).float().clamp(min=1)
                self._ops[name] = self._pair(src, dst, ones / deg[src])
            elif name == "mean":       # undirected mean (GraphSAGE)
                r, c = self.edge_undirected[1], self.edge_undirected[0]
                deg = torch.bincount(r, minlength=n).float().clamp(min=1)
                self._ops[name] = self._pair(r, c, 1.0 / deg[r])
            elif name == "gcn":        # D^-1/2 (U + I) D^-1/2
                r, c = self.edge_undirected[1], self.edge_undirected[0]
                loop = torch.arange(n, device=DEVICE)
                r2, c2 = torch.cat([r, loop]), torch.cat([c, loop])
                deg = torch.bincount(r2, minlength=n).float()
                self._ops[name] = self._pair(r2, c2, deg[r2].rsqrt() * deg[c2].rsqrt())
            else:
                raise KeyError(name)
        return self._ops[name]

    def induced(self, steps):
        """Subgraph on the given time steps -> (subgraph, global->local index map)."""
        key = tuple(sorted(int(s) for s in steps))
        if key not in self._subs:
            nodes = np.where(np.isin(self.timestep, key))[0]
            local = np.full(self.n, -1, dtype=np.int64)
            local[nodes] = np.arange(len(nodes))
            ei = self.edge_index_np
            keep = (local[ei[0]] >= 0) & (local[ei[1]] >= 0)
            sub = GraphTensors(self.x[torch.as_tensor(nodes, device=DEVICE)], local[ei[:, keep]],
                               self.y_np[nodes], self.timestep[nodes])
            self._subs[key] = (sub, local, nodes)
        return self._subs[key]


def train_neural(kind: str, gt: GraphTensors, train_idx: np.ndarray, val_idx: np.ndarray,
                 y: np.ndarray, seed: int, cfg: GNNConfig = GNNConfig()):
    """Full-batch training with early stopping on validation AUPRC.

    Returns (probability of 'illicit' for every node, hidden embeddings, history).
    """
    set_seed(seed)
    model = NodeClassifier(kind, gt.x.shape[1], cfg.hidden, cfg.layers, cfg.dropout).to(DEVICE)
    opt = torch.optim.Adam(model.parameters(), lr=cfg.lr, weight_decay=cfg.weight_decay)

    g_tr, loc_tr, _ = gt.induced(np.unique(gt.timestep[train_idx]))
    g_va, loc_va, _ = gt.induced(np.unique(gt.timestep[val_idx]))
    tr = torch.as_tensor(loc_tr[train_idx], device=DEVICE)
    va = torch.as_tensor(loc_va[val_idx], device=DEVICE)
    y_tr = g_tr.y[tr]
    y_va = y[val_idx]
    if cfg.class_weighting:
        counts = torch.bincount(y_tr, minlength=2).float()
        weight = counts.sum() / (2 * counts)
    else:
        weight = None

    best, best_state, wait, history = -1.0, None, 0, []
    for epoch in range(cfg.epochs):
        model.train()
        opt.zero_grad()
        out = model(g_tr.x, g_tr)
        loss = F.cross_entropy(out[tr], y_tr, weight=weight)
        loss.backward()
        opt.step()

        model.eval()
        with torch.no_grad():
            p_val = torch.softmax(model(g_va.x, g_va)[va], 1)[:, 1].cpu().numpy()
        ap = average_precision_score(y_va, p_val)
        history.append((epoch, float(loss), ap))
        if ap > best:
            best, wait = ap, 0
            best_state = {k: v.detach().clone() for k, v in model.state_dict().items()}
        else:
            wait += 1
            if wait >= cfg.patience:
                break

    model.load_state_dict(best_state)
    model.eval()
    prob = np.zeros(gt.n, dtype=np.float32)
    emb = np.zeros((gt.n, cfg.hidden), dtype=np.float32)
    with torch.no_grad():
        for steps in (TRAIN_STEPS, VAL_STEPS, TEST_STEPS):   # disjoint cover of all 49 steps
            sub, _, nodes = gt.induced(steps)
            h = model.embed(sub.x, sub)
            prob[nodes] = torch.softmax(model.head(h), 1)[:, 1].cpu().numpy()
            emb[nodes] = h.cpu().numpy()
    return prob, emb, history


# ----------------------------------------------------------------------------
# Feature-only baselines
# ----------------------------------------------------------------------------

def make_xgb(seed: int, n_estimators: int = 600) -> XGBClassifier:
    return XGBClassifier(n_estimators=n_estimators, max_depth=6, learning_rate=0.05, subsample=0.8,
                         colsample_bytree=0.8, min_child_weight=1, tree_method="hist",
                         device="cpu", n_jobs=-1, random_state=seed,
                         eval_metric="aucpr", early_stopping_rounds=50, verbosity=0)


def fit_xgb(x, y, train_idx, val_idx, seed):
    clf = make_xgb(seed)
    clf.fit(x[train_idx], y[train_idx], eval_set=[(x[val_idx], y[val_idx])], verbose=False)
    return clf.predict_proba(x)[:, 1], clf


def fit_rf(x, y, train_idx, seed):
    clf = RandomForestClassifier(n_estimators=100, max_features=50, n_jobs=-1, random_state=seed)
    clf.fit(x[train_idx], y[train_idx])
    return clf.predict_proba(x)[:, 1], clf


def fit_lr(x, y, train_idx, seed):
    xs = standardize(x, train_idx)
    clf = LogisticRegression(max_iter=3000, C=1.0, random_state=seed)
    clf.fit(xs[train_idx], y[train_idx])
    return clf.predict_proba(xs)[:, 1], clf
