"""Elliptic Bitcoin transaction graph: loading, temporal splits and graph features.

The Elliptic dataset (Weber et al., 2019) contains 203,769 Bitcoin transactions
(nodes) and 234,355 directed payment flows (edges) spread over 49 time steps.
Each transaction has 93 *local* features (its own inputs/outputs, fees, volume,
...) and 72 *aggregated* features that summarise its one-hop neighbourhood.
About 2% of the transactions are labelled illicit, 21% licit, the rest unknown.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
import pandas as pd
import scipy.sparse as sp

ROOT = Path(__file__).resolve().parents[1]
DATA_DIR = ROOT / "data" / "elliptic"

TRAIN_STEPS = range(1, 30)   # 1..29  -> training
VAL_STEPS = range(30, 35)    # 30..34 -> validation (early stopping, threshold)
TEST_STEPS = range(35, 50)   # 35..49 -> held-out test (future)
N_LOCAL = 93
N_AGG = 72


@dataclass
class TxGraph:
    """Container for the transaction graph and everything derived from it."""

    x_local: np.ndarray          # [N, 93]
    x_agg: np.ndarray            # [N, 72]
    y: np.ndarray                # [N]  1 = illicit, 0 = licit, -1 = unknown
    timestep: np.ndarray         # [N]  1..49
    edge_index: np.ndarray       # [2, E] directed money flow src -> dst
    tx_id: np.ndarray            # [N]
    struct: np.ndarray | None = None
    struct_names: list[str] = field(default_factory=list)

    @property
    def num_nodes(self) -> int:
        return len(self.y)

    def features(self, feature_set: str) -> np.ndarray:
        """LF = local features only, AF = local + neighbour-aggregated features."""
        if feature_set == "LF":
            return self.x_local
        if feature_set == "AF":
            return np.hstack([self.x_local, self.x_agg])
        raise ValueError(feature_set)

    def split_idx(self, steps) -> np.ndarray:
        mask = np.isin(self.timestep, list(steps)) & (self.y >= 0)
        return np.where(mask)[0]

    @property
    def train_idx(self) -> np.ndarray:
        return self.split_idx(TRAIN_STEPS)

    @property
    def val_idx(self) -> np.ndarray:
        return self.split_idx(VAL_STEPS)

    @property
    def test_idx(self) -> np.ndarray:
        return self.split_idx(TEST_STEPS)


def load_elliptic(data_dir: Path = DATA_DIR) -> TxGraph:
    """Load the raw Elliptic CSVs (cached to .npz after the first call)."""
    cache = data_dir / "ghostlink_cache.npz"
    if cache.exists():
        z = np.load(cache)
        g = TxGraph(z["x_local"], z["x_agg"], z["y"], z["timestep"], z["edge_index"], z["tx_id"])
    else:
        raw = data_dir / "raw"
        if not (raw / "elliptic_txs_features.csv").exists():
            # PyG hosts a mirror of the dataset; this downloads the three CSVs.
            from torch_geometric.datasets import EllipticBitcoinDataset
            EllipticBitcoinDataset(str(data_dir))
        feats = pd.read_csv(raw / "elliptic_txs_features.csv", header=None)
        classes = pd.read_csv(raw / "elliptic_txs_classes.csv")
        edges = pd.read_csv(raw / "elliptic_txs_edgelist.csv")

        tx_id = feats[0].to_numpy()
        timestep = feats[1].to_numpy().astype(np.int64)
        x_local = feats.iloc[:, 2:2 + N_LOCAL].to_numpy(np.float32)   # drop txId + time step
        x_agg = feats.iloc[:, 2 + N_LOCAL:].to_numpy(np.float32)
        assert x_agg.shape[1] == N_AGG, x_agg.shape

        cls = classes.set_index("txId").loc[tx_id, "class"].astype(str).to_numpy()
        y = np.full(len(tx_id), -1, dtype=np.int64)
        y[cls == "1"] = 1
        y[cls == "2"] = 0

        pos = pd.Series(np.arange(len(tx_id)), index=tx_id)
        edge_index = np.vstack([pos.loc[edges["txId1"]].to_numpy(),
                                pos.loc[edges["txId2"]].to_numpy()]).astype(np.int64)
        np.savez_compressed(cache, x_local=x_local, x_agg=x_agg, y=y, timestep=timestep,
                            edge_index=edge_index, tx_id=tx_id)
        g = TxGraph(x_local, x_agg, y, timestep, edge_index, tx_id)

    g.struct, g.struct_names = structural_features(g.edge_index, g.num_nodes)
    return g


# ----------------------------------------------------------------------------
# Graph structure
# ----------------------------------------------------------------------------

def adjacency(edge_index: np.ndarray, n: int) -> sp.csr_matrix:
    """Directed adjacency A[u, v] = 1 if money flows u -> v."""
    a = sp.csr_matrix((np.ones(edge_index.shape[1], np.float32), (edge_index[0], edge_index[1])), shape=(n, n))
    a.data[:] = 1.0
    return a


def undirected(a: sp.csr_matrix) -> sp.csr_matrix:
    u = (a + a.T).tocsr()
    u.data[:] = 1.0
    u.setdiag(0)
    u.eliminate_zeros()
    return u


def pagerank(a: sp.csr_matrix, d: float = 0.85, iters: int = 100, tol: float = 1e-10) -> np.ndarray:
    n = a.shape[0]
    out_deg = np.asarray(a.sum(1)).ravel()
    inv = np.divide(1.0, out_deg, out=np.zeros_like(out_deg), where=out_deg > 0)
    p = sp.diags(inv) @ a                       # row-stochastic where out_deg > 0
    r = np.full(n, 1.0 / n)
    dangling = out_deg == 0
    for _ in range(iters):
        r_new = d * (p.T @ r) + d * r[dangling].sum() / n + (1 - d) / n
        if np.abs(r_new - r).sum() < tol:
            r = r_new
            break
        r = r_new
    return r * n                                # 1.0 = average importance


def structural_features(edge_index: np.ndarray, n: int):
    """Label-free structural descriptors of every transaction."""
    a = adjacency(edge_index, n)
    u = undirected(a)
    in_deg = np.asarray(a.sum(0)).ravel()
    out_deg = np.asarray(a.sum(1)).ravel()
    deg = np.asarray(u.sum(1)).ravel()
    two_hop = (u @ u).tocsr()
    two_hop.data[:] = 1.0
    two_hop.setdiag(0)
    two_hop.eliminate_zeros()
    reach2 = np.asarray(two_hop.sum(1)).ravel()
    tri = np.asarray((u @ u).multiply(u).sum(1)).ravel() / 2.0
    clust = np.divide(2 * tri, deg * (deg - 1), out=np.zeros_like(deg), where=deg > 1)
    pr = pagerank(a)
    feats = np.vstack([np.log1p(in_deg), np.log1p(out_deg), np.log1p(deg), np.log1p(reach2),
                       clust, np.log1p(pr)]).T.astype(np.float32)
    names = ["log_in_degree", "log_out_degree", "log_degree", "log_2hop_reach", "clustering", "log_pagerank"]
    return feats, names


def timestep_folds(g: TxGraph, k: int = 5) -> list[np.ndarray]:
    """Split the training time steps into k contiguous blocks (for cross-fitting)."""
    steps = np.array(list(TRAIN_STEPS))
    return [blk for blk in np.array_split(steps, k)]


def class_balance(g: TxGraph) -> pd.DataFrame:
    rows = []
    for t in range(1, 50):
        m = g.timestep == t
        rows.append({"timestep": t, "illicit": int((g.y[m] == 1).sum()), "licit": int((g.y[m] == 0).sum()),
                     "unknown": int((g.y[m] == -1).sum())})
    return pd.DataFrame(rows)
