"""GhostLink: exposing camouflaged ("ghost") fraud through transaction links.

Three stages:

1. **Relational encoder (cross-fitted).**  A direction-aware GraphSAGE
   (``DirSAGE``) is trained on k-1 blocks of training time steps and scores the
   held-out block, so every training transaction receives an *out-of-fold*
   suspicion score s_v that never saw its own label.  Validation/test nodes get
   the average score of the k fold models.

2. **Link evidence.**  Suspicion is propagated along the money flow: for each
   transaction we compute the mean and max suspicion of the transactions that
   funded it (in-neighbours) and that it paid into (out-neighbours), plus the
   mean suspicion of its 2-hop neighbourhood.  Label-free structural
   descriptors (degree, 2-hop reach, clustering, PageRank) are added.

3. **Fusion.**  Gradient-boosted trees (XGBoost) combine the transaction's own
   features with its link evidence.  The decision threshold is chosen on the
   validation time steps.

A transaction that looks normal on its own (a "ghost") can still be flagged
when its links point to suspicious activity.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import scipy.sparse as sp
import torch
from torch_geometric.utils import scatter

from .data import TxGraph, adjacency, timestep_folds, undirected
from .train import GNNConfig, GraphTensors, fit_xgb, train_neural


@dataclass
class GhostLinkConfig:
    encoder: str = "dirsage"        # dirsage | sage | gcn | gat | xgb | none
    use_propagation: bool = True
    use_structure: bool = True
    use_own_score: bool = True
    folds: int = 5
    class_weighting: bool = True


def _logit(p: np.ndarray) -> np.ndarray:
    p = np.clip(p, 1e-6, 1 - 1e-6)
    return np.log(p / (1 - p))


def cross_fitted_scores(g: TxGraph, x: np.ndarray, gt: GraphTensors | None, cfg: GhostLinkConfig,
                        seed: int, progress=None) -> np.ndarray:
    """Out-of-fold suspicion score for every node (labelled or not).

    ``progress(k, K)`` is called after each fold (used by the live demo).
    """
    train_idx, val_idx = g.train_idx, g.val_idx
    score = np.zeros(g.num_nodes, dtype=np.float64)
    future = g.timestep >= 30
    future_acc = np.zeros(g.num_nodes)
    blocks = timestep_folds(g, cfg.folds)
    for k, blk in enumerate(blocks):
        in_blk = np.isin(g.timestep, blk)
        fit_idx = train_idx[~in_blk[train_idx]]
        if cfg.encoder == "xgb":
            prob, _ = fit_xgb(x, g.y, fit_idx, val_idx, seed + 100 * k)
        else:
            gcfg = GNNConfig(class_weighting=cfg.class_weighting)
            prob, _, _ = train_neural(cfg.encoder, gt, fit_idx, val_idx, g.y, seed + 100 * k, gcfg)
        score[in_blk] = prob[in_blk]
        future_acc[future] += prob[future] / len(blocks)
        if progress is not None:
            progress(k + 1, len(blocks))
    score[future] = future_acc[future]
    return score


def propagate(score: np.ndarray, g: TxGraph) -> tuple[np.ndarray, list[str]]:
    """Aggregate neighbour suspicion along incoming / outgoing money flow."""
    n = g.num_nodes
    s = torch.as_tensor(_logit(score), dtype=torch.float32)
    src, dst = torch.as_tensor(g.edge_index[0]), torch.as_tensor(g.edge_index[1])
    floor = float(s.min())

    def agg(values_from, index_to, reduce):
        out = scatter(s[values_from], index_to, dim=0, dim_size=n, reduce=reduce)
        cnt = scatter(torch.ones_like(s[values_from]), index_to, dim=0, dim_size=n, reduce="sum")
        out[cnt == 0] = floor if reduce == "max" else 0.0  # no neighbour -> "not suspicious"
        return out.numpy()

    in_mean, in_max = agg(src, dst, "mean"), agg(src, dst, "max")      # who funded me
    out_mean, out_max = agg(dst, src, "mean"), agg(dst, src, "max")    # whom I paid

    u = undirected(adjacency(g.edge_index, n))
    two = (u + u @ u).tocsr()           # everything within two hops
    two.data[:] = 1.0
    two.setdiag(0)
    two.eliminate_zeros()
    deg2 = np.asarray(two.sum(1)).ravel()
    hop2_mean = np.divide(two @ s.numpy(), deg2, out=np.zeros(n, np.float32), where=deg2 > 0)
    hop2_max_frac = np.divide(two @ (score > 0.5).astype(np.float32), deg2, out=np.zeros(n, np.float32),
                              where=deg2 > 0)
    feats = np.vstack([in_mean, in_max, out_mean, out_max, hop2_mean, hop2_max_frac]).T.astype(np.float32)
    names = ["susp_in_mean", "susp_in_max", "susp_out_mean", "susp_out_max", "susp_2hop_mean",
             "susp_2hop_frac_flagged"]
    return feats, names


def run_ghostlink(g: TxGraph, feature_set: str, seed: int, cfg: GhostLinkConfig = GhostLinkConfig(),
                  gt: GraphTensors | None = None, score: np.ndarray | None = None):
    """Returns (probability for every node, fused feature names, booster, raw suspicion score).

    ``score`` may be passed in to reuse cross-fitted encoder scores across ablations.
    """
    x = g.features(feature_set)
    blocks, names = [x], [f"{feature_set}_{i}" for i in range(x.shape[1])]
    if cfg.encoder != "none":
        if score is None:
            score = cross_fitted_scores(g, x, gt, cfg, seed)
        # one score, or several scores from different encoders (dual-encoder variant)
        scores = score if isinstance(score, (list, tuple)) else [score]
        for j, sc in enumerate(scores):
            tag = "" if len(scores) == 1 else f"_e{j + 1}"
            if cfg.use_own_score:
                blocks.append(_logit(sc)[:, None].astype(np.float32))
                names.append(f"susp_self{tag}")
            if cfg.use_propagation:
                pf, pn = propagate(sc, g)
                blocks.append(pf)
                names += [f"{n}{tag}" for n in pn]
    if cfg.use_structure:
        blocks.append(g.struct)
        names += g.struct_names
    fused = np.hstack(blocks).astype(np.float32)
    prob, booster = fit_xgb(fused, g.y, g.train_idx, g.val_idx, seed)
    return prob, names, booster, score
