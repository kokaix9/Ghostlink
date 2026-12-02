"""Neural models: a feature-only MLP and four message-passing GNNs.

All graph models share one skeleton (2 message-passing layers, hidden size 128,
LayerNorm + ReLU, dropout, linear classifier), so that differences in
performance come from *how relationships are used*, not from model capacity.

GCN, GraphSAGE and DirSAGE are written with pre-normalised sparse adjacency
matrices (``torch.sparse.mm``), which is mathematically identical to the
scatter-based PyTorch Geometric layers but ~15x faster on our hardware.
GAT uses the reference ``torch_geometric.nn.GATConv``.

Notation (A[u, v] = 1 if money flows u -> v, U = A + A^T binarised):
    GCN      h' = D^-1/2 (U + I) D^-1/2 h W
    SAGE     h' = W_self h + W_nb  (D_U^-1 U) h
    DirSAGE  h' = W_self h + W_in  (D_in^-1 A^T) h + W_out (D_out^-1 A) h
"""
from __future__ import annotations

import torch
import torch.nn.functional as F
from torch import nn
from torch_geometric.nn import GATConv


class _SpMM(torch.autograd.Function):
    """y = P @ x with a cached transpose for a fast backward pass."""

    @staticmethod
    def forward(ctx, p, p_t, x):
        ctx.p_t = p_t
        return torch.sparse.mm(p, x)

    @staticmethod
    def backward(ctx, grad):
        return None, None, torch.sparse.mm(ctx.p_t, grad)


def spmm(op, x):
    p, p_t = op
    return _SpMM.apply(p, p_t, x)


class GCNLayer(nn.Module):
    def __init__(self, d_in, d_out):
        super().__init__()
        self.lin = nn.Linear(d_in, d_out)

    def forward(self, x, graph):
        return spmm(graph.op("gcn"), self.lin(x))


class SAGELayer(nn.Module):
    def __init__(self, d_in, d_out):
        super().__init__()
        self.lin_self = nn.Linear(d_in, d_out)
        self.lin_nb = nn.Linear(d_in, d_out, bias=False)

    def forward(self, x, graph):
        return self.lin_self(x) + spmm(graph.op("mean"), self.lin_nb(x))


class DirSAGELayer(nn.Module):
    """Direction-aware GraphSAGE layer (the GhostLink encoder).

    Where the money came from (predecessors) and where it went (successors)
    carry different evidence, so each direction gets its own weight matrix.
    """

    def __init__(self, d_in, d_out):
        super().__init__()
        self.lin_self = nn.Linear(d_in, d_out)
        self.lin_in = nn.Linear(d_in, d_out, bias=False)
        self.lin_out = nn.Linear(d_in, d_out, bias=False)

    def forward(self, x, graph):
        return (self.lin_self(x) + spmm(graph.op("in_mean"), self.lin_in(x))
                + spmm(graph.op("out_mean"), self.lin_out(x)))


class GATLayer(nn.Module):
    def __init__(self, d_in, d_out, heads=4):
        super().__init__()
        self.conv = GATConv(d_in, d_out // heads, heads=heads, dropout=0.1)

    def forward(self, x, graph):
        return self.conv(x, graph.edge_undirected)


class MLPLayer(nn.Module):
    def __init__(self, d_in, d_out):
        super().__init__()
        self.lin = nn.Linear(d_in, d_out)

    def forward(self, x, graph):
        return self.lin(x)


LAYERS = {"mlp": MLPLayer, "gcn": GCNLayer, "sage": SAGELayer, "gat": GATLayer, "dirsage": DirSAGELayer}


class NodeClassifier(nn.Module):
    """kind in {mlp, gcn, sage, gat, dirsage}."""

    def __init__(self, kind: str, in_dim: int, hidden: int = 128, layers: int = 2, dropout: float = 0.3):
        super().__init__()
        self.kind = kind
        self.dropout = dropout
        dims = [in_dim] + [hidden] * layers
        self.layers = nn.ModuleList([LAYERS[kind](dims[i], dims[i + 1]) for i in range(layers)])
        self.norms = nn.ModuleList([nn.LayerNorm(hidden) for _ in range(layers)])
        self.head = nn.Linear(hidden, 2)

    def embed(self, x, graph):
        h = x
        for layer, norm in zip(self.layers, self.norms):
            h = F.relu(norm(layer(h, graph)))
            h = F.dropout(h, self.dropout, self.training)
        return h

    def forward(self, x, graph):
        return self.head(self.embed(x, graph))


def count_parameters(model: nn.Module) -> int:
    return sum(p.numel() for p in model.parameters() if p.requires_grad)
