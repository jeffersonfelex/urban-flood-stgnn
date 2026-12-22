"""Forecast models. Baselines are local variants, not upstream reproductions."""

from __future__ import annotations

import torch
from torch import nn
from torch.nn import functional as F
from torch_geometric.nn import MessagePassing

from urban_flood_stgnn.data import Normalizer


class HydraulicMessages(MessagePassing):
    def __init__(self, hidden: int, dynamic: bool = True):
        super().__init__(aggr="add", node_dim=1)
        self.message_net = nn.Sequential(nn.Linear(hidden * 2 + 6, hidden), nn.SiLU())
        self.gate = nn.Linear(hidden * 2 + 6 if dynamic else 6, 1)
        self.dynamic = dynamic

    def forward(self, x, edge_index, edge_attr):
        return self.propagate(edge_index, x=x, edge_attr=edge_attr)

    def message(self, x_i, x_j, edge_attr):
        attrs = edge_attr.unsqueeze(0).expand(x_i.shape[0], -1, -1)
        pair = torch.cat([x_i, x_j, attrs], dim=-1)
        gate = self.gate(pair if self.dynamic else attrs).sigmoid()
        return self.message_net(pair) * gate


def diffuse(x: torch.Tensor, graph: dict, reverse: bool = False) -> torch.Tensor:
    """Directed incoming mean, with isolated nodes retaining their own state."""
    source, target = graph["edge_index"].flip(0) if reverse else graph["edge_index"]
    result = torch.zeros_like(x)
    result.index_add_(1, target, x[:, source])
    degree = torch.bincount(target, minlength=x.shape[1]).to(x.dtype)
    average = result / degree.clamp_min(1)[None, :, None]
    return torch.where((degree > 0)[None, :, None], average, x)


class DiffusionGRUCell(nn.Module):
    """Two-hop directed diffusion inside GRU gates (a compact DCRNN variant)."""

    def __init__(self, hidden):
        super().__init__()
        self.gates = nn.Linear(hidden * 10, hidden * 2)
        self.candidate = nn.Linear(hidden * 10, hidden)

    def supports(self, x, graph):
        forward = diffuse(x, graph)
        backward = diffuse(x, graph, reverse=True)
        return torch.cat(
            [
                x,
                forward,
                diffuse(forward, graph),
                backward,
                diffuse(backward, graph, True),
            ],
            dim=-1,
        )

    def forward(self, x, hidden, graph):
        joined = torch.cat([x, hidden], dim=-1)
        reset, update = self.gates(self.supports(joined, graph)).sigmoid().chunk(2, dim=-1)
        candidate = self.candidate(
            self.supports(torch.cat([x, reset * hidden], dim=-1), graph)
        ).tanh()
        return update * hidden + (1 - update) * candidate


class GraphWaveEncoder(nn.Module):
    """Causal gated dilated convolutions and feature-derived adaptive supports.

    Uses static-feature embeddings instead of node-ID embeddings for inductive use.
    This deliberate change must be disclosed when comparing to Graph-WaveNet.
    """

    def __init__(self, hidden):
        super().__init__()
        self.temporal = nn.ModuleList(
            [nn.Conv2d(hidden, hidden * 2, (1, 2), dilation=(1, d)) for d in (1, 2, 4)]
        )
        self.mix = nn.ModuleList([nn.Linear(hidden * 4, hidden) for _ in range(3)])
        self.left = nn.Linear(10, 8)
        self.right = nn.Linear(10, 8)

    def forward(self, sequence, graph):
        if graph["static"].shape[0] > 4096:
            raise ValueError("dense adaptive support limited to 4096 nodes; use audited partitions")
        adaptive = torch.softmax(
            torch.relu(self.left(graph["static"]) @ self.right(graph["static"]).T),
            dim=-1,
        )
        x = sequence.permute(0, 3, 2, 1)
        for conv, mix, dilation in zip(self.temporal, self.mix, (1, 2, 4), strict=True):
            a, b = conv(F.pad(x, (dilation, 0, 0, 0))).chunk(2, dim=1)
            gated = (a.tanh() * b.sigmoid()).permute(0, 3, 2, 1)
            flat = gated.reshape(-1, gated.shape[2], gated.shape[3])
            learned = torch.einsum("ij,bjh->bih", adaptive, flat)
            mixed = mix(
                torch.cat(
                    [
                        flat,
                        diffuse(flat, graph),
                        diffuse(flat, graph, True),
                        learned,
                    ],
                    dim=-1,
                )
            ).reshape_as(gated)
            x = x + mixed.permute(0, 3, 2, 1)
        return x[:, :, :, -1].transpose(1, 2)


class SurfaceCNN(nn.Module):
    """Spatial raster convolution; temporal modeling is handled by the shared GRU."""

    def __init__(self, hidden):
        super().__init__()
        self.conv = nn.Sequential(
            nn.Conv2d(hidden + 1, hidden, 3, padding=1),
            nn.SiLU(),
            nn.Conv2d(hidden, hidden, 3, padding=1),
        )

    def forward(self, encoded, graph):
        if "grid_index" not in graph:
            raise ValueError("CNN requires explicit surface grid_index; do not invent a raster")
        nodes = torch.where(graph["node_type"] == 1)[0]
        if not len(nodes):
            raise ValueError("CNN requires surface nodes")
        coords = graph["grid_index"][nodes]
        height, width = (coords.max(0).values + 1).tolist()
        if height * width > 4_000_000:
            raise ValueError("raster too large; supply a documented patch dataset")
        image = encoded.new_zeros(encoded.shape[0], encoded.shape[-1] + 1, height, width)
        image[:, :-1, coords[:, 0], coords[:, 1]] = encoded[:, nodes].transpose(1, 2)
        image[:, -1, coords[:, 0], coords[:, 1]] = 1
        image = self.conv(image)
        output = torch.zeros_like(encoded)
        output[:, nodes] = image[:, :, coords[:, 0], coords[:, 1]].transpose(1, 2)
        return output


class Forecaster(nn.Module):
    """Shared causal rollout interface for graph and temporal model comparisons.

    x: [batch, history, nodes, 4] (normalized depth/rain and observation masks).
    Returns normalized depth, flood logits, signed normalized edge flow and velocity (scaled per
    relation), and normalized stored volume (scaled per node type).
    Only optional training teacher targets may contain future information.
    """

    KINDS = ("stgnn", "gru", "gnn", "cnn", "graph_wavenet", "dcrnn")

    def __init__(
        self, norm: Normalizer, kind="stgnn", hidden=64, layers=3, ablation="none", extra_static=0
    ):
        super().__init__()
        if kind not in self.KINDS or hidden < 1 or layers < 1:
            raise ValueError("invalid model kind, hidden dimension, or layer count")
        if ablation not in ("none", "no_coupling", "static_gates", "regression_only"):
            raise ValueError("unknown ablation")
        self.kind, self.hidden, self.ablation = kind, hidden, ablation
        self.register_buffer("depth_mean", torch.tensor(norm.depth_mean))
        self.register_buffer("depth_std", torch.tensor(norm.depth_std))
        self.type_embedding = nn.Embedding(2, 4)
        self.encoders = nn.ModuleList([nn.Linear(18 + extra_static, hidden) for _ in range(2)])
        self.messages = (
            nn.ModuleList(
                [
                    nn.ModuleList(
                        [HydraulicMessages(hidden, ablation != "static_gates") for _ in range(5)]
                    )
                    for _ in range(layers)
                ]
            )
            if kind in ("stgnn", "gnn")
            else nn.ModuleList()
        )
        self.gru = nn.GRUCell(hidden, hidden)
        self.diffusion_gru = DiffusionGRUCell(hidden) if kind == "dcrnn" else None
        self.wave = GraphWaveEncoder(hidden) if kind == "graph_wavenet" else None
        self.cnn = SurfaceCNN(hidden) if kind == "cnn" else None
        self.depth_head = nn.Linear(hidden, 1)
        self.flood_head = nn.Linear(hidden, 1)
        self.flow_head = nn.Sequential(
            nn.Linear(hidden * 2 + 6, hidden), nn.SiLU(), nn.Linear(hidden, 1)
        )
        # Auxiliary heads are always built so runs with and without aux losses share an init.
        self.velocity_head = nn.Sequential(
            nn.Linear(hidden * 2 + 6, hidden), nn.SiLU(), nn.Linear(hidden, 1)
        )
        self.volume_head = nn.Linear(hidden, 1)

    def encode(self, values, graph):
        b, n, _ = values.shape
        static = graph["static"].unsqueeze(0).expand(b, -1, -1)
        types = self.type_embedding(graph["node_type"]).unsqueeze(0).expand(b, -1, -1)
        inputs = torch.cat([values, static, types], dim=-1)
        encoded = values.new_zeros(b, n, self.hidden)
        for node_type, encoder in enumerate(self.encoders):
            mask = graph["node_type"] == node_type
            encoded[:, mask] = encoder(inputs[:, mask]).tanh()
        if self.cnn is not None:
            return self.cnn(encoded, graph)
        for layer in self.messages:
            update = torch.zeros_like(encoded)
            for relation, message in enumerate(layer):
                if self.ablation == "no_coupling" and relation in (2, 3):
                    continue
                edges = graph["edge_type"] == relation
                if edges.any():
                    update = update + message(
                        encoded,
                        graph["edge_index"][:, edges],
                        graph["edge_attr"][edges],
                    )
            encoded = (encoded + update).tanh()
        return encoded

    def recurrent(self, encoded, hidden, graph):
        if self.diffusion_gru is not None:
            return self.diffusion_gru(encoded, hidden, graph)
        return self.gru(encoded.flatten(0, 1), hidden.flatten(0, 1)).reshape_as(hidden)

    def forward(self, x, graph, steps, teacher=None, teacher_mask=None, teacher_forcing=0.0):
        if steps < 1 or x.ndim != 4 or x.shape[-1] != 4:
            raise ValueError("positive steps and x [B,H,N,4] are required")
        if not self.training and (teacher is not None or teacher_forcing != 0):
            raise ValueError("evaluation cannot use future teacher states")
        if not 0 <= teacher_forcing <= 1:
            raise ValueError("teacher_forcing must be in [0,1]")
        hidden = x.new_zeros(x.shape[0], x.shape[2], self.hidden)
        if self.wave is not None:
            sequence = torch.stack([self.encode(x[:, t], graph) for t in range(x.shape[1])], 1)
            hidden = self.wave(sequence, graph)
        elif self.kind == "gnn":
            hidden = self.encode(x.mean(dim=1), graph)
        else:
            for t in range(x.shape[1]):
                hidden = self.recurrent(self.encode(x[:, t], graph), hidden, graph)
        current = x[:, -1, :, 0]
        depths, logits, flows, velocities, volumes = [], [], [], [], []
        source, target = graph["edge_index"]
        attrs = graph["edge_attr"].unsqueeze(0).expand(x.shape[0], -1, -1)
        for step in range(steps):
            physical = (
                current * self.depth_std
                + self.depth_mean
                + self.depth_head(hidden).squeeze(-1) * self.depth_std
            ).clamp_min(0)
            depth = (physical - self.depth_mean) / self.depth_std
            depths.append(depth)
            logits.append(self.flood_head(hidden).squeeze(-1))
            pairs = torch.cat([hidden[:, source], hidden[:, target], attrs], dim=-1)
            flows.append(self.flow_head(pairs).squeeze(-1))
            velocities.append(self.velocity_head(pairs).squeeze(-1))
            volumes.append(self.volume_head(hidden).squeeze(-1))
            current = depth
            if teacher is not None and teacher_forcing > 0:
                choose = torch.rand_like(current) < teacher_forcing
                if teacher_mask is not None:
                    choose = choose & teacher_mask[:, step]
                current = torch.where(choose, teacher[:, step], current)
            # Unknown future rainfall has zero normalized content AND availability=0.
            future_input = torch.stack(
                [
                    current,
                    torch.zeros_like(current),
                    torch.zeros_like(current),
                    torch.zeros_like(current),
                ],
                dim=-1,
            )
            encoded = self.encode(future_input, graph)
            hidden = encoded if self.kind == "gnn" else self.recurrent(encoded, hidden, graph)
        return {
            "depth": torch.stack(depths, 1),
            "logits": torch.stack(logits, 1),
            "flow": torch.stack(flows, 1),
            "velocity": torch.stack(velocities, 1),
            "volume": torch.stack(volumes, 1),
        }
