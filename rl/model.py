"""Graph encoder plus scored-edit heads: the scored-candidate policy (option A).

The encoder passes messages along line and nearest-station edges and between stations
and the lines that serve them, with a global vector read by every update. Each
candidate edit is scored from the embeddings of the line and stations it touches,
its kind and its distances (a train move also reads the line its train leaves);
weekly-shop candidates (``choose_offer``,
``place_interchange``) use their own scoring head. One softmax over all of a state's
candidates gives the policy. A gap head predicts how long to let time run after the
chosen edit (``edit_graph.GAP_BIN_EDGES_MS``), and a value head reads the global
vector for later RL fine-tuning. Message passing is plain PyTorch (``index_add_``),
so the RL extras need no graph library.
"""

from __future__ import annotations

from dataclasses import dataclass, fields, replace
from typing import Any, Dict, List, Sequence

import torch
from torch import nn
from torch.nn import functional as F

from env_observation_extras import OFFER_KIND_CODES
from rl.edit_actions import EDIT_KINDS, Edit
from rl.graph import (
    BASE_CANDIDATE_SCALARS,
    CANDIDATE_SCALARS,
    EDGE_FEATURES,
    GAP_BIN_EDGES_MS,
    GLOBAL_FEATURES,
    KIND_INDEX,
    LINE_FEATURES,
    SHOP_KINDS,
    STATION_FEATURES,
    EditGraph,
)

GAP_BINS = len(GAP_BIN_EDGES_MS) + 1


RETURN_SCALE = 5000.0  # deliveries per unit of the return-conditioning input


@dataclass
class GraphBatch:
    """Several ``EditGraph``s concatenated; ``*_graph`` maps a row to its graph."""

    graphs: int
    stations: torch.Tensor
    station_graph: torch.Tensor
    lines: torch.Tensor
    line_graph: torch.Tensor
    global_features: torch.Tensor
    edge_index: torch.Tensor
    edge_features: torch.Tensor
    membership: torch.Tensor
    candidate_kind: torch.Tensor
    candidate_slots: torch.Tensor
    candidate_scalars: torch.Tensor
    candidate_offer: torch.Tensor
    candidate_graph: torch.Tensor
    candidate_offset: torch.Tensor  # first candidate row of each graph
    # Return conditioning: (graphs,) game score / RETURN_SCALE per graph, or None
    # (a conditioned policy then uses its target_return buffer).
    condition: torch.Tensor | None = None

    def to(self, device, non_blocking: bool = False):
        """A batch with every feature and index on the same learning device."""
        return GraphBatch(
            **{
                field.name: value.to(device, non_blocking=non_blocking)
                if torch.is_tensor(value)
                else value
                for field in fields(self)
                for value in [getattr(self, field.name)]
            }
        )

    def pin_memory(self):
        """The same batch in page-locked memory, for asynchronous copies."""
        return GraphBatch(
            **{
                field.name: value.pin_memory() if torch.is_tensor(value) else value
                for field in fields(self)
                for value in [getattr(self, field.name)]
            }
        )


_INDEX_FIELDS = (
    "edge_index",
    "membership",
    "candidate_kind",
    "candidate_slots",
    "candidate_offer",
)


def compact_graph(graph: EditGraph) -> EditGraph:
    """The same graph with its index tensors in int16 (int32 if they need it).

    For graphs held in memory by the thousand (a training corpus): the
    int64 indices are most of a graph's bytes. ``collate`` widens them back,
    so a batch is identical either way.
    """

    changes = {}
    for name in _INDEX_FIELDS:
        value = getattr(graph, name)
        if value.dtype != torch.int64 or value.numel() == 0:
            continue
        small = torch.int16 if -32768 <= int(value.min()) and int(value.max()) <= 32767 else torch.int32
        changes[name] = value.to(small)
    return replace(graph, **changes) if changes else graph


def collate(graphs: Sequence[EditGraph]) -> GraphBatch:
    """Concatenate graphs, shifting node indices so each graph keeps its own."""

    if not graphs:
        raise ValueError("collate needs at least one graph")
    device = graphs[0].stations.device
    if any(graph.stations.device != device for graph in graphs):
        raise ValueError(
            "collate graphs occupy different devices; move every graph to the same learning device first"
        )
    s_off = l_off = c_off = 0
    parts: Dict[str, List[torch.Tensor]] = {}
    offsets = []

    def add(key: str, value: torch.Tensor) -> None:
        parts.setdefault(key, []).append(value)

    for g, graph in enumerate(graphs):
        n_s, n_l, n_c = (
            graph.stations.shape[0],
            graph.lines.shape[0],
            graph.candidate_kind.shape[0],
        )
        add("stations", graph.stations)
        add("station_graph", torch.full((n_s,), g, dtype=torch.long, device=device))
        add("lines", graph.lines)
        add("line_graph", torch.full((n_l,), g, dtype=torch.long, device=device))
        # Stored graphs may hold their indices compactly (compact_graph);
        # every index is widened back to int64 here.
        add("edge_index", graph.edge_index.long() + s_off)
        add("edge_features", graph.edge_features)
        add(
            "membership",
            graph.membership.long() + torch.tensor([[s_off], [l_off]], device=device),
        )
        slots = graph.candidate_slots.long()
        shift = torch.tensor([l_off, s_off, s_off, s_off, l_off], device=device)
        slots = torch.where(slots >= 0, slots + shift, slots)
        add("candidate_slots", slots)
        add("candidate_kind", graph.candidate_kind.long())
        add("candidate_scalars", graph.candidate_scalars)
        add("candidate_offer", graph.candidate_offer.long())
        add("candidate_graph", torch.full((n_c,), g, dtype=torch.long, device=device))
        offsets.append(c_off)
        s_off, l_off, c_off = s_off + n_s, l_off + n_l, c_off + n_c
    cat = {
        key: torch.cat(value, dim=-1 if key in ("edge_index", "membership") else 0)
        for key, value in parts.items()
    }
    return GraphBatch(
        graphs=len(graphs),
        global_features=torch.stack([g.global_features for g in graphs]),
        candidate_offset=torch.tensor(offsets, dtype=torch.long, device=device),
        **cat,
    )


def _mlp(inputs: int, hidden: int, outputs: int) -> nn.Sequential:
    return nn.Sequential(
        nn.Linear(inputs, hidden), nn.GELU(), nn.Linear(hidden, outputs)
    )


def _mean(values: torch.Tensor, index: torch.Tensor, size: int) -> torch.Tensor:
    total = values.new_zeros(size, values.shape[-1]).index_add_(0, index, values)
    count = values.new_zeros(size).index_add_(0, index, values.new_ones(len(index)))
    return total / count.clamp(min=1).unsqueeze(-1)


class GraphLayer(nn.Module):
    """One residual round: station<-station, station<->line, global<-all."""

    def __init__(self, hidden: int, dropout: float = 0.0) -> None:
        super().__init__()
        self.dropout = dropout
        self.message = _mlp(2 * hidden + EDGE_FEATURES, hidden, hidden)
        self.station = _mlp(4 * hidden, hidden, hidden)
        self.line = _mlp(3 * hidden, hidden, hidden)
        self.global_ = _mlp(3 * hidden, hidden, hidden)
        self.norms = nn.ModuleList(nn.LayerNorm(hidden) for _ in range(3))

    def _drop(self, x: torch.Tensor) -> torch.Tensor:
        if self.dropout > 0.0 and self.training:
            return F.dropout(x, p=self.dropout, training=True)
        return x

    def forward(self, batch: GraphBatch, h_s, h_l, h_g):
        src, dst = batch.edge_index
        messages = self.message(
            torch.cat(
                [F.embedding(src, h_s), F.embedding(dst, h_s), batch.edge_features],
                dim=-1,
            )
        )
        from_edges = _mean(messages, dst, h_s.shape[0])
        m_s, m_l = batch.membership
        from_lines = _mean(F.embedding(m_l, h_l), m_s, h_s.shape[0])
        g_s = F.embedding(batch.station_graph, h_g)
        h_s = self.norms[0](
            h_s
            + self._drop(
                self.station(torch.cat([h_s, from_edges, from_lines, g_s], dim=-1))
            )
        )
        from_stations = _mean(F.embedding(m_s, h_s), m_l, h_l.shape[0])
        h_l = self.norms[1](
            h_l
            + self._drop(
                self.line(
                    torch.cat(
                        [h_l, from_stations, F.embedding(batch.line_graph, h_g)], dim=-1
                    )
                )
            )
        )
        pooled_s = _mean(h_s, batch.station_graph, batch.graphs)
        pooled_l = _mean(h_l, batch.line_graph, batch.graphs)
        h_g = self.norms[2](
            h_g + self._drop(self.global_(torch.cat([h_g, pooled_s, pooled_l], dim=-1)))
        )
        return h_s, h_l, h_g


class GlobalAttention(nn.Module):
    """One pre-norm transformer block over a graph's global token, stations and lines.

    The graph layers only reach a few hops; this lets every node read the whole
    city. Output projections start at zero, so a new block is the identity and a
    grafted checkpoint scores exactly as before until training moves it.
    """

    def __init__(self, hidden: int, heads: int = 4) -> None:
        super().__init__()
        self.norm_attn = nn.LayerNorm(hidden)
        self.attn = nn.MultiheadAttention(hidden, heads, batch_first=True)
        self.norm_mlp = nn.LayerNorm(hidden)
        self.mlp = nn.Sequential(
            nn.Linear(hidden, 4 * hidden), nn.GELU(), nn.Linear(4 * hidden, hidden)
        )
        for layer in (self.attn.out_proj, self.mlp[2]):
            nn.init.zeros_(layer.weight)
            nn.init.zeros_(layer.bias)

    def forward(self, batch, h_s, h_l, h_g):
        graphs, device = batch.graphs, h_s.device
        n_s = torch.bincount(batch.station_graph, minlength=graphs)
        n_l = torch.bincount(batch.line_graph, minlength=graphs)
        # Token 0 is the global vector, then the graph's stations, then its lines.
        s_pos = (
            torch.arange(h_s.shape[0], device=device)
            - (torch.cumsum(n_s, 0) - n_s)[batch.station_graph]
            + 1
        )
        l_pos = (
            torch.arange(h_l.shape[0], device=device)
            - (torch.cumsum(n_l, 0) - n_l)[batch.line_graph]
            + 1
            + n_s[batch.line_graph]
        )
        lengths = 1 + n_s + n_l
        tokens = int(lengths.max())
        x = h_s.new_zeros(graphs, tokens, h_s.shape[1])
        x[:, 0] = h_g
        x[batch.station_graph, s_pos] = h_s
        if h_l.shape[0]:
            x[batch.line_graph, l_pos] = h_l
        pad = torch.arange(tokens, device=device)[None, :] >= lengths[:, None]
        y = self.norm_attn(x)
        attended, _ = self.attn(y, y, y, key_padding_mask=pad, need_weights=False)
        x = x + attended
        x = x + self.mlp(self.norm_mlp(x))
        return x[batch.station_graph, s_pos], x[batch.line_graph, l_pos], x[:, 0]


class EditPolicy(nn.Module):
    """Scores every candidate edit; see the module docstring."""

    def __init__(
        self,
        hidden: int = 64,
        layers: int = 3,
        dropout: float = 0.0,
        attention_layers: int = 0,
        condition: bool = False,
    ) -> None:
        super().__init__()
        if not (0.0 <= dropout < 1.0):
            raise ValueError(f"dropout must be in [0, 1), got {dropout!r}")
        self.hidden = hidden
        self.dropout = dropout
        self.embed_station = nn.Linear(STATION_FEATURES, hidden)
        self.embed_line = nn.Linear(LINE_FEATURES, hidden)
        self.embed_global = nn.Linear(GLOBAL_FEATURES, hidden)
        self.layers = nn.ModuleList(
            GraphLayer(hidden, dropout=dropout) for _ in range(layers)
        )
        # move_train (the last kind) gets its row at the end of __init__.
        self.kind = nn.Embedding(len(EDIT_KINDS) - 1, hidden)
        self.offer = nn.Embedding(len(OFFER_KIND_CODES) + 1, hidden)
        candidate_inputs = 6 * hidden + BASE_CANDIDATE_SCALARS
        self.score_main = _mlp(candidate_inputs, hidden, 1)
        self.score_shop = _mlp(candidate_inputs, hidden, 1)
        self.gap = _mlp(hidden + candidate_inputs, hidden, GAP_BINS)
        self.value = _mlp(hidden, hidden, 1)
        self.register_buffer(
            "shop_kinds",
            torch.tensor([KIND_INDEX[k] for k in SHOP_KINDS], dtype=torch.long),
        )
        # A train move's source line and train scalars, added to its kind embedding.
        # Zero-initialised and built last, so it draws no random numbers: a state
        # without train moves scores exactly as a policy without this term would.
        self.move = nn.Linear(
            hidden + CANDIDATE_SCALARS - BASE_CANDIDATE_SCALARS, hidden
        )
        nn.init.zeros_(self.move.weight)
        nn.init.zeros_(self.move.bias)
        self.register_buffer(
            "move_kind", torch.tensor(KIND_INDEX["move_train"], dtype=torch.long)
        )
        assert EDIT_KINDS[-1] == "move_train"
        self.kind = nn.Embedding.from_pretrained(
            torch.cat([self.kind.weight.detach(), torch.zeros(1, hidden)]),
            freeze=False,
        )
        # Built last and only when asked, so plain policies draw the same random
        # numbers and keep the same state_dict keys as before.
        if attention_layers > 0:
            self.attention = nn.ModuleList(
                GlobalAttention(hidden) for _ in range(attention_layers)
            )
        # Return-conditioned BC: the game's final score (deliveries / RETURN_SCALE)
        # is added to the global embedding. At play time target_return is used.
        if condition:
            self.embed_condition = nn.Linear(1, hidden)
            self.register_buffer("target_return", torch.zeros(()))

    def forward(self, batch: GraphBatch) -> Dict[str, torch.Tensor]:
        h_s = self.embed_station(batch.stations)
        h_l = self.embed_line(batch.lines)
        h_g = self.embed_global(batch.global_features)
        if hasattr(self, "embed_condition"):
            c = batch.condition
            if c is None:
                c = self.target_return.expand(h_g.shape[0])
            h_g = h_g + self.embed_condition(c.to(h_g.dtype).unsqueeze(-1))
        for layer in self.layers:
            h_s, h_l, h_g = layer(batch, h_s, h_l, h_g)
        for block in getattr(self, "attention", ()):
            h_s, h_l, h_g = block(batch, h_s, h_l, h_g)
        logits = self._score_candidates(batch, h_s, h_l, h_g)
        return {
            "logits": logits,
            "stations": h_s,
            "lines": h_l,
            "global": h_g,
            "value": self.value(h_g).squeeze(-1),
        }

    def _factored_linear(
        self,
        linear: nn.Linear,
        batch: GraphBatch,
        h_s: torch.Tensor,
        h_l: torch.Tensor,
        h_g: torch.Tensor,
        *,
        include_extra_global: bool = False,
    ) -> torch.Tensor:
        """Apply a candidate first-layer Linear without materializing (C, 6H+4)."""

        h = self.hidden
        weight = linear.weight
        offset = h if include_extra_global else 0
        w_kind, w_line, w_a, w_b, w_target, w_global = weight[
            :, offset : offset + 6 * h
        ].split(h, dim=1)
        if include_extra_global:
            w_global = w_global + weight[:, :h]
        w_scalars = weight[:, offset + 6 * h :]

        def pad0(table: torch.Tensor) -> torch.Tensor:
            return torch.cat([table.new_zeros(1, table.shape[-1]), table], dim=0)

        line, a, b, target, source = batch.candidate_slots.unbind(-1)
        scalars = batch.candidate_scalars
        p_kind = F.linear(self.kind.weight, w_kind)
        p_offer = F.linear(self.offer.weight, w_kind)
        p_line = pad0(F.linear(h_l, w_line))
        p_a = pad0(F.linear(h_s, w_a))
        p_b = pad0(F.linear(h_s, w_b))
        p_target = pad0(F.linear(h_s, w_target))
        p_global = F.linear(h_g, w_global, linear.bias)

        pre = (
            F.embedding(batch.candidate_kind, p_kind)
            + F.embedding(batch.candidate_offer + 1, p_offer)
            + F.embedding(line + 1, p_line, padding_idx=0)
            + F.embedding(a + 1, p_a, padding_idx=0)
            + F.embedding(b + 1, p_b, padding_idx=0)
            + F.embedding(target + 1, p_target, padding_idx=0)
            + F.embedding(batch.candidate_graph, p_global)
            + F.linear(scalars[:, :BASE_CANDIDATE_SCALARS], w_scalars)
        )
        is_move = batch.candidate_kind == self.move_kind
        if bool(is_move.any()):
            move_idx = torch.nonzero(is_move, as_tuple=True)[0]
            w_move = w_kind @ self.move.weight
            b_move = F.linear(self.move.bias, w_kind)
            p_src = pad0(F.linear(h_l, w_move[:, :h]))
            move_proj = F.embedding(
                source[move_idx] + 1, p_src, padding_idx=0
            ) + F.linear(
                scalars[move_idx, BASE_CANDIDATE_SCALARS:], w_move[:, h:], b_move
            )
            pre = pre.index_add(0, move_idx, move_proj)
        return pre

    def _apply_mlp(self, mlp: nn.Sequential, x: torch.Tensor) -> torch.Tensor:
        h = mlp[1](mlp[0](x))
        if self.dropout > 0.0 and self.training:
            h = F.dropout(h, p=self.dropout, training=True)
        return mlp[2](h)

    def _score_candidates(self, batch, h_s, h_l, h_g) -> torch.Tensor:
        pre = self._factored_linear(self.score_main[0], batch, h_s, h_l, h_g)
        h = self.score_main[1](pre)
        if self.dropout > 0.0 and self.training:
            h = F.dropout(h, p=self.dropout, training=True)
        logits = self.score_main[2](h).squeeze(-1)
        shop = (batch.candidate_kind.unsqueeze(-1) == self.shop_kinds).any(-1)
        if bool(shop.any()):
            shop_idx = torch.nonzero(shop, as_tuple=True)[0]
            shop_features = self._candidate_features(
                batch, h_s, h_l, h_g, shop_idx
            )
            shop_logits = self._apply_mlp(self.score_shop, shop_features).squeeze(-1)
            logits = logits.scatter(0, shop_idx, shop_logits)
        return logits

    def _candidate_features(
        self, batch, h_s, h_l, h_g, indices: torch.Tensor | None = None
    ) -> torch.Tensor:
        def gather(table: torch.Tensor, index: torch.Tensor) -> torch.Tensor:
            padded = torch.cat([table.new_zeros(1, self.hidden), table], dim=0)
            return padded[index + 1]

        slots = (
            batch.candidate_slots if indices is None else batch.candidate_slots[indices]
        )
        scalars = (
            batch.candidate_scalars
            if indices is None
            else batch.candidate_scalars[indices]
        )
        cand_kind = (
            batch.candidate_kind if indices is None else batch.candidate_kind[indices]
        )
        cand_offer = (
            batch.candidate_offer if indices is None else batch.candidate_offer[indices]
        )
        cand_graph = (
            batch.candidate_graph if indices is None else batch.candidate_graph[indices]
        )
        line, a, b, target, source = slots.unbind(-1)
        kind = self.kind(cand_kind) + self.offer(cand_offer + 1)
        is_move = cand_kind == self.move_kind
        if bool(is_move.any()):
            move_idx = torch.nonzero(is_move, as_tuple=True)[0]
            move = self.move(
                torch.cat(
                    [
                        gather(h_l, source[move_idx]),
                        scalars[move_idx, BASE_CANDIDATE_SCALARS:],
                    ],
                    dim=-1,
                )
            )
            kind = kind.index_add(0, move_idx, move)
        return torch.cat(
            [
                kind,
                gather(h_l, line),
                gather(h_s, a),
                gather(h_s, b),
                gather(h_s, target),
                h_g[cand_graph],
                scalars[:, :BASE_CANDIDATE_SCALARS],
            ],
            dim=-1,
        )

    def gap_logits(
        self, output: Dict[str, torch.Tensor], batch: GraphBatch, chosen: torch.Tensor
    ) -> torch.Tensor:
        """Gap-bin logits for arbitrary candidate row indices across the batch."""

        h_s, h_l, h_g = output["stations"], output["lines"], output["global"]
        total = batch.candidate_kind.shape[0]
        if chosen.shape[0] == total and total > 64:
            pre = self._factored_linear(
                self.gap[0], batch, h_s, h_l, h_g, include_extra_global=True
            )
            h = self.gap[1](pre)
            if self.dropout > 0.0 and self.training:
                h = F.dropout(h, p=self.dropout, training=True)
            return self.gap[2](h)[chosen]
        features = self._candidate_features(batch, h_s, h_l, h_g, chosen)
        return self._apply_mlp(
            self.gap,
            torch.cat(
                [
                    h_g[batch.candidate_graph[chosen]],
                    features,
                ],
                dim=-1,
            ),
        )


def log_softmax_per_graph(logits: torch.Tensor, graph: torch.Tensor, graphs: int):
    """Log-probabilities normalised within each graph's own candidates."""

    peak = logits.new_full((graphs,), float("-inf")).scatter_reduce(
        0, graph, logits, reduce="amax"
    )
    shifted = logits - peak[graph]
    total = logits.new_zeros(graphs).index_add_(0, graph, shifted.exp())
    return shifted - total.log()[graph]


def bc_loss(
    policy: EditPolicy,
    batch: GraphBatch,
    labels: torch.Tensor,
    gaps: torch.Tensor,
    soft=None,
    soft_weight: float = 0.0,
) -> Dict[str, torch.Tensor]:
    """Cross-entropy on the expert edit (``labels``: candidate index within its own
    graph) plus the expert's gap bin; returns each term and their sum.

    ``soft`` = (rows, sample ids, target probs, hard mask) adds a listwise
    cross-entropy over each search sample's searched options: the policy's
    softmax restricted to those rows is pulled toward the target probabilities.
    Samples whose mask is False skip the hard-label term."""

    output = policy(batch)
    chosen = batch.candidate_offset + labels
    log_probs = log_softmax_per_graph(
        output["logits"], batch.candidate_graph, batch.graphs
    )
    if soft is None:
        edit = -log_probs[chosen].mean()
    else:
        rows, seg, prob, hard = soft
        picked = -log_probs[chosen]
        edit = (picked * hard).sum() / hard.sum().clamp(min=1)
        if rows is not None:
            logits = output["logits"][rows]
            n = labels.shape[0]
            peak = torch.full((n,), -torch.inf, device=logits.device).scatter_reduce(
                0, seg, logits.detach(), reduce="amax"
            )
            z = torch.exp(logits - peak[seg])
            denom = torch.zeros(n, device=logits.device).index_add(0, seg, z)
            log_q = logits - peak[seg] - torch.log(denom[seg])
            per = torch.zeros(n, device=logits.device).index_add(0, seg, -prob * log_q)
            has = torch.zeros(n, device=logits.device).index_add(
                0, seg, torch.ones_like(prob)
            ) > 0
            edit = edit + soft_weight * per[has].mean()
    observed = gaps != -100
    gap_logits = policy.gap_logits(output, batch, chosen)
    gap = (
        F.cross_entropy(gap_logits[observed], gaps[observed])
        if observed.any()
        else gap_logits.sum() * 0
    )
    return {"edit": edit, "gap": gap, "loss": edit + gap}


def label_index(graph: EditGraph, edit: Edit | Dict[str, Any]) -> int:
    """Position of the expert ``edit`` among ``graph``'s candidates."""

    target = edit if isinstance(edit, Edit) else Edit.from_dict(edit)
    try:
        return graph.candidates.index(target)
    except ValueError:
        raise ValueError(
            f"expert edit {target.to_dict()} is not among the {len(graph.candidates)} "
            "enumerated candidates; the converter and enumerate_edits disagree about "
            "what is valid in this state"
        ) from None


@torch.no_grad()
def ranked_edits(policy: EditPolicy, graph: EditGraph) -> List[Edit]:
    """``graph``'s candidates, best first. A caller tries them in order, since the
    env rejects (without changing state) the few edits the enumerator cannot rule
    out from the structured state alone."""

    logits = policy(collate([graph]))["logits"]
    return [graph.candidates[i] for i in torch.argsort(logits, descending=True)]
