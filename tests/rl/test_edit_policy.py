"""The scored-edit graph policy: graph tensors, batching, scoring and BC learning."""

from __future__ import annotations

import importlib.util
import os
import sys
import unittest
from pathlib import Path

os.environ.setdefault("SDL_VIDEODRIVER", "dummy")
sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
import rl  # noqa: F401  (puts src/ on sys.path for the game modules)
from rl.edit_actions import Edit, enumerate_edits
from rl.edit_dataset import convert_record
from tests.rl.test_edit_dataset import _record

HAS_TORCH = importlib.util.find_spec("torch") is not None


@unittest.skipUnless(HAS_TORCH, "torch is in requirements-rl-locked.txt")
class TestEditPolicy(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        import torch

        from rl import graph as edit_graph
        from rl import model as edit_policy

        cls.torch, cls.graph_mod, cls.policy_mod = torch, edit_graph, edit_policy
        cls.rows, _ = convert_record(_record())
        cls.graphs = [edit_graph.build_graph(row["state"]) for row in cls.rows]

    def test_graph_matches_the_enumerated_candidates(self):
        for row, graph in zip(self.rows, self.graphs):
            stations = len(row["state"]["stations"])
            lines = len(row["state"]["paths"])
            self.assertEqual(graph.candidates, enumerate_edits(row["state"]))
            self.assertEqual(
                graph.stations.shape, (stations, self.graph_mod.STATION_FEATURES)
            )
            self.assertEqual(graph.lines.shape, (lines, self.graph_mod.LINE_FEATURES))
            slots = graph.candidate_slots
            self.assertTrue(bool((slots[:, 0] < max(lines, 1)).all()))
            self.assertTrue(bool((slots[:, 1:] < stations).all()))
            self.assertEqual(int(graph.edge_index.max()), stations - 1)

    def test_scores_normalise_within_each_graph(self):
        torch = self.torch
        policy = self.policy_mod.EditPolicy(hidden=16, layers=2)
        batch = self.policy_mod.collate(self.graphs)
        logits = policy(batch)["logits"]
        log_probs = self.policy_mod.log_softmax_per_graph(
            logits, batch.candidate_graph, batch.graphs
        )
        totals = torch.zeros(batch.graphs).index_add_(
            0, batch.candidate_graph, log_probs.exp()
        )
        self.assertTrue(torch.allclose(totals, torch.ones(batch.graphs), atol=1e-5))

    def test_batched_scores_equal_single_graph_scores(self):
        torch = self.torch
        policy = self.policy_mod.EditPolicy(hidden=16, layers=2).eval()
        batch = self.policy_mod.collate(self.graphs)
        together = policy(batch)["logits"]
        alone = torch.cat(
            [policy(self.policy_mod.collate([g]))["logits"] for g in self.graphs]
        )
        self.assertTrue(torch.allclose(together, alone, atol=1e-5))

    def test_bc_learns_the_expert_edits(self):
        torch = self.torch
        torch.manual_seed(0)
        policy = self.policy_mod.EditPolicy(hidden=32, layers=2)
        batch = self.policy_mod.collate(self.graphs)
        labels = torch.tensor(
            [
                self.policy_mod.label_index(g, r["edit"])
                for g, r in zip(self.graphs, self.rows)
            ]
        )
        gaps = torch.tensor([self.graph_mod.gap_bin(r["gap_ms"]) for r in self.rows])
        optimiser = torch.optim.Adam(policy.parameters(), lr=3e-3)
        for _ in range(150):
            losses = self.policy_mod.bc_loss(policy, batch, labels, gaps)
            optimiser.zero_grad()
            losses["loss"].backward()
            optimiser.step()
        for graph, row in zip(self.graphs, self.rows):
            best = self.policy_mod.ranked_edits(policy, graph)[0]
            self.assertEqual(best, Edit.from_dict(row["edit"]))

    def test_label_outside_the_candidates_says_why(self):
        with self.assertRaisesRegex(ValueError, "not among the"):
            self.policy_mod.label_index(
                self.graphs[0], {"kind": "remove_line", "line": 5}
            )

    def test_gap_bins(self):
        self.assertEqual(self.graph_mod.gap_bin(0), 0)
        self.assertEqual(self.graph_mod.gap_bin(4000), 3)
        self.assertEqual(
            self.graph_mod.gap_bin(10**6), len(self.graph_mod.GAP_BIN_EDGES_MS)
        )

    def test_factored_scoring_and_gap_match_dense_features_and_gradients(self):
        import copy

        torch = self.torch
        torch.manual_seed(0)
        policy = self.policy_mod.EditPolicy(hidden=16, layers=2)
        with torch.no_grad():
            policy.move.weight.normal_(0, 0.2)
            policy.move.bias.normal_(0, 0.2)
        reference = copy.deepcopy(policy)
        batch = self.policy_mod.collate(self.graphs)
        labels = torch.tensor(
            [
                self.policy_mod.label_index(g, r["edit"])
                for g, r in zip(self.graphs, self.rows)
            ]
        )
        gaps = torch.tensor([self.graph_mod.gap_bin(r["gap_ms"]) for r in self.rows])

        out = policy(batch)
        h_s = reference.embed_station(batch.stations)
        h_l = reference.embed_line(batch.lines)
        h_g = reference.embed_global(batch.global_features)
        for layer in reference.layers:
            h_s, h_l, h_g = layer(batch, h_s, h_l, h_g)
        feats = reference._candidate_features(batch, h_s, h_l, h_g)
        shop = torch.isin(batch.candidate_kind, reference.shop_kinds)
        ref_logits = torch.where(
            shop,
            reference.score_shop(feats).squeeze(-1),
            reference.score_main(feats).squeeze(-1),
        )
        self.assertTrue(torch.allclose(out["logits"], ref_logits, atol=1e-5))
        all_idx = torch.arange(batch.candidate_kind.shape[0])
        ref_gap = reference.gap(torch.cat([h_g[batch.candidate_graph], feats], dim=-1))
        self.assertTrue(
            torch.allclose(policy.gap_logits(out, batch, all_idx), ref_gap, atol=1e-5)
        )

        self.policy_mod.bc_loss(policy, batch, labels, gaps)["loss"].backward()
        chosen = batch.candidate_offset + labels
        lp = self.policy_mod.log_softmax_per_graph(
            ref_logits, batch.candidate_graph, batch.graphs
        )
        ref_loss = -lp[chosen].mean() + torch.nn.functional.cross_entropy(
            ref_gap[chosen], gaps
        )
        ref_loss.backward()
        for (_, p1), (_, p2) in zip(
            policy.named_parameters(), reference.named_parameters()
        ):
            g1 = torch.zeros_like(p1) if p1.grad is None else p1.grad
            g2 = torch.zeros_like(p2) if p2.grad is None else p2.grad
            self.assertTrue(torch.allclose(g1, g2, atol=1e-5))


if __name__ == "__main__":
    unittest.main()
