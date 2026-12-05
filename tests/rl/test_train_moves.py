"""move_train edits: drop-point train moves in the scored-edit vocabulary."""

from __future__ import annotations

import os
import sys
import unittest
from pathlib import Path

os.environ.setdefault("SDL_VIDEODRIVER", "dummy")
sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
import rl  # noqa: F401  (puts src/ on sys.path for the game modules)
from env import MiniMetroEnv
from rl.edit_actions import (
    MOVE_DROPS,
    Edit,
    EditConversionError,
    decompose_action,
    edit_action,
    enumerate_edits,
    line_trains,
)


def _two_line_env(seed: int = 3) -> MiniMetroEnv:
    """A drop-point game with two lines and a running train on each."""

    env = MiniMetroEnv(rules_preset="mini-metro-env")
    env.reset(seed=seed)
    while len(env.observe()["structured"]["stations"]) < 4:
        env.step(None, dt_ms=500)
    for stations in ([0, 1], [2, 3]):
        info = env.step({"type": "create_path", "stations": stations, "loop": False})[3]
        assert info["action_ok"], info
    state = env.observe()["structured"]
    for line, path in enumerate(state["paths"]):
        if not line_trains(state, line):
            info = env.step({"type": "assign_locomotive", "path_index": line})[3]
            assert info["action_ok"], info
    for _ in range(20):
        env.step(None, dt_ms=100)
    return env


def _moves(state):
    return [edit for edit in enumerate_edits(state) if edit.kind == "move_train"]


class TestTrainMoveEdits(unittest.TestCase):
    def test_drop_rules_list_every_train_hop_and_drop(self):
        state = _two_line_env().observe()["structured"]
        self.assertTrue(all("metro_ids" in path for path in state["paths"]))
        moves = _moves(state)
        trains = sum(len(line_trains(state, i)) for i in range(len(state["paths"])))
        # Two 2-station lines: one hop each, two drops per hop, for every train.
        self.assertEqual(len(moves), trains * 2 * len(MOVE_DROPS))
        self.assertEqual(enumerate_edits(state)[-1], Edit("wait"))

    def test_drop_rules_list_no_toolbar_returns(self):
        env = _two_line_env()
        state = env.observe()["structured"]
        kinds = {edit.kind for edit in enumerate_edits(state)}
        refused = {"unassign_locomotive", "cancel_unassignment", "detach_carriage"}
        self.assertFalse(kinds & refused)
        for kind in refused:  # the game does refuse each one
            info = env.step({"type": kind, "path_index": 0})[3]
            self.assertFalse(info["action_ok"], kind)

    def test_rules_without_drops_list_no_moves(self):
        env = MiniMetroEnv(rules_preset="mm-current-6")
        env.reset(seed=5)
        for _ in range(100):
            env.step(None, dt_ms=100)
        env.step({"type": "create_path", "stations": [0, 1], "loop": False})
        state = env.observe()["structured"]
        self.assertNotIn("metro_ids", state["paths"][0])
        self.assertEqual(_moves(state), [])

    def test_a_cross_line_move_is_accepted_and_decomposes_to_itself(self):
        env = _two_line_env()
        state = env.observe()["structured"]
        edit = next(
            e for e in _moves(state) if e.line == 0 and e.to_line == 1 and e.at == 0.9
        )
        action = edit_action(edit, state)
        self.assertEqual(
            action,
            {
                "type": "move_locomotive",
                "path_index": 0,
                "train_index": edit.train,
                "to_path_index": 1,
                "to_hop_index": 0,
                "at": 0.9,
            },
        )
        _, _, _, info = env.step(dict(action))
        self.assertTrue(info["action_ok"], info)
        self.assertEqual(decompose_action(action, state, state), [edit])
        self.assertEqual(Edit.from_dict(edit.to_dict()), edit)

    def test_off_grid_drops_have_no_edit_form(self):
        state = _two_line_env().observe()["structured"]
        action = {
            "type": "move_locomotive",
            "path_index": 0,
            "train_index": 0,
            "to_path_index": 1,
            "to_hop_index": 0,
            "at": 0.5,
        }
        with self.assertRaisesRegex(EditConversionError, "not one of"):
            decompose_action(action, state, state)

    def test_train_order_follows_the_line_not_the_global_list(self):
        state = _two_line_env().observe()["structured"]
        state["metros"].reverse()
        for line, path in enumerate(state["paths"]):
            self.assertEqual(
                [m["id"] for m in line_trains(state, line)], path["metro_ids"]
            )


class TestTrainMoveFeatures(unittest.TestCase):
    def test_graph_and_policy_score_moves(self):
        import torch

        from rl.dataset import indexed_state
        from rl.graph import CANDIDATE_SCALARS, CANDIDATE_SLOTS, build_graph
        from rl.model import EditPolicy, collate

        state = indexed_state(_two_line_env().observe()["structured"])
        graph = build_graph(state)
        moves = [i for i, e in enumerate(graph.candidates) if e.kind == "move_train"]
        self.assertTrue(moves)
        self.assertEqual(graph.candidate_slots.shape[1], CANDIDATE_SLOTS)
        self.assertEqual(graph.candidate_scalars.shape[1], CANDIDATE_SCALARS)
        for i in moves:
            edit = graph.candidates[i]
            self.assertEqual(int(graph.candidate_slots[i, 0]), edit.to_line)
            self.assertEqual(int(graph.candidate_slots[i, 4]), edit.line)
        others = [i for i in range(len(graph.candidates)) if i not in moves]
        self.assertTrue(bool((graph.candidate_slots[others, 4] == -1).all()))
        self.assertTrue(bool((graph.candidate_scalars[others, 4:] == 0).all()))

        torch.manual_seed(0)
        policy = EditPolicy(hidden=16, layers=1)
        logits = policy(collate([graph]))["logits"]
        self.assertEqual(logits.shape[0], len(graph.candidates))
        # The move term starts at zero, then learns from the source line and train.
        with torch.no_grad():
            policy.move.weight.normal_()
        moved = policy(collate([graph]))["logits"]
        self.assertTrue(torch.equal(moved[others], logits[others]))
        self.assertFalse(torch.equal(moved[moves], logits[moves]))


if __name__ == "__main__":
    unittest.main()
