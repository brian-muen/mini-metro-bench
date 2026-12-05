"""The pi dashboard: lists meta.py's nested runs, scores each harness and model, ties each
model step to the game calls it caused, and serves nothing outside the results root."""

import json
import os
import sys
import tempfile
import threading
import time
import unittest
import urllib.error
import urllib.request
from pathlib import Path
from urllib.parse import quote

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
import meta  # noqa: F401  (puts src/ on sys.path for the game modules)
from meta.dashboard import render_page, serve
from meta.dashboard_data import (
    group_runs,
    list_runs,
    load_timeline,
    resolve_run,
)

PNG = b"\x89PNG\r\n\x1a\n"


def _state(t, delivered, feedback=()):
    lines = [*feedback, f"Game time {t} s. Delivered {delivered}.", "Stations: S0 ..."]
    return "\n".join(lines)


def _row(call, name, args, t, delivered, feedback=(), error=False, over=False):
    return {
        "call": call,
        "name": name,
        "arguments": args,
        "error": error,
        "wait_ms": 1500,
        "duration_ms": 20,
        "state_text": _state(t, delivered, feedback),
        "sim_time_ms": t * 1000,
        "deliveries": delivered,
        "game_over": over,
        "rejected_actions": sum(f.startswith("REJECTED") for f in feedback),
    }


def _assistant(content, cost=0.5, tokens=100, timestamp=1000):
    usage = {"totalTokens": tokens, "cost": {"total": cost}}
    message = {
        "role": "assistant",
        "content": content,
        "usage": usage,
        "stopReason": "toolUse",
        "timestamp": timestamp,
    }
    return {"type": "message_end", "message": message}


def _result(call_id, name, text, error=False):
    message = {
        "role": "toolResult",
        "toolCallId": call_id,
        "toolName": name,
        "content": [{"type": "text", "text": text}],
        "isError": error,
        "timestamp": 2000,
    }
    return {"type": "message_end", "message": message}


def _call(call_id, name, args):
    return {"type": "toolCall", "id": call_id, "name": name, "arguments": args}


def _write_game(run, rows, events, *, frames=True):
    run.mkdir(parents=True, exist_ok=True)
    (run / "tools.jsonl").write_text("".join(json.dumps(r) + "\n" for r in rows))
    (run / "agent.jsonl").write_text("".join(json.dumps(e) + "\n" for e in events))
    if frames:
        (run / "frames").mkdir(exist_ok=True)
        for row in rows:
            (run / "frames" / f"turn{row['call']:04d}.png").write_bytes(PNG)


def _write_run(root, tag, seed, *, deliveries, over, cost):
    """A finished (or stopped) one-call game under <root>/<tag>/heldout/seed<N>."""

    run = root / tag / "heldout" / f"seed{seed}"
    rows = [
        _row(1, "act", {"plan": "build", "actions": [{}]}, 5, deliveries, over=over)
    ]
    events = [
        _assistant([_call("c1", "act", rows[0]["arguments"])], cost=cost),
        _result("c1", "act", rows[0]["state_text"]),
        {
            "type": "message_end",
            "message": {"role": "user", "usage": {"cost": {"total": 9}}},
        },
    ]
    _write_game(run, rows, events)
    model = "model-big" if "opus" in tag else "model-small"
    thinking = "medium" if "opus" in tag else "low"
    (run / "run.json").write_text(
        json.dumps({"provider": "pi", "model": model, "effort": thinking, "seed": seed})
    )
    summary = {
        "deliveries": deliveries,
        "sim_time_ms": 5000,
        "game_over": over,
        "rejected_actions": 2,
        "map_id": "london",
        "tool_calls": 1,
        "termination": "game_over" if over else None,
    }
    (run / "summary.json").write_text(json.dumps(summary))
    if over:
        (run / "result.json").write_text(
            json.dumps({**summary, "wall_seconds": 12.5, "aborted": None})
        )
    return run


class TestRunList(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.root = Path(self.tmp.name) / "results"
        _write_run(self.root, "r3-b@opus", 4, deliveries=300, over=True, cost=1.5)
        _write_run(self.root, "r3-b@opus", 5, deliveries=500, over=True, cost=2.0)
        _write_run(self.root, "r3-b@opus", 6, deliveries=40, over=False, cost=0.25)
        _write_run(self.root, "r3-b@sonnet", 4, deliveries=200, over=True, cost=0.5)

    def tearDown(self):
        self.tmp.cleanup()

    def test_lists_nested_runs_with_model_thinking_and_cost(self):
        rows = {r["name"]: r for r in list_runs(self.root)}
        self.assertEqual(len(rows), 4)
        opus = rows["r3-b@opus/heldout/seed4"]
        self.assertEqual(
            (opus["harness"], opus["model"], opus["thinking"], opus["seed"]),
            ("r3-b", "model-big", "medium", 4),
        )
        self.assertEqual((opus["deliveries"], opus["status"]), (300, "game over"))
        # Only assistant messages are billed; the user message's cost is ignored.
        self.assertEqual((opus["cost_usd"], opus["tokens"]), (1.5, 100))
        self.assertEqual(
            (opus["rejected"], opus["frames"], opus["wall_seconds"]), (2, 1, 12.5)
        )

    def test_a_quiet_unfinished_run_is_stopped_and_a_fresh_one_running(self):
        rows = {r["name"]: r for r in list_runs(self.root, now=time.time())}
        self.assertEqual(rows["r3-b@opus/heldout/seed6"]["status"], "running")
        later = {r["name"]: r for r in list_runs(self.root, now=time.time() + 3600)}
        self.assertEqual(later["r3-b@opus/heldout/seed6"]["status"], "stopped")

    def test_an_aborted_result_says_so(self):
        run = self.root / "r3-b@sonnet" / "heldout" / "seed4"
        (run / "result.json").write_text(
            json.dumps({"aborted": "model provider error: quota"})
        )
        row = {r["name"]: r for r in list_runs(self.root)}["r3-b@sonnet/heldout/seed4"]
        self.assertEqual(
            (row["status"], row["aborted"]), ("aborted", "model provider error: quota")
        )

    def test_groups_average_finished_games_only(self):
        groups = {g["model"]: g for g in group_runs(list_runs(self.root))}
        opus = groups["model-big"]
        self.assertEqual([g["deliveries"] for g in opus["games"]], [300, 500, 40])
        self.assertEqual((opus["finished"], opus["mean"]), (2, 400))
        self.assertEqual((opus["cost_usd"], opus["thinking"]), (3.75, "medium"))
        self.assertEqual(groups["model-small"]["mean"], 200)

    def test_resolves_only_real_runs_inside_the_root(self):
        self.assertIsNotNone(resolve_run(self.root, "r3-b@opus/heldout/seed4"))
        for bad in (
            "../results/r3-b@opus/heldout/seed4",
            "r3-b@opus/heldout",
            "r3-b@opus/heldout/seed4/frames",
            "r3-b@opus/../r3-b@opus/seed4",
            "r3-b@opus/heldout/notaseed",
        ):
            self.assertIsNone(resolve_run(self.root, bad), bad)
        link = self.root / "r3-b@opus" / "heldout" / "seed9"
        os.symlink(self.root / "r3-b@opus" / "heldout" / "seed4", link)
        self.assertIsNone(resolve_run(self.root, "r3-b@opus/heldout/seed9"))
        self.assertNotIn(
            "r3-b@opus/heldout/seed9", [r["name"] for r in list_runs(self.root)]
        )


class TestTimeline(unittest.TestCase):
    """A harness tool (`step`) makes several game calls; a refused one makes none."""

    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.run = Path(self.tmp.name) / "r@m" / "heldout" / "seed1"
        act = {"plan": "link", "actions": [{"type": "a"}, {"type": "b"}]}
        self.rows = [
            _row(1, "advance", {"seconds": 10}, 10, 2),
            _row(2, "advance", {"seconds": 10}, 20, 5),
            _row(
                3,
                "act",
                act,
                20,
                5,
                feedback=("ACCEPTED: {a}", "REJECTED: {b}: no line"),
            ),
        ]
        step_text = "STEP: 0 -> 20 s.\n" + self.rows[1]["state_text"]
        self.events = [
            {"type": "session", "timestamp": "2026-11-19T10:00:00Z"},
            _assistant(
                [
                    {"type": "thinking", "thinking": "Run the clock first."},
                    {"type": "text", "text": "Stepping."},
                    _call("c1", "step", {"seconds": 20}),
                ],
                cost=0.25,
                tokens=40,
            ),
            _result("c1", "step", step_text),
            _assistant([_call("c2", "send_train", {"station": 2})]),
            _result("c2", "send_train", "send_train: no train can be spared for S2"),
            _assistant([_call("c3", "act", act)]),
            _result("c3", "act", self.rows[2]["state_text"]),
        ]

    def tearDown(self):
        self.tmp.cleanup()

    def test_each_tool_call_owns_the_game_calls_it_caused(self):
        _write_game(self.run, self.rows, self.events)
        timeline = load_timeline(self.run)
        tools = [s["tools"][0] for s in timeline["steps"]]
        self.assertEqual([t["calls"] for t in tools], [[1, 2], None, [3, 3]])
        self.assertEqual([c["step"] for c in timeline["calls"]], [0, 0, 2])
        first = timeline["steps"][0]
        self.assertEqual(
            (first["thinking"], first["text"]), ("Run the clock first.", "Stepping.")
        )
        self.assertEqual((first["cost_usd"], first["tokens"]), (0.25, 40))
        self.assertEqual(
            tools[1]["summary"], "send_train: no train can be spared for S2"
        )

    def test_calls_carry_their_frame_and_each_action_outcome(self):
        _write_game(self.run, self.rows, self.events)
        calls = load_timeline(self.run)["calls"]
        self.assertEqual(calls[0]["frame"], "turn0001.png")
        self.assertNotIn("state_text", calls[0])
        self.assertEqual(
            calls[2]["feedback"],
            [{"ok": True, "text": "{a}"}, {"ok": False, "text": "{b}: no line"}],
        )

    def test_a_call_still_running_is_pending_and_owns_nothing_yet(self):
        _write_game(self.run, self.rows, self.events[:-1])  # act sent, no result yet
        timeline = load_timeline(self.run)
        last = timeline["steps"][-1]["tools"][0]
        self.assertEqual((last["pending"], last["calls"]), (True, None))
        self.assertIsNone(timeline["calls"][2]["step"])

    def test_missing_frames_are_none_and_a_run_without_a_trace_has_no_steps(self):
        _write_game(self.run, self.rows, [], frames=False)
        timeline = load_timeline(self.run)
        self.assertEqual(timeline["steps"], [])
        self.assertEqual([c["frame"] for c in timeline["calls"]], [None, None, None])

    def test_a_half_written_last_line_is_skipped(self):
        _write_game(self.run, self.rows, self.events)
        with (self.run / "tools.jsonl").open("a") as stream:
            stream.write('{"call": 4, "na')
        self.assertEqual(len(load_timeline(self.run)["calls"]), 3)


class TestServer(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.root = Path(self.tmp.name) / "results"
        _write_run(self.root, "r3-b@opus", 4, deliveries=300, over=True, cost=1.5)
        _write_run(self.root, "r3-b@sonnet", 4, deliveries=200, over=True, cost=0.5)
        self.server = serve(self.root, port=0)
        threading.Thread(target=self.server.serve_forever, daemon=True).start()
        self.base = f"http://127.0.0.1:{self.server.server_port}"

    def tearDown(self):
        self.server.shutdown()
        self.server.server_close()
        self.tmp.cleanup()

    def get(self, path):
        with urllib.request.urlopen(self.base + path) as response:
            return response.read()

    def assert_not_found(self, path, hint):
        with self.assertRaises(urllib.error.HTTPError) as caught:
            self.get(path)
        self.assertEqual(caught.exception.code, 404)
        self.assertIn(hint, caught.exception.read().decode())
        caught.exception.close()

    def test_serves_the_page_and_its_assets(self):
        page = self.get("/").decode()
        self.assertIn("<title>Pi Runs</title>", page)
        self.assertEqual(
            self.get("/dashboard.js"),
            (Path(meta.__file__).parent / "dashboard.js").read_bytes(),
        )
        self.assertIn(b":root", self.get("/dashboard.css"))
        self.assertEqual(render_page(), page.encode())

    def test_serves_runs_groups_timeline_texts_and_frames(self):
        name = quote("r3-b@opus/heldout/seed4", safe="")
        self.assertEqual(len(json.loads(self.get("/api/runs"))), 2)
        self.assertEqual(len(json.loads(self.get("/api/groups"))), 2)
        timeline = json.loads(self.get(f"/api/runs/{name}/timeline"))
        self.assertEqual(timeline["run"]["deliveries"], 300)
        self.assertEqual(timeline["steps"][0]["tools"][0]["calls"], [1, 1])
        call = json.loads(self.get(f"/api/runs/{name}/calls/1"))
        self.assertIn("Delivered 300", call["state_text"])
        tool = json.loads(self.get(f"/api/runs/{name}/steps/0/tools/0"))
        self.assertIn("Delivered 300", tool["text"])
        self.assertEqual(self.get(f"/frames/{name}/turn0001.png"), PNG)

    def test_refuses_paths_outside_the_runs_with_what_would_work(self):
        name = quote("r3-b@opus/heldout/seed4", safe="")
        self.assert_not_found(
            f"/api/runs/{quote('../x/heldout/seed4', safe='')}/timeline", "seed<N>"
        )
        self.assert_not_found(f"/api/runs/{name}/calls/99", "call 99")
        self.assert_not_found(f"/api/runs/{name}/steps/5/tools/0", "step 5")
        self.assert_not_found(f"/frames/{name}/..%2Frun.json", "turn<NNNN>.png")
        self.assert_not_found("/agent.jsonl", "not found")


if __name__ == "__main__":
    unittest.main()
