"""The tool-using agents get their own briefing, separate from the VLM prompt."""

import io
import json
import os
import re
import sys
import tempfile
import unittest
from pathlib import Path

os.environ.setdefault("SDL_VIDEODRIVER", "dummy")
os.environ.setdefault("PYGAME_HIDE_SUPPORT_PROMPT", "1")
sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
import harness  # noqa: F401  (puts src/ on sys.path for the game modules)
from harness.briefing import agent_briefing
from harness.mcp_server import serve
from harness.prompt import parse_reply, system_prompt
from harness.tools import GameTools
from rules_presets import resolve_rules_preset

PRESET = "mini-metro-env"


def _examples(text: str) -> list[dict]:
    return [json.loads(match) for match in re.findall(r"`(\{\"type\".*?\})`", text)]


class TestAgentBriefing(unittest.TestCase):
    def setUp(self) -> None:
        self.text = agent_briefing(PRESET)

    def test_states_the_presets_own_numbers(self) -> None:
        preset = resolve_rules_preset(PRESET)
        rules, pins = preset.ruleset, preset.config_pins
        week_s = rules.week_length_steps // pins["framerate"]
        for fragment in (
            f"more than {pins['station_overcrowding_threshold']} waiting",
            f"Interchange holds {pins['interchange_overcrowding_threshold']}",
            f"{rules.overcrowding_limit_ms // 1000} s",
            f"{rules.initial_lines} lines (up to {rules.line_cap} in total)",
            f"{rules.initial_locomotives} locomotives",
            f"{rules.tunnel_budget} tunnels",
            f"+{rules.tunnel_offer_grant} Tunnels",
            f"at most {rules.max_locomotives_per_line} locomotives per line",
            f"{week_s} s",
            f"week {rules.interchange_first_week}",
            f"at most {rules.interchange_max} per game",
            f"up to {rules.station_cap} stations",
            f"{pins['interchange_boarding_speed_multiplier']}x faster",
        ):
            self.assertIn(fragment, self.text)
        self.assertTrue(rules.auto_assign_on_create)
        self.assertIn("gets a free locomotive automatically", self.text)

    def test_every_action_example_passes_the_act_validator(self) -> None:
        examples = _examples(self.text)
        types = {example["type"] for example in examples}
        for needed in (
            "create_path",
            "replace_path",
            "remove_path",
            "assign_locomotive",
            "attach_carriage",
            "move_locomotive",
            "move_carriage",
            "choose_offer",
            "place_interchange",
        ):
            self.assertIn(needed, types)
        for example in examples:
            decision = parse_reply(json.dumps({"actions": [example]}))
            self.assertEqual(decision.errors, [], example)

    def test_leaves_out_refused_actions_and_stale_rules(self) -> None:
        for stale in (
            '"type": "unassign_locomotive"',
            '"type": "detach_carriage"',
            "A line does nothing until you assign",
            "after unassigning",
            "Reply with ONE JSON object",
            "bridge",
        ):
            self.assertNotIn(stale, self.text)

    def test_agents_get_it_and_the_vlm_does_not(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            game = GameTools(Path(directory), seed=0, rules_preset=PRESET)
            self.assertEqual(game.briefing, self.text)
            request = {"jsonrpc": "2.0", "id": 1, "method": "initialize"}
            sink = io.StringIO()
            serve(game, io.StringIO(json.dumps(request) + "\n"), sink)
            instructions = json.loads(sink.getvalue())["result"]["instructions"]
            self.assertIn(self.text, instructions)
            game.close()
        self.assertNotIn("# Mini Metro agent briefing", system_prompt(PRESET))

    def test_unbriefed_presets_and_unscheduled_maps_keep_the_vlm_briefing(self) -> None:
        self.assertEqual(
            agent_briefing("mm-current-10"), system_prompt("mm-current-10")
        )
        self.assertEqual(
            agent_briefing(PRESET, timed_stations=False),
            system_prompt(PRESET, timed_stations=False),
        )


if __name__ == "__main__":
    unittest.main()
