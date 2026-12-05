"""Runtime-independent, recorded game tools for a single persistent agent session."""

from __future__ import annotations

import base64
import json
import threading
import time
from pathlib import Path
from typing import Any

import pygame

from harness.briefing import agent_briefing
from harness.frame import render_frame, render_play_frame
from harness.game import TurnClock, advance_turn, new_env
from harness.prompt import describe_state, parse_reply
from harness.records.record import load_record
from rules_presets import VLM_RULES_PRESET
from state_digest import state_summary


def _schema(properties: dict, required: list[str] | None = None) -> dict:
    return {
        "type": "object",
        "properties": properties,
        "required": required or [],
        "additionalProperties": False,
    }


TOOLS = [
    {
        "name": "observe",
        "description": "Inspect current state without running game time. Set image=true for a screenshot.",
        "inputSchema": _schema({"image": {"type": "boolean", "default": False}}),
    },
    {
        "name": "act",
        "description": "Apply up to 8 game actions in order, without advancing time. Returns individual accept/reject reasons and updated state.",
        "inputSchema": _schema(
            {
                "actions": {
                    "type": "array",
                    "minItems": 1,
                    "maxItems": 8,
                    "items": {"type": "object"},
                },
                "plan": {"type": "string", "maxLength": 2000},
            },
            ["actions"],
        ),
    },
    {
        "name": "advance",
        "description": "Run 0.1 to 30 seconds of game time, stopping at a new station, weekly offer, or game over. Returns updated state; inspect actual time advanced.",
        "inputSchema": _schema(
            {"seconds": {"type": "number", "minimum": 0.1, "maximum": 30}}, ["seconds"]
        ),
    },
    {
        "name": "finish",
        "description": "Save and end this session. Before game over this is a voluntary early stop, not a completed lifetime score.",
        "inputSchema": _schema(
            {"reason": {"type": "string", "minLength": 1, "maxLength": 2000}},
            ["reason"],
        ),
    },
]


def _text(value: str) -> dict:
    return {"type": "text", "text": value}


def _no_calls_yet(directory: Path) -> bool:
    """True when an earlier server started on this folder and no game call was made. An MCP
    client may start the server once to probe it and again to serve; that probe's record is
    empty, so the serving process may take the folder over."""
    path = directory / "summary.json"
    if not path.exists():
        return False
    summary = json.loads(path.read_text(encoding="utf-8"))
    # A probe the CLI closed before any call leaves "disconnected" behind; it is still no game.
    return summary.get("tool_calls") == 0 and summary.get("termination") in (
        None,
        "disconnected",
    )


def _resumable_record(
    directory: Path, *, seed: int, map_id: str | None, rules_preset: str
) -> tuple[Any, Any]:
    """The record in ``directory`` and a new recording env for it, after the cheap checks that
    it is the game this server was started for (same seed, same rules preset)."""

    path = directory / "record.json"
    record = load_record(path)
    if record.seed != seed:
        raise ValueError(
            f"cannot resume {path}: the record is seed {record.seed} but the server was "
            f"started with seed {seed}; resume with --seed {record.seed}"
        )
    env = new_env(seed, map_id, rules_preset=rules_preset, meta=record.meta)
    if env.rules_preset.name != record.rules_preset:
        raise ValueError(
            f"cannot resume {path}: the record was played under rules preset "
            f"{record.rules_preset!r} but the server was started with {env.rules_preset.name!r}; "
            f"resume with --rules-preset {record.rules_preset}"
        )
    return record, env


def _replay(record: Any, env: Any, path: Path, progress=lambda done: None) -> int:
    """Replay every recorded call into ``env`` and return the number of 60 Hz steps it ran.
    Replaying re-records the same calls, so the resumed record is the one that was cut off; any
    call that turns out differently stops the resume instead of continuing a different game.
    A long game has around 100,000 recorded steps and takes minutes to replay."""

    steps = 0
    for index, call in enumerate(record.calls):
        if index % 1000 == 0:
            progress(index)
        if call.action == {"type": "noop"} and call.dt_ms is not None:
            info = env.step_noop(call.dt_ms)[2]
            steps += call.dt_ms > 0
        else:
            info = env.step(call.action, dt_ms=call.dt_ms)[3]
        if bool(info.get("action_ok")) != call.ok:
            raise ValueError(
                f"cannot resume {path}: replaying call {index} ({call.action!r}) was "
                f"{'accepted' if info.get('action_ok') else 'rejected'}, but the record says "
                f"{'accepted' if call.ok else 'rejected'}; the record does not replay under "
                "this code, so start the seed over instead"
            )
    rebuilt = state_summary(env.mediator)
    differing = sorted(
        k for k in record.final_state if rebuilt.get(k) != record.final_state[k]
    )
    if differing:
        raise ValueError(
            f"cannot resume {path}: after replaying all {len(record.calls)} calls the game "
            f"differs from the record in {differing}; start the seed over instead"
        )
    progress(len(record.calls))
    return steps


class GameTools:
    # How long a tool call waits for a resumed game's replay before answering that the game is
    # still being restored. A client that drops a slow MCP server (agy does) or a slow tool call
    # keeps the session alive this way.
    restore_wait_s = 45.0

    def __init__(
        self,
        directory: Path,
        *,
        seed: int,
        max_calls: int = 1000,
        rules_preset: str = VLM_RULES_PRESET,
        map_id: str | None = None,
        save_frames: bool = False,
        images: bool = True,
        resume: bool = False,
        bc_checkpoint: Path | None = None,
        takeover_ms: int = 0,
    ) -> None:
        if type(max_calls) is not int or max_calls <= 0:
            raise ValueError(f"max_calls got {max_calls!r}; use a positive integer")
        self.directory = directory
        played = (directory / "record.json").exists() and not _no_calls_yet(directory)
        if played and not resume:
            raise ValueError(
                f"Game record already exists at {directory / 'record.json'} with game calls "
                "recorded; use a fresh run directory, or start the server with --resume to "
                "continue that game (reconnecting must never reset a game)"
            )
        directory.mkdir(parents=True, exist_ok=True)
        # A resumed game is rebuilt on a background thread, so the server answers initialize and
        # tools/list at once; tool calls wait for it (see call).
        self._restored = threading.Event()
        self._restore_error: BaseException | None = None
        self._replayed = 0
        record = None
        if played:
            record, self.env = _resumable_record(
                directory, seed=seed, map_id=map_id, rules_preset=rules_preset
            )
        else:
            self.env = new_env(
                seed,
                map_id,
                rules_preset=rules_preset,
                meta={"driver": "native-agent", "run": directory.name},
            )
        self.briefing = agent_briefing(
            rules_preset,
            timed_stations=self.env.mediator.map_definition.station_schedule
            is not None,
        )
        # False: observe(image=true) answers in text, for model APIs that reject tool-result images.
        self.images = images
        self.seed, self.max_calls = seed, max_calls
        self.calls = self.rejected = self.turns = 0
        self.clock = TurnClock()
        saved: dict = {}
        if record is not None:
            # Counters and the turn clock come from the cut-off game's last summary. Games
            # saved before the clock was recorded rebuild its step phase from the record and
            # lose at most one step's worth of carried time.
            prior = json.loads((directory / "summary.json").read_text(encoding="utf-8"))
            self.calls = prior["tool_calls"]
            self.turns = prior["turns"]
            self.rejected = prior["rejected_actions"]
            saved = prior.get("turn_clock") or {}
        self.termination: str | None = None
        self.reason = ""
        self.save_frames = save_frames
        # When the previous call returned, so each log row says how long the agent took.
        self._last_return: float | None = None
        self.closed = False
        self.busy = False
        self.stop_requested = False
        # Expert takeover (DAgger): a BC policy plays the opening on this same recorded
        # env, then the agent continues from that state. The record holds both parts;
        # takeover.json says where the agent's own play begins.
        self.takeover: dict | None = None
        if record is None:
            if bc_checkpoint is not None:
                self.takeover = self._bc_prefix(Path(bc_checkpoint), takeover_ms)
                (directory / "takeover.json").write_text(
                    json.dumps(self.takeover, indent=2) + "\n"
                )
                if self.env.mediator.is_game_over:
                    self.termination = "game_over"
            self._save()
            self._restored.set()
        else:
            self._to_replay = len(record.calls)
            threading.Thread(
                target=self._restore, args=(record, saved), daemon=True
            ).start()

    def _restore(self, record: Any, saved: dict) -> None:
        try:
            steps = _replay(
                record,
                self.env,
                self.directory / "record.json",
                progress=lambda done: setattr(self, "_replayed", done),
            )
            self.clock = TurnClock(
                saved.get("step_index", steps), saved.get("carry_ms", 0)
            )
            self._save()
        except BaseException as error:  # reported to the agent by call()
            self._restore_error = error
        finally:
            self._restored.set()

    def wait_restored(self, timeout: float | None = None) -> bool:
        """Whether the game is ready to play, waiting up to ``timeout`` seconds for a resume."""
        return self._restored.wait(timeout)

    def _bc_prefix(self, checkpoint: Path, takeover_ms: int) -> dict:
        from rl.play import play_game, policy_ranker
        from rl.training import load_policy

        policy, meta = load_policy(checkpoint)
        if meta["rules_preset"] != self.env.rules_preset.name:
            raise ValueError(
                f"{checkpoint} was trained on {meta['rules_preset']!r}, the game is "
                f"{self.env.rules_preset.name!r}"
            )
        result, _ = play_game(
            policy_ranker(policy), self.seed, meta["rules_preset"],
            max_ms=takeover_ms, env=self.env,
        )
        m = self.env.mediator
        return {
            "bc_checkpoint": str(checkpoint),
            "takeover_ms": takeover_ms,
            "start_ms": m.time_ms,
            "start_deliveries": m.deliveries,
            "start_calls": len(getattr(self.env, "_calls", [])),
            "bc_game_over": m.is_game_over,
            "bc_decisions": result.decisions,
        }

    def summary(self) -> dict:
        m = self.env.mediator
        return {
            "seed": self.seed,
            "map_id": m.map_definition.map_id,
            "rules_preset": self.env.rules_preset.name,
            "deliveries": m.deliveries,
            "sim_time_ms": m.time_ms,
            "sim_steps": m.steps,
            "game_over": m.is_game_over,
            "turns": self.turns,
            "tool_calls": self.calls,
            "rejected_actions": self.rejected,
            "termination": self.termination,
            "reason": self.reason,
            "aborted": self.reason if self.termination == "disconnected" else None,
            # What a resume needs beyond the record: the 60 Hz step phase and owed time.
            "turn_clock": {
                "step_index": self.clock.step_index,
                "carry_ms": self.clock.carry_ms,
            },
            **({"takeover": self.takeover} if getattr(self, "takeover", None) else {}),
        }

    def _save(self) -> None:
        # Publish a complete record, including partial games, without a half-written file.
        temporary = self.directory / "record.pending.json"
        self.env.save(str(temporary))
        temporary.replace(self.directory / "record.json")
        temporary = self.directory / "summary.pending.json"
        temporary.write_text(
            json.dumps(self.summary(), indent=2) + "\n", encoding="utf-8"
        )
        temporary.replace(self.directory / "summary.json")

    def close(self) -> None:
        if self.closed:
            return
        if not self._restored.is_set() or self._restore_error is not None:
            # The record on disk is still the cut-off game; a half-replayed env must never
            # overwrite it.
            self.closed = True
            return
        if self.termination is None:
            self.termination = "disconnected"
            self.reason = (
                "Agent disconnected before game over or finish; this is a partial run."
            )
        self._save()
        self.closed = True

    def _state(self, feedback: list[str] | None = None, plan: str = "") -> str:
        return describe_state(
            self.env.mediator, self.env.observe(), feedback=feedback, plan=plan
        )

    def call(self, name: str, arguments: Any) -> dict:
        if not self._restored.wait(self.restore_wait_s):
            return {
                "content": [
                    _text(
                        "The game is still being restored after a reconnect: "
                        f"{self._replayed:,} of {self._to_replay:,} recorded steps replayed. "
                        "Nothing was played and no game time passed; call observe again."
                    )
                ]
            }
        if self._restore_error is not None:
            return {
                "isError": True,
                "content": [
                    _text(
                        f"The cut-off game could not be restored: {self._restore_error}"
                    )
                ],
            }
        # A shutdown signal must not interrupt RecordingEnv halfway through a step.
        self.busy = True
        try:
            return self._call(name, arguments)
        finally:
            self.busy = False

    def _call(self, name: str, arguments: Any) -> dict:
        if self.termination is not None:
            return {
                "content": [
                    _text(
                        f"Session ended: {self.termination}; {self.reason}. "
                        + json.dumps(self.summary())
                    )
                ]
            }
        self.calls += 1
        started = time.monotonic()
        wait_ms = (
            None
            if self._last_return is None
            else round((started - self._last_return) * 1000)
        )
        try:
            content = self._execute(name, arguments)
            result = {"content": content}
        except (ValueError, TypeError) as error:
            result = {"content": [_text(str(error))], "isError": True}
        # The game's own work on the call, before the frame and the record write.
        duration_ms = round((time.monotonic() - started) * 1000)
        if self.env.mediator.is_game_over:
            self.termination = "game_over"
        elif self.calls >= self.max_calls and self.termination is None:
            self.termination = "tool_budget"
            self.reason = f"Tool budget {self.max_calls} exhausted; score is capped, not lifetime."
        if self.termination:
            result["content"].append(_text("STOP: " + json.dumps(self.summary())))
        frame_error = None
        if self.save_frames:
            # Every call, whatever the agent asked to see, so a run can be watched back.
            # A picture is for people only: failing to save one must not lose the call.
            frame = self.directory / "frames" / f"turn{self.calls:04d}.png"
            try:
                frame.parent.mkdir(exist_ok=True)
                frame.write_bytes(render_play_frame(self.env.mediator))
            except (pygame.error, OSError) as error:
                frame_error = (
                    f"{frame.name} not saved: {error}; the call itself was applied"
                )
        with (self.directory / "tools.jsonl").open("a", encoding="utf-8") as stream:
            stream.write(
                json.dumps(
                    {
                        "call": self.calls,
                        "name": name,
                        "arguments": arguments,
                        "error": result.get("isError", False),
                        "wait_ms": wait_ms,
                        "duration_ms": duration_ms,
                        **({"frame_error": frame_error} if frame_error else {}),
                        "state_text": content[0]["text"]
                        if not result.get("isError")
                        else result["content"][0]["text"],
                        **self.summary(),
                    }
                )
                + "\n"
            )
        self._save()
        self._last_return = time.monotonic()
        return result

    def _execute(self, name: str, args: Any) -> list[dict]:
        definition = next((t for t in TOOLS if t["name"] == name), None)
        if definition is None:
            raise ValueError(
                f"Unknown tool {name!r}; use observe, act, advance, or finish"
            )
        schema = definition["inputSchema"]
        if (
            not isinstance(args, dict)
            or set(args) - set(schema["properties"])
            or any(k not in args for k in schema["required"])
        ):
            raise ValueError(
                f"Invalid arguments for {name}: {args!r}; required {schema['required']}, allowed {list(schema['properties'])}"
            )
        if name == "observe":
            if type(args.get("image", False)) is not bool:
                raise ValueError(
                    f"observe image got {args['image']!r}; use true or false"
                )
            content = [_text(self._state())]
            if args.get("image", False) and not self.images:
                content.append(
                    _text(
                        "Screenshots are off in this run; the text state above is complete."
                    )
                )
            elif args.get("image", False):
                png = render_frame(self.env.mediator)
                content.append(
                    {
                        "type": "image",
                        "mimeType": "image/png",
                        "data": base64.b64encode(png).decode("ascii"),
                    }
                )
            return content
        if name == "finish":
            reason = args["reason"]
            if not isinstance(reason, str) or not 1 <= len(reason) <= 2000:
                raise ValueError(
                    f"finish reason got {reason!r}; use 1 to 2000 characters"
                )
            self.termination, self.reason = "agent_stopped", reason
            return [_text(self._state())]
        if name == "advance":
            seconds = args["seconds"]
            if type(seconds) not in (float, int) or not 0.1 <= seconds <= 30:
                raise ValueError(
                    f"advance seconds got {seconds!r}; use a finite number from 0.1 to 30"
                )
            advance_turn(self.env, round(seconds * 1000), self.clock)
            self.turns += 1
            return [_text(self._state())]
        actions, plan = args["actions"], args.get("plan", "")
        if (
            not isinstance(actions, list)
            or not 1 <= len(actions) <= 8
            or not isinstance(plan, str)
            or len(plan) > 2000
        ):
            raise ValueError(
                f"Invalid act arguments {args!r}; provide 1 to 8 actions and a plan of at most 2000 characters"
            )
        decision = parse_reply(json.dumps({"actions": actions, "plan": plan}))
        if decision.errors or decision.dropped or len(decision.actions) != len(actions):
            raise ValueError(
                f"Invalid act actions {actions!r}: {decision.errors}; follow the game action schemas in the briefing"
            )
        feedback = []
        for action in decision.actions:
            _, _, _, info = self.env.step(action, dt_ms=0)
            if info["action_ok"]:
                feedback.append(f"ACCEPTED: {json.dumps(action)}")
            else:
                self.rejected += 1
                feedback.append(
                    f"REJECTED: {json.dumps(action)}: {info.get('rejection')}"
                )
        return [_text(self._state(feedback, plan))]
