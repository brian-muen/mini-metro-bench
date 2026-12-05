# Harness variants

A variant is a folder holding `meta.json` (its `parent`, `origin` and a one-line `summary`) and optionally `prompt.md` (the task prompt), pi extensions (`*.ts`) that add tools, and `tools.txt` naming those tools. Folder names are the ids. `REGISTRY.md` lists every variant with its lineage and scores; rebuild it with `python meta/registry.py`.

- `base`: the built-in task prompt (`harness/run.py`) and the four game tools.
- `seeds/`: the search's starting prompts, from zero-shot to plan-first. Prompt-only, so any provider plays them.
- `evolved/r1-a`: the first searched variant, from `s3-plan-first`. A `step` tool replaces `advance` and runs time in 5 s chunks with an autopilot between them.
- `evolved/r3-b`: the search's final variant, from `r1-a`. Rescue trains are aimed toward the shapes the crowd wants, escalation takes trains from calmer lines, and a guard stops moves that would leave a line with no train. On held-out seeds 4 to 6 it delivered 867 per game with gpt-5.6-luna (292 for `s0-zero-shot`) and 1,309 with gpt-6.1-sol (520).

`r1-a` and `r3-b` add tools through pi extensions, so they play with `--provider pi` only. Each keeps the search's hypothesis and evidence in `RATIONALE.txt`.

```sh
pixi run -e dev play-agent --provider pi --model luna --variant r3-b --seed 4
```
