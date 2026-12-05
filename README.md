<div align="center">

# rl-mini-metro

**Train and evaluate AI agents on Mini Metro.**

<img src="docs/media/opus-5-5-hq.gif" width="720" alt="Claude Opus 5.5 building a London network, 3,430 passengers delivered" />

<sub>Claude Opus 5.5 playing London through pi with the r3b-advise harness: 3,430 passengers delivered.</sub>

</div>

Stations appear across a growing city, passengers of different shapes pile up waiting for a train to their shape, and the game ends the moment one station overflows for too long. To survive you have to keep redrawing a network with a handful of lines, trains and tunnels: a long-horizon planning problem with delayed, compounding consequences.

This repository turns that game into a testbed for two kinds of player:

- **LLM agents** play through four tools served over MCP. The tools are fixed and the agent CLI is pluggable: the same game runs under **Claude Code**, **Codex**, **pi**, **DeepSeek Harness** (`dsh`) or **ZCode**, with each CLI's own tools switched off.
- **RL policies** learn to edit the network. The policy is behaviour-cloned from agent games, then fine-tuned with **PPO** or **GRPO** in a **C reimplementation** of the game built for fast rollouts.

A **meta-harness search** sits between the two: proposer models write new prompts and helper tools for the agent, every candidate is scored on fixed seeds, and the best ones are kept.

## Highlights

- **One game, any agent.** A provider is one short class that tells `harness/run.py` how to launch a CLI with the game server attached. Every game is recorded and can be replayed exactly.
- **Harness search finds large gains.** On held-out cities, the searched harness `r3-b` delivered **867** passengers per game against **292** for a zero-shot prompt with gpt-5.6-luna, and **1,309** against **520** with gpt-6.1-sol (pi, low effort, seeds 4–6). It adds an autopilot between 5-second steps, aimed rescue trains and a guard against stripping a line's last train; see [`meta/variants`](meta/variants/README.md).
- **C simulation for RL.** `CsimEnv` keeps reset, time, demand, weekly offers and actions in C and builds the policy's graph straight from the C world, so a training rollout never touches Python game objects.

## Quickstart

```sh
git clone https://github.com/brian-muen/rl-mini-metro && cd rl-mini-metro
pixi install -e dev
pixi run -e dev build-csim
pixi run -e dev test
```

Play a game with an agent CLI you are logged into:

```sh
pixi run -e dev play-agent --provider claude-code --model sonnet --seed 10
pixi run -e dev play-agent --provider codex --model terra --effort high --seed 10
pixi run -e dev play-agent --provider pi --model luna --variant r3-b --seed 10
pixi run -e dev python scripts/dashboard.py     # browse every game at http://127.0.0.1:8770
```

Run a batch of games across multiple models. Rerunning the command skips completed games:

```sh
pixi run -e dev play-batch --provider claude-code --models opus,sonnet
```

## How it works

```
                 ┌──────────── harness/ ────────────┐
 Claude Code ─┐  │  serve.py: MCP server            │
 Codex ───────┼──┤  observe · act · advance · finish├──► src/  Python game ──► record.json
 pi (+ tools) ┘  │  state text, screenshots, rules  │                              │
                 └──────────────────────────────────┘                              ▼
 meta/  search: propose variant → play seeds → keep the best        rl/  BC → critic warmup → PPO / GRPO
                                                                         rolls out in csim/  (C game)
```

| Folder | What it holds |
|---|---|
| [`src/`](src) | The game: rules and presets, `MiniMetroEnv`, rendering, saves and replayable records |
| [`data/cities/`](data/cities) | London and New York city definitions, separate from source code |
| [`csim/`](csim) | The same game in C, `CsimEnv`, and the policy's graph built from it |
| [`harness/`](harness) | The MCP game server and its tools, and the providers that plug in an agent CLI |
| [`meta/`](meta) | Meta-harness search, harness variants and their lineage, post-mortems, dashboard |
| [`rl/`](rl) | The edit policy and its training: behaviour cloning, critic warmup, PPO, GRPO |
| [`scripts/`](scripts) | Entry points for playing, searching and training |

### Agents and providers

Use a supported agent CLI with your own account and model access. The harness connects it to the game's MCP tools and records each run.

For `dsh`, set `DSH_MODEL` and `DSH_BASE_URL` (or `OPENAI_BASE_URL`) for a Responses-compatible backend. Credentials are read from `OPENAI_API_KEY`, or the environment variable named by `DSH_API_KEY_ENV`. ZCode uses the model selected in its own configuration; set `ZCODE_NO_IMAGES=1` for text-only backends.

Harness variants change the prompt and can add helper tools. Tool-adding variants currently require `--provider pi`.

### Training a policy

1. **Behaviour cloning.** `scripts/export_dataset.py` replay-verifies agent game records and turns each decision into a sample; `pixi run -e dev train-bc` trains the edit policy on them.
2. **Critic warmup.** `scripts/train_critic_warmup.py` fits the value head with the cloned actor frozen, so PPO starts from a critic that already predicts deliveries.
3. **PPO or GRPO.** `pixi run -e dev train-ppo` or `train-grpo` fine-tune on delivery reward. `--csim` plays rollouts in the C game; `--device cuda` keeps the learning step on the GPU.

Weights & Biases logging is off unless `WANDB_MODE=online` and `WANDB_ENTITY` are set.

## License and attribution

The project's code is MIT, see [LICENSE](LICENSE). Mini Metro and its art are © Dinosaur Polo Club. This is an unofficial research project, not affiliated with or endorsed by Dinosaur Polo Club. Much of the Python game derives from [Yanfeng Liu's python_mini_metro](https://github.com/yanfengliu/python_mini_metro) (MIT).
