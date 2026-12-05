"""Add zero-initialised global-attention blocks to an edit-policy checkpoint.

The new blocks start as the identity, so the grafted checkpoint scores every state
exactly as the source does; PPO or BC then learns to use them. Every other field of
the checkpoint (rules preset, corpus digest, provenance) is kept.

Example: python scripts/graft_attention.py output/edit-policy/ppo-d2lr1e4/best.pt \
             output/edit-policy/graft-attn2.pt --layers 2
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import rl  # noqa: E402,F401
from rl.model import EditPolicy  # noqa: E402


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("source", type=Path)
    parser.add_argument("out", type=Path)
    parser.add_argument("--layers", type=int, default=2)
    args = parser.parse_args()
    if args.out.exists():
        raise SystemExit(f"{args.out} exists; choose a new path")
    payload = torch.load(args.source, map_location="cpu", weights_only=True)
    config = json.loads(payload["config"])
    if config.get("attention_layers", 0):
        raise SystemExit(f"{args.source} already has attention_layers={config['attention_layers']}")
    config["attention_layers"] = args.layers
    torch.manual_seed(0)
    policy = EditPolicy(
        hidden=config["hidden"], layers=config["layers"], attention_layers=args.layers
    )
    missing, unexpected = policy.load_state_dict(payload["state_dict"], strict=False)
    if unexpected or any(not key.startswith("attention.") for key in missing):
        raise SystemExit(f"state_dict mismatch: missing {missing}, unexpected {unexpected}")
    payload["config"] = json.dumps(config)
    payload["state_dict"] = policy.state_dict()
    torch.save(payload, args.out)
    added = sum(p.numel() for n, p in policy.named_parameters() if n.startswith("attention."))
    print(f"{args.out}: +{args.layers} attention blocks, +{added} parameters")


if __name__ == "__main__":
    main()
