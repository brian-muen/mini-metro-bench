"""State-only GAIL reward for PPO (2026-12-02 experiment).

A discriminator D (a small EditPolicy whose value head is the logit) learns to tell
expert states (the BC expert corpus) from the policy's own rollout states. Each PPO
decision then gets an extra actor-only reward

    gail_coef * clamp(logit D(s_t), -GAIL_CLIP, GAIL_CLIP) * elapsed_s(t)

where elapsed_s is the game time the decision covers, so the reward is a rate per
game second: the policy cannot farm it with zero-wait decisions. Like the shaping
terms, it changes the actor's advantages only; the critic keeps learning the
delivery return. D is trained a few minibatches per PPO update and lives only in
memory (a resumed run starts a fresh D).
"""

from __future__ import annotations

import random
from pathlib import Path

import torch
import torch.nn.functional as F

GAIL_CLIP = 5.0
_STATE: dict = {}


class Discriminator:
    def __init__(self, config, device):
        from rl.model import EditPolicy
        from rl.training import load_corpus

        dirs = [Path(p) for p in config.gail_expert]
        corpus = load_corpus(dirs, exact_only=False, workers=1)
        self.expert = [s.graph for s in corpus.splits["train"]]
        if not self.expert:
            raise ValueError(f"no expert training states in {config.gail_expert}")
        self.device = device
        self.net = EditPolicy(hidden=config.gail_hidden, layers=2).to(device)
        self.opt = torch.optim.Adam(self.net.parameters(), lr=config.gail_lr)
        self.rng = random.Random(config.seed)
        self.steps = config.gail_steps
        self.batch = 64
        self.last = {}

    def logits(self, graphs):
        from rl.model import collate

        out = []
        self.net.eval()
        with torch.no_grad():
            for i in range(0, len(graphs), 256):
                batch = collate(graphs[i : i + 256]).to(self.device)
                out.append(self.net(batch)["value"].float().view(-1).cpu())
        return torch.cat(out)

    def update(self, policy_graphs):
        from rl.model import collate

        self.net.train()
        losses, accs = [], []
        for _ in range(self.steps):
            pol = self.rng.sample(policy_graphs, min(self.batch, len(policy_graphs)))
            exp = self.rng.sample(self.expert, len(pol))
            batch = collate(exp + pol).to(self.device)
            target = torch.cat([torch.ones(len(exp)), torch.zeros(len(pol))]).to(self.device)
            logit = self.net(batch)["value"].float().view(-1)
            loss = F.binary_cross_entropy_with_logits(logit, target)
            self.opt.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(self.net.parameters(), 1.0)
            self.opt.step()
            losses.append(float(loss))
            accs.append(float(((logit > 0).float() == target).float().mean()))
        self.last = {
            "gail_d_loss": sum(losses) / len(losses),
            "gail_d_acc": sum(accs) / len(accs),
        }

    def terms(self, trajectory, config):
        graphs = [s.graph for s in trajectory.episode.steps]
        logit = self.logits(graphs).clamp(-GAIL_CLIP, GAIL_CLIP)
        return [
            config.gail_coef * float(x) * (dt / 1000.0)
            for x, dt in zip(logit, trajectory.elapsed_ms)
        ]


def discriminator(config, device):
    key = (tuple(config.gail_expert), str(device))
    if _STATE.get("key") != key:
        _STATE["key"], _STATE["d"] = key, Discriminator(config, device)
    return _STATE["d"]
