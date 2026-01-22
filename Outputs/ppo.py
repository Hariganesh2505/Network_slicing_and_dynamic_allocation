# federated_rl/ppo.py
import torch
import torch.nn.functional as F
from torch.optim import Adam


class PPOAgent:
    def __init__(
        self,
        model,
        lr=3e-4,
        gamma=0.99,
        clip_eps=0.2,
        vf_coef=0.5,
        ent_coef=0.20,          # ✅ more entropy = less collapse
        min_buffer=64,
        alpha_min=0.5,          # ✅ prevents near-zero alpha
        alpha_max=20.0,         # ✅ prevents sharp deterministic policy
        temperature=1.5,        # ✅ smooths logits
    ):
        self.model = model
        self.opt = Adam(self.model.parameters(), lr=lr)

        self.gamma = gamma
        self.clip_eps = clip_eps
        self.vf_coef = vf_coef
        self.ent_coef = ent_coef
        self.min_buffer = min_buffer

        # ✅ Dirichlet stability controls
        self.alpha_min = alpha_min
        self.alpha_max = alpha_max
        self.temperature = temperature

        self.buffer = []

    def add(self, transition: dict):
        self.buffer.append(transition)

    def clear(self):
        self.buffer.clear()

    def _compute_returns_advantages(self):
        rewards = [t["reward"] for t in self.buffer]
        dones = [t["done"] for t in self.buffer]

        values = torch.cat([t["value"] for t in self.buffer]).squeeze(-1).detach()

        returns = []
        R = 0.0
        for r, d in zip(reversed(rewards), reversed(dones)):
            if d:
                R = 0.0
            R = r + self.gamma * R
            returns.insert(0, R)

        returns = torch.tensor(returns, dtype=torch.float32)
        adv = returns - values
        adv = (adv - adv.mean()) / (adv.std() + 1e-8)
        return returns, adv

    def update(self, epochs=4):
        if len(self.buffer) < self.min_buffer:
            return {"updated": False, "buffer": len(self.buffer)}

        states = torch.cat([t["state"] for t in self.buffer])         # [B, state_dim]
        actions = torch.cat([t["action"] for t in self.buffer])       # [B, 3]
        old_logps = torch.cat([t["logp"] for t in self.buffer]).detach().squeeze(-1)

        returns, adv = self._compute_returns_advantages()

        for _ in range(epochs):
            logits, values = self.model(states)

            # ✅ Temperature scaling (prevents extreme policy)
            logits = logits / self.temperature

            # ✅ Dirichlet policy
            alpha = F.softplus(logits) + 1e-3
            alpha = torch.clamp(alpha, self.alpha_min, self.alpha_max)

            dist = torch.distributions.Dirichlet(alpha)

            logps = dist.log_prob(actions)  # [B]
            ratio = torch.exp(logps - old_logps)

            surr1 = ratio * adv
            surr2 = torch.clamp(ratio, 1.0 - self.clip_eps, 1.0 + self.clip_eps) * adv
            policy_loss = -torch.min(surr1, surr2).mean()

            value_loss = F.mse_loss(values.squeeze(-1), returns)

            entropy = dist.entropy().mean()
            loss = policy_loss + self.vf_coef * value_loss - self.ent_coef * entropy

            self.opt.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(self.model.parameters(), 1.0)
            self.opt.step()

        stats = {"updated": True, "buffer": len(self.buffer)}
        self.clear()
        return stats
