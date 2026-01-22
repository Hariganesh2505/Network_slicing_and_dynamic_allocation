# federated_rl/model.py
import torch
import torch.nn as nn
import torch.nn.functional as F


class ActorCritic(nn.Module):
    """
    Actor-Critic network:
      - Actor outputs logits for 3 actions (URLLC/eMBB/mMTC)
      - Critic outputs V(s)
    """

    def __init__(self, state_dim: int, hidden: int = 128, action_dim: int = 3):
        super().__init__()

        self.shared = nn.Sequential(
            nn.Linear(state_dim, hidden),
            nn.ReLU(),
            nn.Linear(hidden, hidden),
            nn.ReLU(),
        )

        self.actor = nn.Linear(hidden, action_dim)   # logits
        self.critic = nn.Linear(hidden, 1)          # V(s)

    def forward(self, x):
        z = self.shared(x)
        logits = self.actor(z)
        value = self.critic(z)
        return logits, value

    def act(self, state_tensor):
        """
        Returns:
          allocation: softmax probs [w_urllc, w_embb, w_mmtc]
          action: sampled action index (0/1/2)
          log_prob: log probability of sampled action
          value: critic value
        """
        logits, value = self.forward(state_tensor)

        probs = F.softmax(logits, dim=-1)
        dist = torch.distributions.Categorical(probs=probs)

        action = dist.sample()               # 0/1/2
        log_prob = dist.log_prob(action)

        allocation = probs                   # weights
        return allocation, action, log_prob, value
