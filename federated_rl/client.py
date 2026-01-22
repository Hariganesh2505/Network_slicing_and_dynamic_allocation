# federated_rl/client.py

import torch
import numpy as np
import torch.nn.functional as F

from federated_rl.ppo import PPOAgent


class FederatedClient:
    def __init__(self, bs_id: int, model, state_dim: int):
        # Confirm which PPO file is being used
        import federated_rl.ppo
        print("PPO imported from:", federated_rl.ppo.__file__)

        self.bs_id = bs_id
        self.model = model
        self.state_dim = state_dim
        self.ppo = PPOAgent(self.model)

    def set_weights(self, weights):
        self.model.load_state_dict(weights)

    def get_weights(self):
        return {k: v.detach().cpu().clone() for k, v in self.model.state_dict().items()}

    def state_tensor(self, state_vec):
        return torch.tensor(state_vec, dtype=torch.float32).reshape(1, -1)

    def act(self, state):
        state_tensor = torch.tensor(state, dtype=torch.float32).unsqueeze(0)

        logits, value = self.model(state_tensor)

        alpha = F.softplus(logits) + 1e-3
        dist = torch.distributions.Dirichlet(alpha)

        action = dist.sample()               # [1,3]
        logp = dist.log_prob(action)         # [1]

        allocation = action.squeeze(0).detach().numpy()

        return allocation, action.detach(), logp.detach(), value.detach(), state_tensor

    def remember(self, state, action, logp, value, reward, done=False):
        """
        Store transition into PPO buffer.
        Shapes stored must match PPO update:
          state  : [1, state_dim]
          action : [1, 3]
          logp   : [1]
        """
        self.ppo.add({
            "state": state.detach(),         # [1,state_dim]
            "action": action.detach(),       # [1,3]
            "logp": logp.detach(),           # [1]
            "value": value.detach(),         # [1,1]
            "reward": float(reward),
            "done": bool(done),
        })

    def local_train(self):
        return self.ppo.update()
