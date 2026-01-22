# federated_rl/server.py
import torch


class FederatedServer:
    def __init__(self, global_model):
        self.global_model = global_model

    def get_weights(self):
        return {k: v.detach().cpu().clone() for k, v in self.global_model.state_dict().items()}

    def set_weights(self, weights):
        self.global_model.load_state_dict(weights)

    def fedavg(self, client_weights_list):
        """
        FedAvg aggregation.
        """
        new_state = {}
        keys = client_weights_list[0].keys()

        for k in keys:
            new_state[k] = torch.stack([cw[k] for cw in client_weights_list], dim=0).mean(dim=0)

        self.set_weights(new_state)
        return new_state
