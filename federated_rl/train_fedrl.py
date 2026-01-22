# federated_rl/train_fedrl.py

import numpy as np
from federated_rl.model import ActorCritic
from federated_rl.client import FederatedClient
from federated_rl.server import FederatedServer

from slicesim.BaseStation import BaseStation
from slicesim.Distributor import Distributor


NUM_BS = 3
TIMESTEPS = 10000

LOCAL_UPDATE_EVERY = 50
FEDAVG_EVERY = 200

STATE_DIM = 13


def build_simulator():
    distributor = Distributor(total_rb=100)
    base_stations = [BaseStation(bs_id=i, distributor=distributor) for i in range(NUM_BS)]
    return base_stations, distributor


def main():
    base_stations, distributor = build_simulator()

    global_model = ActorCritic(state_dim=STATE_DIM)
    server = FederatedServer(global_model)

    for bs in base_stations:
        local_model = ActorCritic(state_dim=STATE_DIM)
        bs.fl_client = FederatedClient(bs_id=bs.bs_id, model=local_model, state_dim=STATE_DIM)
        bs.fl_client.set_weights(server.get_weights())

    rewards = []

    for t in range(TIMESTEPS):

        for bs in base_stations:
            state = bs.get_state_vector()

            # ✅ CHANGED: now we get "action" also
            allocation, action, logp, value, s_tensor = bs.fl_client.act(state)

            if t % 200 == 0:
                print(f"t={t}, BS={bs.bs_id}, raw_allocation={allocation}")

            # apply allocation
            distributor.apply_allocation(bs.slices, allocation)

            # ✅ print applied allocation (real effect)
            if t % 200 == 0:
                total = sum(s.allocated_rb for s in bs.slices.values())
                w_urllc = bs.slices["URLLC"].allocated_rb / total
                w_embb  = bs.slices["eMBB"].allocated_rb / total
                w_mmtc  = bs.slices["mMTC"].allocated_rb / total
                print(f"t={t}, BS={bs.bs_id}, applied_weights={[w_urllc, w_embb, w_mmtc]}")

            bs.run_one_tick()

            reward = bs.compute_reward()
            rewards.append(reward)

            # CHANGED: remember includes action now
            bs.fl_client.remember(
                state=s_tensor,
                action=action,
                logp=logp,
                value=value,
                reward=reward,
                done=False
            )

        # local PPO training
        if t % LOCAL_UPDATE_EVERY == 0 and t > 0:
            for bs in base_stations:
                bs.fl_client.local_train()

        # federated aggregation
        if t % FEDAVG_EVERY == 0 and t > 0:
            weights_list = [bs.fl_client.get_weights() for bs in base_stations]
            new_global = server.fedavg(weights_list)

            for bs in base_stations:
                bs.fl_client.set_weights(new_global)

            avg_r = float(np.mean(rewards[-FEDAVG_EVERY:]))
            print(f"[FedAvg @ step {t}] avg_reward={avg_r:.4f}")

    import torch
    torch.save(server.global_model.state_dict(), "Outputs/global_fedrl_model.pth")
    print("Model saved to Outputs/global_fedrl_model.pth")

    print("Training completed.")


if __name__ == "__main__":
    main()
