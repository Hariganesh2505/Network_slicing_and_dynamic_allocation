# federated_rl/test_fedrl.py

import os
import csv
import torch
import numpy as np

from federated_rl.model import ActorCritic
from federated_rl.client import FederatedClient

from slicesim.BaseStation import BaseStation
from slicesim.Distributor import Distributor


NUM_BS = 3
STATE_DIM = 13
ACTION_DIM = 3  # URLLC, eMBB, mMTC
TEST_TIMESTEPS = 2000


def build_simulator():
    distributor = Distributor(total_rb=100)
    base_stations = [BaseStation(bs_id=i, distributor=distributor) for i in range(NUM_BS)]
    return base_stations, distributor


def get_slice_weights(bs):
    """
    Returns slice weights based on allocated RB.
    """
    total = sum(s.allocated_rb for s in bs.slices.values())
    if total <= 0:
        return 0.0, 0.0, 0.0

    w_urllc = bs.slices["URLLC"].allocated_rb / total
    w_embb = bs.slices["eMBB"].allocated_rb / total
    w_mmtc = bs.slices["mMTC"].allocated_rb / total

    return float(w_urllc), float(w_embb), float(w_mmtc)


def main():
    print("=" * 70)
    print("FEDERATED RL TESTING STARTED")
    print("=" * 70)

    os.makedirs("Outputs", exist_ok=True)

    base_stations, distributor = build_simulator()

    model_path = os.path.join("Outputs", "global_fedrl_model.pth")
    if not os.path.exists(model_path):
        print(f"ERROR: Model file not found: {model_path}")
        print("Run training first to generate Outputs/global_fedrl_model.pth")
        return

    # Create model EXACTLY like training
    global_model = ActorCritic(state_dim=STATE_DIM, action_dim=ACTION_DIM)

    # Safe checkpoint loading (handles dict or raw state_dict)
    ckpt = torch.load(model_path, map_location="cpu")
    if isinstance(ckpt, dict) and "model_state_dict" in ckpt:
        global_model.load_state_dict(ckpt["model_state_dict"])
    else:
        global_model.load_state_dict(ckpt)

    global_model.eval()
    print(f"Loaded trained model from: {model_path}")

    # Attach test clients
    for bs in base_stations:
        bs.fl_client = FederatedClient(bs_id=bs.bs_id, model=global_model, state_dim=STATE_DIM)

    # ---------------- CSV logging setup ----------------
    log_path = "Outputs/test_metrics.csv"

    with open(log_path, "w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow([
            "step", "avg_reward",
            "bs0_w_urllc", "bs0_w_embb", "bs0_w_mmtc",
            "bs1_w_urllc", "bs1_w_embb", "bs1_w_mmtc",
            "bs2_w_urllc", "bs2_w_embb", "bs2_w_mmtc"
        ])

    rewards = []

    # ---------------- Testing loop ----------------
    for t in range(TEST_TIMESTEPS):

        for bs in base_stations:
            state = bs.get_state_vector()

            allocation, action, logp, value, s_tensor = bs.fl_client.act(state)

            if t % 200 == 0:
                print(f"t={t}, BS={bs.bs_id}, raw_allocation={allocation}")

            distributor.apply_allocation(bs.slices, allocation)

            if t % 200 == 0:
                w_urllc, w_embb, w_mmtc = get_slice_weights(bs)
                print(
                    f"t={t}, BS={bs.bs_id}, applied_weights="
                    f"{[round(w_urllc,2), round(w_embb,2), round(w_mmtc,2)]}"
                )

            bs.run_one_tick()
            reward = bs.compute_reward()
            rewards.append(float(reward))

        # ---------------- Avg reward window ----------------
        avg_r = None
        if t > 0:
            window = 200 * NUM_BS
            if len(rewards) >= window:
                avg_r = float(np.mean(rewards[-window:]))
            else:
                avg_r = float(np.mean(rewards))

        # Print every 200 steps
        if t % 200 == 0 and t > 0:
            print(f"[TEST @ step {t}] avg_reward={avg_r:.4f}")

        # ---------------- Log slice weights ----------------
        w0 = get_slice_weights(base_stations[0])
        w1 = get_slice_weights(base_stations[1])
        w2 = get_slice_weights(base_stations[2])

        with open(log_path, "a", newline="") as f:
            writer = csv.writer(f)
            writer.writerow([
                t,
                avg_r if avg_r is not None else "",
                round(w0[0], 4), round(w0[1], 4), round(w0[2], 4),
                round(w1[0], 4), round(w1[1], 4), round(w1[2], 4),
                round(w2[0], 4), round(w2[1], 4), round(w2[2], 4),
            ])

    final_avg = float(np.mean(rewards))
    print("=" * 70)
    print(f"TEST COMPLETED | Overall Avg Reward = {final_avg:.4f}")
    print(f"Saved test metrics to: {log_path}")
    print("=" * 70)


if __name__ == "__main__":
    main()

