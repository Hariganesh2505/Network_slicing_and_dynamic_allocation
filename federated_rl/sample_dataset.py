import numpy as np
import os

def generate_sample_dataset(
    out_path="Datasets/sample_test_data.npz",
    num_steps=2000,
    num_bs=3,
    num_slices=3,
    seed=42
):
    """
    Generates realistic sample demand data for testing:
    - Each timestep has demand per BS per slice
    - demand is in Mbps (example)
    """
    np.random.seed(seed)

    # shape: (T, BS, Slices)
    demands = np.zeros((num_steps, num_bs, num_slices), dtype=np.float32)

    for t in range(num_steps):
        for b in range(num_bs):

            # Slice0 = eMBB heavy traffic
            embb = np.random.uniform(30, 100)

            # Slice1 = URLLC small but strict
            urllc = np.random.uniform(5, 20)

            # Slice2 = mMTC low/medium
            mmtc = np.random.uniform(10, 40)

            demands[t, b, 0] = embb
            demands[t, b, 1] = urllc
            demands[t, b, 2] = mmtc

    os.makedirs(os.path.dirname(out_path), exist_ok=True)
    np.savez(out_path, demands=demands)

    print("✅ Sample test dataset saved at:", out_path)
    print("Dataset shape:", demands.shape)


if __name__ == "__main__":
    generate_sample_dataset()
