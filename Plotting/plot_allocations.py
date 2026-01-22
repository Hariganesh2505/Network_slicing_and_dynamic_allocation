import pandas as pd
import matplotlib.pyplot as plt
import os

os.makedirs("Outputs", exist_ok=True)

df = pd.read_csv("Outputs/test_metrics.csv")

# Reward plot
plt.figure()
df["avg_reward"] = pd.to_numeric(df["avg_reward"], errors="coerce")
plt.plot(df["step"], df["avg_reward"])
plt.xlabel("Step")
plt.ylabel("Avg Reward")
plt.title("Testing: Avg Reward vs Step")
plt.grid(True)
plt.savefig("Outputs/test_avg_reward.png")
print("Saved Outputs/test_avg_reward.png")

# Allocation plot for BS0
plt.figure()
plt.plot(df["step"], df["bs0_w_urllc"], label="URLLC")
plt.plot(df["step"], df["bs0_w_embb"], label="eMBB")
plt.plot(df["step"], df["bs0_w_mmtc"], label="mMTC")
plt.xlabel("Step")
plt.ylabel("Slice Weight")
plt.title("BS0 Slice Allocation Weights")
plt.legend()
plt.grid(True)
plt.savefig("Outputs/bs0_allocations.png")
print("Saved Outputs/bs0_allocations.png")

# Allocation plot for BS1
plt.figure()
plt.plot(df["step"], df["bs1_w_urllc"], label="URLLC")
plt.plot(df["step"], df["bs1_w_embb"], label="eMBB")
plt.plot(df["step"], df["bs1_w_mmtc"], label="mMTC")
plt.xlabel("Step")
plt.ylabel("Slice Weight")
plt.title("BS1 Slice Allocation Weights")
plt.legend()
plt.grid(True)
plt.savefig("Outputs/bs1_allocations.png")
print("Saved Outputs/bs1_allocations.png")

# Allocation plot for BS2
plt.figure()
plt.plot(df["step"], df["bs2_w_urllc"], label="URLLC")
plt.plot(df["step"], df["bs2_w_embb"], label="eMBB")
plt.plot(df["step"], df["bs2_w_mmtc"], label="mMTC")
plt.xlabel("Step")
plt.ylabel("Slice Weight")
plt.title("BS2 Slice Allocation Weights")
plt.legend()
plt.grid(True)
plt.savefig("Outputs/bs2_allocations.png")
print("Saved Outputs/bs2_allocations.png")

print("All graphs generated successfully.")
