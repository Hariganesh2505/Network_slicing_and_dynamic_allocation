import os
import pandas as pd
import matplotlib.pyplot as plt

OUTPUT_DIR = "Outputs"
possible_files = [
    "training_log.csv",
    "reward_log.csv",
    "metrics.csv",
]

# Find which log exists
log_file = None
for f in possible_files:
    path = os.path.join(OUTPUT_DIR, f)
    if os.path.exists(path):
        log_file = path
        break

if log_file is None:
    print("No CSV log found in Outputs/.")
    print("Check Outputs folder and tell me what files exist.")
    exit()

print(f"Using log file: {log_file}")
df = pd.read_csv(log_file)
print("Columns:", df.columns)

# Try plotting reward
reward_cols = [c for c in df.columns if "reward" in c.lower()]
if reward_cols:
    plt.figure()
    plt.plot(df[reward_cols[0]])
    plt.title("Reward Curve")
    plt.xlabel("Step / Episode")
    plt.ylabel("Reward")
    plt.grid(True)
    plt.savefig(os.path.join(OUTPUT_DIR, "reward_curve.png"))
    print("Saved: Outputs/reward_curve.png")

# Try throughput plot
thr_cols = [c for c in df.columns if "throughput" in c.lower()]
if thr_cols:
    plt.figure()
    for c in thr_cols[:3]:
        plt.plot(df[c], label=c)
    plt.title("Slice Throughput")
    plt.xlabel("Step")
    plt.ylabel("Throughput")
    plt.legend()
    plt.grid(True)
    plt.savefig(os.path.join(OUTPUT_DIR, "throughput.png"))
    print("Saved: Outputs/throughput.png")

# Try latency plot
lat_cols = [c for c in df.columns if "lat" in c.lower()]
if lat_cols:
    plt.figure()
    for c in lat_cols[:3]:
        plt.plot(df[c], label=c)
    plt.title("Slice Latency")
    plt.xlabel("Step")
    plt.ylabel("Latency")
    plt.legend()
    plt.grid(True)
    plt.savefig(os.path.join(OUTPUT_DIR, "latency.png"))
    print("Saved: Outputs/latency.png")

print("Done plotting.")
