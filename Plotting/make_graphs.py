import re
import matplotlib.pyplot as plt

def extract_values(filename, pattern):
    values = []
    with open(filename, "r", encoding="utf-8", errors="ignore") as f:
        for line in f:
            m = re.search(pattern, line)
            if m:
                values.append(float(m.group(1)))
    return values

# Extract training FedAvg rewards
train_rewards = extract_values(
    "train_output.txt",
    r"\[FedAvg @ step \d+\] avg_reward=([-\d\.]+)"
)

# Extract test rewards
test_rewards = extract_values(
    "test_output.txt",
    r"\[TEST @ step \d+\] avg_reward=([-\d\.]+)"
)

# Plot Training reward curve
if train_rewards:
    plt.figure()
    plt.plot(train_rewards)
    plt.xlabel("FedAvg Round")
    plt.ylabel("Average Reward")
    plt.title("Training Reward Curve (Federated RL)")
    plt.grid(True)
    plt.savefig("Outputs/training_reward_curve.png")
    print("Saved Outputs/training_reward_curve.png")

# Plot Testing reward curve
if test_rewards:
    plt.figure()
    plt.plot(test_rewards)
    plt.xlabel("Test Interval")
    plt.ylabel("Average Reward")
    plt.title("Testing Reward Curve")
    plt.grid(True)
    plt.savefig("Outputs/testing_reward_curve.png")
    print("Saved Outputs/testing_reward_curve.png")

print("Done.")
