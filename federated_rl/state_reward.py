# federated_rl/state_reward.py
import numpy as np


def safe_norm(x, denom=1.0):
    denom = denom if abs(denom) > 1e-9 else 1.0
    return float(x) / float(denom)


def build_state(sim_stats: dict):
    """
    sim_stats must include keys:
      - active_users: dict slice->int
      - queue_len: dict slice->float/int
      - latency: dict slice->float
      - throughput: dict slice->float
      - utilization: float 0..1

    slice names required: "URLLC", "eMBB", "mMTC"
    """
    au = sim_stats["active_users"]
    q = sim_stats["queue_len"]
    lat = sim_stats["latency"]
    thr = sim_stats["throughput"]

    state = [
        au["URLLC"], au["eMBB"], au["mMTC"],
        q["URLLC"],  q["eMBB"],  q["mMTC"],
        lat["URLLC"], lat["eMBB"], lat["mMTC"],
        thr["URLLC"], thr["eMBB"], thr["mMTC"],
        sim_stats["utilization"],
    ]
    return np.array(state, dtype=np.float32)


def compute_reward(sim_stats: dict, sla_latency_urllc=20.0):
    """
    Reward:
      + eMBB throughput
      + mMTC throughput (lower weight)
      - URLLC SLA violations
      - URLLC latency norm
      - unused capacity

    sla_latency_urllc in ms (adjust based on your sim)
    """
    thr = sim_stats["throughput"]
    lat = sim_stats["latency"]
    util = sim_stats["utilization"]

    # normalize using simple denom
    thr_embb = safe_norm(thr["eMBB"], denom=max(1.0, thr["eMBB"] + 1.0))
    thr_mmtc = safe_norm(thr["mMTC"], denom=max(1.0, thr["mMTC"] + 1.0))

    urllc_violation = 1.0 if lat["URLLC"] > sla_latency_urllc else 0.0
    urllc_lat_norm = safe_norm(lat["URLLC"], denom=sla_latency_urllc)

    unused = max(0.0, 1.0 - float(util))

    reward = (
        + 1.0 * thr_embb
        + 0.5 * thr_mmtc
        - 3.0 * urllc_violation
        - 1.0 * urllc_lat_norm
        - 0.2 * unused
    )
    return float(reward)
