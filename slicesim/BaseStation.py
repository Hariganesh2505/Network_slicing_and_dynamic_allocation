# slicesim/BaseStation.py

from __future__ import annotations
from dataclasses import dataclass
from typing import Dict
import random


# ----------------------------------------------------------------------
# Minimal Slice type used by this BaseStation.
# If your repo already has Slice.py, you can remove this Slice class
# and import from your slicesim.Slice module.
# ----------------------------------------------------------------------
@dataclass
class Slice:
    name: str
    sla_latency_ms: float
    allocated_rb: int = 1

    # Runtime metrics (these are updated every tick)
    active_users: int = 0
    queue_len: float = 0.0
    avg_latency: float = 0.0
    throughput: float = 0.0

    # Optional throughput scale
    max_throughput: float = 100.0

    def step(self):
        """
        Simulate 1 tick of slice behavior.
        Very simplified placeholder logic.
        Replace this with your actual simulation if Slice exists in repo.
        """
        # arrivals
        arrivals = random.randint(0, max(1, self.active_users))
        self.queue_len += arrivals

        # serve according to allocated RB
        served = min(self.queue_len, self.allocated_rb * random.uniform(0.5, 1.5))
        self.queue_len -= served

        # throughput depends on served
        self.throughput = served * random.uniform(0.8, 1.2)

        # latency rises with queue
        base = 5.0 if self.name == "URLLC" else 20.0
        self.avg_latency = base + self.queue_len * random.uniform(0.2, 0.6)

        self.queue_len = min(self.queue_len, 1000)

    def sla_violation(self) -> bool:
        return self.avg_latency > self.sla_latency_ms


# ----------------------------------------------------------------------
# BaseStation
# ----------------------------------------------------------------------
class BaseStation:
    """
    BaseStation = FL Client node (gNB).
    Provides:
      ✅ self.bs_id
      ✅ self.slices (dict)
      ✅ run_one_tick() method
      ✅ get_state_vector()
      ✅ compute_reward()
    """

    def __init__(self, bs_id: int, distributor, init_users=(30, 60, 100)):
        # ✅ required for RL
        self.bs_id = int(bs_id)

        # keep distributor reference
        self.distributor = distributor

        # ----------------------------
        # ✅ slices dict
        # ----------------------------
        urllc_users, embb_users, mmtc_users = init_users

        self.slices: Dict[str, Slice] = {
            "URLLC": Slice(name="URLLC", sla_latency_ms=20.0, active_users=urllc_users, max_throughput=60.0),
            "eMBB":  Slice(name="eMBB",  sla_latency_ms=80.0, active_users=embb_users,  max_throughput=180.0),
            "mMTC":  Slice(name="mMTC",  sla_latency_ms=150.0, active_users=mmtc_users, max_throughput=40.0),
        }

        # Utilization 0..1 (computed each tick)
        self.utilization: float = 0.0

        # attached federated client (set in training script)
        self.fl_client = None

        # internal tick counter
        self._t = 0

    # ------------------------------------------------------------------
    # ✅ required by FL RL integration
    # ------------------------------------------------------------------
    def run_one_tick(self):
        """
        Run exactly ONE simulation step (tick).
        RL loop calls this.
        """
        self._t += 1

        # update slice behavior
        for slc in self.slices.values():
            slc.step()

        # compute utilization proxy
        total_alloc = sum(slc.allocated_rb for slc in self.slices.values()) + 1e-9
        demand = sum(slc.queue_len for slc in self.slices.values())

        # utilization increases when queues increase
        self.utilization = float(min(1.0, demand / (total_alloc * 10.0)))

    # ------------------------------------------------------------------
    # ✅ RL state vector (13 dimensions)
    # ------------------------------------------------------------------
    def get_state_vector(self):
        urllc = self.slices["URLLC"]
        embb = self.slices["eMBB"]
        mmtc = self.slices["mMTC"]

        state = [
            urllc.active_users,
            embb.active_users,
            mmtc.active_users,

            urllc.queue_len,
            embb.queue_len,
            mmtc.queue_len,

            urllc.avg_latency,
            embb.avg_latency,
            mmtc.avg_latency,

            urllc.throughput,
            embb.throughput,
            mmtc.throughput,

            self.utilization
        ]
        return state

    # ------------------------------------------------------------------
    # ✅ RL reward function
    # ------------------------------------------------------------------
    def compute_reward(self):
        urllc = self.slices["URLLC"]
        embb = self.slices["eMBB"]
        mmtc = self.slices["mMTC"]

        # normalize throughput
        thr_embb = embb.throughput / (embb.max_throughput + 1e-9)
        thr_mmtc = mmtc.throughput / (mmtc.max_throughput + 1e-9)

        # SLA violations
        urllc_violation = 1.0 if urllc.avg_latency > urllc.sla_latency_ms else 0.0
        embb_violation  = 1.0 if embb.avg_latency > embb.sla_latency_ms else 0.0
        mmtc_violation  = 1.0 if mmtc.avg_latency > mmtc.sla_latency_ms else 0.0

        # latency penalties (clip small)
        urllc_lat = min(2.0, urllc.avg_latency / (urllc.sla_latency_ms + 1e-9))
        embb_lat  = min(2.0, embb.avg_latency  / (embb.sla_latency_ms  + 1e-9))
        mmtc_lat  = min(2.0, mmtc.avg_latency  / (mmtc.sla_latency_ms  + 1e-9))

        # starvation penalty
        starvation = max(0.0, 0.15 - thr_mmtc)

        # ✅ queue penalty FIX: scale + clip
        queue_penalty = min(2.0, mmtc.queue_len / 500.0)

        unused = max(0.0, 1.0 - self.utilization)

        reward = (
            + 1.0 * float(thr_embb)
            + 0.6 * float(thr_mmtc)

            - 3.0 * float(urllc_violation)
            - 0.8 * float(urllc_lat)

            - 1.0 * float(embb_violation)
            - 0.2 * float(embb_lat)

            - 1.0 * float(mmtc_violation)
            - 0.2 * float(mmtc_lat)

            - 1.0 * float(starvation)
            - 0.4 * float(queue_penalty)

            - 0.2 * float(unused)
        )

        # ✅ final reward clip (VERY IMPORTANT for PPO stability)
        reward = max(-10.0, min(10.0, reward))

        return float(reward)
