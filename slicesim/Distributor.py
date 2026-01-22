# slicesim/Distributor.py

import numpy as np

class Distributor:
    def __init__(self, total_rb=100, min_rb_each=1):
        self.total_rb = int(total_rb)
        self.min_rb_each = int(min_rb_each)

    def apply_allocation(self, slices: dict, allocation):
        """
        allocation = weights for [URLLC, eMBB, mMTC]
        Convert weights → RB allocations
        """

        allocation = np.array(allocation, dtype=np.float32)

        # safety: fix NaN/Inf
        allocation = np.nan_to_num(allocation, nan=0.0, posinf=0.0, neginf=0.0)

        # safety: ensure non-negative
        allocation = np.maximum(allocation, 0.0)

        # if all zeros, fallback uniform
        if allocation.sum() <= 1e-9:
            allocation = np.ones_like(allocation) / len(allocation)
        else:
            allocation = allocation / allocation.sum()

        names = ["URLLC", "eMBB", "mMTC"]

        # give each slice min RB
        base = self.min_rb_each * len(names)
        remain = max(0, self.total_rb - base)

        # distribute remaining RB
        rb_alloc = (allocation * remain).astype(int)

        # fix rounding issue
        diff = remain - rb_alloc.sum()
        for i in range(diff):
            rb_alloc[i % len(rb_alloc)] += 1

        # apply
        for i, name in enumerate(names):
            slices[name].allocated_rb = int(rb_alloc[i] + self.min_rb_each)
