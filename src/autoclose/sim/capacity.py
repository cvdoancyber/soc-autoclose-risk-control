"""Analyst workload accounting."""

from __future__ import annotations

from dataclasses import dataclass


@dataclass
class CapacityTracker:
    """Backlog of analyst work when capacity is limited.

    ``capacity_rate`` is the share of the window's incident volume that analysts
    can handle (escalations plus audits). ``None`` means unlimited capacity;
    the load is then only recorded. Capacity does not change labels or delays
    in this version of the simulator.
    """

    capacity_rate: float | None = None
    backlog: float = 0.0

    def update(self, n_incidents: int, n_work: int) -> float:
        if self.capacity_rate is None:
            return 0.0
        self.backlog = max(0.0, self.backlog + n_work - self.capacity_rate * n_incidents)
        return self.backlog
