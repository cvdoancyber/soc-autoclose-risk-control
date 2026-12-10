"""Ghi nhận khối lượng công việc của analyst."""

from __future__ import annotations

from dataclasses import dataclass


@dataclass
class CapacityTracker:
    """Backlog công việc của analyst khi năng lực có hạn.

    ``capacity_rate`` là tỷ lệ khối lượng incident của window mà analyst xử lý
    được (escalate cộng audit). ``None`` nghĩa là năng lực không giới hạn; khi đó
    tải chỉ được ghi lại. Trong phiên bản này của bộ mô phỏng, capacity không làm
    thay đổi label hay delay.
    """

    capacity_rate: float | None = None
    backlog: float = 0.0

    def update(self, n_incidents: int, n_work: int) -> float:
        if self.capacity_rate is None:
            return 0.0
        self.backlog = max(0.0, self.backlog + n_work - self.capacity_rate * n_incidents)
        return self.backlog
