"""Chronological splits and window indices for forecasts and evaluation."""

from dataclasses import dataclass


STRIDE = 24
EXPERIMENTS = {
    **{name: ("EPF", "OT", 168, 24) for name in ("NP", "PJM", "BE", "FR", "DE")},
    "ETTh1": ("ETTh", "OT", 96, 96),
    "ETTm1": ("ETTh", "OT", 96, 96),
    "windy_power": ("ETTh", "real_power", 96, 96),
    "sunny_power": ("ETTh", "real_power", 96, 96),
    "mopex": ("ETTh", "daily streamflow discharge", 96, 96),
}


@dataclass(frozen=True)
class ForecastSplit:
    train_end: int
    test_start: int
    row_count: int

    def bounds(self, phase):
        if phase == "validation":
            return self.train_end, self.test_start
        if phase == "test":
            return self.test_start, self.row_count
        raise ValueError(f"Unsupported forecast phase: {phase}")

    def origins(self, phase, horizon):
        start, end = self.bounds(phase)
        return range(start, end - horizon + 1, STRIDE)


def paper_split(row_count, domain, *, tuning=False):
    """Reserve the final fifth; use the appendix's integer boundaries."""
    if domain not in {"EPF", "ETTh"} or row_count <= 0:
        raise ValueError("Dataset length and forecasting domain must be valid")
    test_start = (4 * row_count + 4) // 5
    if tuning:
        train_end = (7 if domain == "EPF" else 6) * row_count // 10
    else:
        train_end = test_start
    return ForecastSplit(train_end, test_start, row_count)
