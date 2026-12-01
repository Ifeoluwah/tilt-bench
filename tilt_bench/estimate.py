"""GPU time and cost estimates printed by every Modal entrypoint before GPU work (standard library only)."""

from __future__ import annotations

from dataclasses import dataclass

from tilt_bench import config


@dataclass(frozen=True)
class Estimate:
    label: str
    episodes: int
    containers: int
    gpu: str
    price_per_hour: float | None
    gpu_hours: tuple[float, float]

    @property
    def cost(self) -> tuple[float, float] | None:
        if self.price_per_hour is None:
            return None
        rate = self.price_per_hour * (1 + config.COST_OVERHEAD)
        return self.gpu_hours[0] * rate, self.gpu_hours[1] * rate

    @property
    def wall_hours(self) -> tuple[float, float]:
        n = max(self.containers, 1)
        return self.gpu_hours[0] / n, self.gpu_hours[1] / n

    def text(self) -> str:
        lo, hi = self.gpu_hours
        lines = [
            f"{self.label}: {self.episodes} episodes on {self.containers} x {self.gpu}",
            f"  GPU time  {lo:.2f}-{hi:.2f} h (at {config.EST_SECONDS_PER_EPISODE[0]:g}-"
            f"{config.EST_SECONDS_PER_EPISODE[1]:g} s per episode + {config.EST_STARTUP_MINUTES:g} min start-up per "
            f"container); wall clock ~{self.wall_hours[0]:.2f}-{self.wall_hours[1]:.2f} h",
        ]
        cost = self.cost
        if cost is None:
            lines.append(f"  cost      unknown: no price for {self.gpu}; set TILT_BENCH_GPU_PRICE (USD per hour)")
        else:
            lines.append(
                f"  cost      ${cost[0]:,.2f}-${cost[1]:,.2f} (${self.price_per_hour:.2f}/h + "
                f"{config.COST_OVERHEAD:.0%})"
            )
        return "\n".join(lines)


def gpu_price(gpu: str, override: str | None = None) -> float | None:
    """USD per GPU-hour: the override (TILT_BENCH_GPU_PRICE) if given, else config's table, else None."""
    if override:
        return float(override)
    return config.GPU_PRICE_PER_HOUR.get(gpu)


def estimate(label: str, episodes: int, containers: int, *, gpu: str, price_per_hour: float | None) -> Estimate:
    """GPU hours for `episodes` spread over `containers` (each one also pays the start-up)."""
    containers = max(0, min(containers, episodes)) if episodes else (1 if containers else 0)
    startup = containers * config.EST_STARTUP_MINUTES / 60
    lo, hi = (episodes * s / 3600 + startup for s in config.EST_SECONDS_PER_EPISODE)
    return Estimate(label, episodes, containers, gpu, price_per_hour, (lo, hi))
