"""KPI simulator: regime-switching macro dynamics with noise injection."""
from __future__ import annotations

import random
from typing import Dict, Tuple

from .world_state import REGIMES, TRANSITION_MATRIX, KPISnapshot


def _sample_regime_kpis(regime: str, rng: random.Random) -> Dict[str, float]:
    """Sample KPI values from the given regime's ranges."""
    bounds = REGIMES[regime]
    return {kpi: rng.uniform(lo, hi) for kpi, (lo, hi) in bounds.items()}


def _add_noise(values: Dict[str, float], noise_scale: float, rng: random.Random) -> Dict[str, float]:
    """Add multiplicative + additive noise to simulate measurement error."""
    noisy = {}
    for k, v in values.items():
        mult = 1.0 + rng.gauss(0, noise_scale)
        additive = rng.gauss(0, abs(v) * noise_scale * 0.5)
        noisy[k] = max(-1.0, min(2.0, v * mult + additive))
    return noisy


def _transition_regime(current: str, rng: random.Random) -> str:
    """Sample next regime from transition matrix."""
    probs = TRANSITION_MATRIX[current]
    choices = list(probs.keys())
    weights = list(probs.values())
    return rng.choices(choices, weights=weights, k=1)[0]


def _smooth_towards(current: Dict[str, float], target: Dict[str, float], alpha: float) -> Dict[str, float]:
    """Exponential smoothing from current towards target KPIs (alpha = blend speed)."""
    return {k: current[k] * (1 - alpha) + target[k] * alpha for k in current}


class KPISimulator:
    """Drives macro KPI evolution across an episode."""

    def __init__(self, seed: int, noise_scale: float = 0.08):
        self.rng = random.Random(seed)
        self.noise_scale = noise_scale
        self._current_kpis: Dict[str, float] = {}
        self._regime_streak: int = 0

    def initialise(self, regime: str) -> KPISnapshot:
        self._current_kpis = _sample_regime_kpis(regime, self.rng)
        noisy = _add_noise(self._current_kpis, self.noise_scale, self.rng)
        self._regime_streak = 1
        return KPISnapshot(week=0, regime=regime, values=dict(self._current_kpis), noisy_signal=noisy)

    def step(
        self,
        week: int,
        current_regime: str,
        policy_effect: Dict[str, float],
        forced_regime: str | None = None,
    ) -> Tuple[str, KPISnapshot]:
        """Advance one week. Returns (new_regime, snapshot)."""
        # Regime transition
        if forced_regime is not None:
            next_regime = forced_regime
        elif self._regime_streak >= 3:
            next_regime = _transition_regime(current_regime, self.rng)
        else:
            # Hysteresis: regimes tend to persist in early streaks
            next_regime = current_regime if self.rng.random() < 0.85 else _transition_regime(current_regime, self.rng)

        if next_regime == current_regime:
            self._regime_streak += 1
        else:
            self._regime_streak = 1

        # Sample target KPIs for next regime
        target = _sample_regime_kpis(next_regime, self.rng)

        # Smooth (regimes don't flip instantly)
        alpha = 0.30 if next_regime != current_regime else 0.15
        self._current_kpis = _smooth_towards(self._current_kpis, target, alpha)

        # Apply policy lever effects
        for kpi, delta in policy_effect.items():
            if kpi in self._current_kpis:
                self._current_kpis[kpi] = max(-1.0, min(2.0, self._current_kpis[kpi] + delta))

        noisy = _add_noise(self._current_kpis, self.noise_scale, self.rng)
        snap = KPISnapshot(week=week, regime=next_regime, values=dict(self._current_kpis), noisy_signal=noisy)
        return next_regime, snap
