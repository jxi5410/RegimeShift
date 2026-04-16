"""Reward calculator: Brier-score-based dense + terminal rewards."""
from __future__ import annotations

import math
from typing import List, Optional

from .world_state import WorldState, MarketBet


def brier_score(predicted: float, actual: float) -> float:
    """Proper Brier score for a binary market. Lower = better."""
    return (predicted - actual) ** 2


def brier_to_reward(score: float) -> float:
    """Convert Brier score [0,1] to reward in [-1, 1]. Lower Brier = higher reward."""
    # Perfect: score=0 → reward=+1; Random: score=0.25 → reward=0; Worst: score=1 → reward=-1
    return 1.0 - 2.0 * score


class RewardCalculator:
    """Computes step rewards and final episode reward."""

    COLLAPSE_PENALTY = -0.50
    REVISION_PENALTY = 0.05

    def __init__(self):
        self._revision_count = 0

    def resolve_bets(self, state: WorldState) -> float:
        """Resolve any bets that have reached their resolve_week. Return step reward."""
        step_reward = 0.0
        still_pending = []
        for bet in state.pending_bets:
            if bet.resolve_week <= state.week:
                # Determine actual outcome from KPI history
                actual = self._derive_actual(bet, state)
                bet.actual_value = actual
                bet.resolved = True
                bet.brier_score = brier_score(bet.predicted_value, actual)
                # Apply revision penalty
                bet.brier_score = min(1.0, bet.brier_score + self._revision_count * self.REVISION_PENALTY)
                self._revision_count = 0
                step_reward += brier_to_reward(bet.brier_score)
                state.resolved_markets.append(bet)
            else:
                still_pending.append(bet)
        state.pending_bets = still_pending
        return step_reward

    def _derive_actual(self, bet: MarketBet, state: WorldState) -> float:
        """Map a market description to an actual binary outcome from state."""
        # Search history for the resolution week's KPI snapshot
        target_snap = next(
            (s for s in state.history if s.week >= bet.resolve_week),
            state.history[-1] if state.history else None,
        )
        if target_snap is None:
            return 0.5  # no information — penalise neither side

        kpis = target_snap.values
        desc = bet.description.lower()

        # Heuristic resolution rules
        if "inflation" in desc and "above" in desc:
            return 1.0 if kpis.get("inflation", 0) > 0.04 else 0.0
        if "recession" in desc:
            return 1.0 if kpis.get("gdp_growth", 0) < 0.0 else 0.0
        if "unemployment" in desc and "rise" in desc:
            baseline = state.history[0].values.get("unemployment", 0.05) if state.history else 0.05
            return 1.0 if kpis.get("unemployment", 0) > baseline * 1.10 else 0.0
        if "credit" in desc and "widen" in desc:
            return 1.0 if kpis.get("credit_spread", 0) > 0.025 else 0.0
        if "rate" in desc and "hike" in desc:
            return 1.0 if kpis.get("policy_rate", 0) > 0.03 else 0.0
        if "volatility" in desc and "spike" in desc:
            return 1.0 if kpis.get("equity_vol", 0) > 0.30 else 0.0
        if "regime" in desc:
            regime_in_desc = next(
                (r for r in ["expansion", "overheating", "contraction", "stagflation", "recovery"]
                 if r in desc), None
            )
            return 1.0 if regime_in_desc and target_snap.regime == regime_in_desc else 0.0

        # Fallback: random with slight signal
        import random
        rng = random.Random(hash(bet.market_id + str(bet.resolve_week)))
        return round(rng.random())

    def terminal_reward(self, state: WorldState, mission_success: bool) -> float:
        """Compute terminal reward at episode end."""
        base = state.cumulative_brier()
        # base is 0–1 Brier (lower better); convert to reward
        reward = brier_to_reward(base) if state.resolved_markets else 0.0
        if state.collapse_triggered:
            reward += self.COLLAPSE_PENALTY
        if mission_success:
            reward += 0.20
        return max(-1.0, min(1.0, reward))
