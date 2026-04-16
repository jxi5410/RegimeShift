"""Reward calculator: Brier-score-based dense + terminal rewards."""
from __future__ import annotations

from .world_state import WorldState, MarketBet


def brier_score(predicted: float, actual: float) -> float:
    """Proper Brier score for a binary market. Lower = better."""
    return (predicted - actual) ** 2


def brier_to_reward(score: float) -> float:
    """Convert a Brier score to a reward centred on a random 50/50 forecast."""
    # Perfect: score=0 → reward=+1; Random: score=0.25 → reward=0; worst: score>=0.50 → reward<=-1.
    return max(-1.0, min(1.0, 1.0 - 4.0 * score))


class RewardCalculator:
    """Computes step rewards and final episode reward."""

    COLLAPSE_PENALTY = -0.50
    REVISION_PENALTY = 0.05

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
                bet.brier_score = min(1.0, bet.brier_score + bet.revision_count * self.REVISION_PENALTY)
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
        context = bet.market_context or {}
        kind = context.get("kind")

        if kind == "threshold":
            observed = kpis.get(context.get("kpi", ""), 0.0)
            threshold = context.get("threshold", 0.0)
            operator = context.get("operator", ">")
            if operator == "<":
                return 1.0 if observed < threshold else 0.0
            return 1.0 if observed > threshold else 0.0

        if kind == "delta_threshold":
            kpi_name = context.get("kpi", "")
            baseline = context.get("baseline_values", {}).get(kpi_name, 0.0)
            observed = kpis.get(kpi_name, 0.0)
            delta = observed - baseline
            threshold = context.get("threshold", 0.0)
            operator = context.get("operator", ">")
            if operator == "<":
                return 1.0 if delta < threshold else 0.0
            return 1.0 if delta > threshold else 0.0

        if kind == "policy_change":
            kpi_name = context.get("kpi", "policy_rate")
            baseline = context.get("baseline_values", {}).get(kpi_name, 0.0)
            observed = kpis.get(kpi_name, 0.0)
            threshold = context.get("threshold", 0.0025)
            return 1.0 if observed - baseline >= threshold else 0.0

        if kind == "regime":
            target_regime = context.get("target_regime")
            baseline_regime = context.get("baseline_regime")
            return 1.0 if target_regime and target_snap.regime == target_regime and target_regime != baseline_regime else 0.0

        return 0.5

    def terminal_reward(self, state: WorldState, mission_success: bool) -> float:
        """Compute terminal reward at episode end."""
        reward = 0.0
        if state.collapse_triggered:
            reward += self.COLLAPSE_PENALTY
        if mission_success:
            reward += 0.20
        return max(-1.0, min(1.0, reward))
