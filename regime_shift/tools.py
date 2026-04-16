"""Tool registry: all agent-callable investigative and intervention tools."""
from __future__ import annotations

import random
from typing import Any, Dict, List, Optional

from .world_state import WorldState


class ToolResult:
    def __init__(self, tool_name: str, success: bool, data: Any, cost: int = 1):
        self.tool_name = tool_name
        self.success = success
        self.data = data
        self.cost = cost  # tool call budget consumed

    def to_dict(self) -> Dict:
        return {"tool": self.tool_name, "success": self.success, "data": self.data}


class ToolRegistry:
    """Registers and dispatches all tools available to the agent."""

    def __init__(self, state: WorldState, rng: random.Random):
        self.state = state
        self.rng = rng
        self._registry: Dict[str, callable] = {}
        self._register_all()

    def _register_all(self):
        self._registry = {
            # Investigation tools
            "query_kpi_history":     self._query_kpi_history,
            "query_regime_analogue": self._query_regime_analogue,
            "inspect_market":        self._inspect_market,
            "scan_news":             self._scan_news,
            "cross_reference":       self._cross_reference,
            "estimate_causal_path":  self._estimate_causal_path,
            # Prediction tools
            "place_bet":             self._place_bet,
            "revise_bet":            self._revise_bet,
            # Policy tools
            "adjust_policy_lever":   self._adjust_policy_lever,
            "request_policy_report": self._request_policy_report,
            # Meta tools
            "advance_time":          self._advance_time,
            "end_episode":           self._end_episode,
        }

    @property
    def available_tools(self) -> List[str]:
        return list(self._registry.keys())

    def call(self, tool_name: str, **kwargs) -> ToolResult:
        if tool_name not in self._registry:
            return ToolResult(tool_name, False, f"Unknown tool: {tool_name}")
        self.state.tool_call_count += 1
        return self._registry[tool_name](**kwargs)

    # ------------------------------------------------------------------
    # Investigation tools
    # ------------------------------------------------------------------

    def _query_kpi_history(self, kpi: str, lookback_weeks: int = 4) -> ToolResult:
        """Return historical KPI values (noisy signal) for the last N weeks."""
        history = self.state.history[-lookback_weeks:]
        data = [
            {"week": snap.week, kpi: snap.noisy_signal.get(kpi, None)}
            for snap in history
            if kpi in snap.noisy_signal
        ]
        return ToolResult("query_kpi_history", True, data)

    def _query_regime_analogue(self, regime: str) -> ToolResult:
        """Return a synthetic historical analogue for the requested regime."""
        analogues = {
            "expansion":   "2003–2007 Global Expansion: sustained GDP growth ~3.5%, inflation ~2%, low volatility.",
            "overheating": "2021 Post-COVID Surge: inflation spiked to 7–9%, labour markets tightened sharply.",
            "contraction": "2008–2009 GFC: credit spreads blew out >500bps, unemployment reached 10%.",
            "stagflation": "1973–1975 Oil Shock: inflation >10%, unemployment >8%, GDP negative.",
            "recovery":    "2010–2012 Post-GFC Recovery: gradual improvement, elevated unemployment, QE in effect.",
        }
        if regime not in analogues:
            return ToolResult("query_regime_analogue", False, f"No analogue for regime: {regime}")
        # Add noise: 20% chance of partial/misleading analogue
        if self.rng.random() < 0.20:
            return ToolResult("query_regime_analogue", True,
                              analogues[regime] + " [NOTE: partial data — some periods redacted]")
        return ToolResult("query_regime_analogue", True, analogues[regime])

    def _inspect_market(self, market_id: str) -> ToolResult:
        """Return detailed information about an open prediction market."""
        market = next((m for m in self.state.open_markets if m["id"] == market_id), None)
        if not market:
            return ToolResult("inspect_market", False, f"Market {market_id} not found or already resolved.")
        # Enrich with synthetic order book noise
        enriched = dict(market)
        crowd_forecast = market.get("baseline_probability", 0.5) + self.rng.gauss(0, 0.08)
        enriched["crowd_forecast"] = round(max(0.01, min(0.99, crowd_forecast)), 3)
        enriched["volume"] = int(self.rng.uniform(50, 2000))
        return ToolResult("inspect_market", True, enriched)

    def _scan_news(self, keywords: Optional[List[str]] = None) -> ToolResult:
        """Return recent news items, optionally filtered by keyword."""
        feed = self.state.news_feed[-10:]
        if keywords:
            feed = [n for n in feed if any(kw.lower() in n.lower() for kw in keywords)]
        return ToolResult("scan_news", True, feed or ["No matching news items found."])

    def _cross_reference(self, kpi_a: str, kpi_b: str) -> ToolResult:
        """Return synthetic correlation estimate between two KPIs in recent history."""
        from .world_state import KPI_NAMES
        if kpi_a not in KPI_NAMES or kpi_b not in KPI_NAMES:
            return ToolResult("cross_reference", False, "One or both KPI names unrecognised.")
        # Synthetic: return noisy correlation
        base_corr = {
            frozenset({"inflation", "policy_rate"}): 0.72,
            frozenset({"unemployment", "gdp_growth"}): -0.65,
            frozenset({"equity_vol", "credit_spread"}): 0.80,
            frozenset({"consumer_confidence", "gdp_growth"}): 0.60,
        }.get(frozenset({kpi_a, kpi_b}), self.rng.uniform(-0.3, 0.3))
        noisy_corr = round(max(-1.0, min(1.0, base_corr + self.rng.gauss(0, 0.10))), 3)
        return ToolResult("cross_reference", True, {
            "kpi_a": kpi_a, "kpi_b": kpi_b,
            "estimated_correlation": noisy_corr,
            "sample_weeks": len(self.state.history),
        })

    def _estimate_causal_path(self, cause: str, effect: str) -> ToolResult:
        """Return a synthetic causal pathway analysis (noisy)."""
        plausible_paths = [
            f"{cause} → expectations channel → {effect}",
            f"{cause} → credit channel → investment → {effect}",
            f"{cause} → labour market friction → {effect}",
            f"{cause} → exchange rate → imports → {effect}",
        ]
        # With 25% chance, return a confounded/misleading path
        if self.rng.random() < 0.25:
            return ToolResult("estimate_causal_path", True, {
                "path": self.rng.choice(plausible_paths),
                "confidence": round(self.rng.uniform(0.2, 0.5), 2),
                "warning": "Possible confounding detected. Treat with caution.",
            })
        return ToolResult("estimate_causal_path", True, {
            "path": self.rng.choice(plausible_paths),
            "confidence": round(self.rng.uniform(0.5, 0.85), 2),
        })

    # ------------------------------------------------------------------
    # Prediction tools
    # ------------------------------------------------------------------

    def _place_bet(
        self,
        market_id: str,
        predicted_probability: float,
        resolve_in_weeks: Optional[int] = None,
    ) -> ToolResult:
        """Place a prediction on a market."""
        market = next((m for m in self.state.open_markets if m["id"] == market_id), None)
        if not market:
            return ToolResult("place_bet", False, f"Market {market_id} not found.")
        if any(b.market_id == market_id and not b.resolved for b in self.state.pending_bets):
            return ToolResult("place_bet", False, f"Market {market_id} already has a live position. Use revise_bet instead.")
        expected_horizon = int(market.get("resolve_in_weeks", 4))
        if resolve_in_weeks is not None and resolve_in_weeks != expected_horizon:
            return ToolResult(
                "place_bet",
                False,
                f"Market {market_id} resolves in {expected_horizon} weeks; custom resolve windows are not allowed.",
            )
        from .world_state import MarketBet
        latest = self.state.latest_kpis()
        baseline_values = dict(latest.values) if latest is not None else {}
        bet = MarketBet(
            market_id=market_id,
            description=market["description"],
            placed_week=self.state.week,
            resolve_week=min(self.state.horizon, self.state.week + expected_horizon),
            predicted_value=max(0.0, min(1.0, predicted_probability)),
            market_context={
                **market,
                "baseline_week": self.state.week,
                "baseline_regime": self.state.current_regime,
                "baseline_values": baseline_values,
            },
        )
        self.state.pending_bets.append(bet)
        return ToolResult("place_bet", True, {"placed": market_id, "resolve_week": bet.resolve_week})

    def _revise_bet(self, market_id: str, new_probability: float) -> ToolResult:
        """Revise an existing pending bet (penalty applied to score)."""
        bet = next((b for b in self.state.pending_bets if b.market_id == market_id), None)
        if not bet:
            return ToolResult("revise_bet", False, f"No pending bet on {market_id}.")
        old = bet.predicted_value
        bet.predicted_value = max(0.0, min(1.0, new_probability))
        bet.revision_count += 1
        return ToolResult("revise_bet", True, {
            "market_id": market_id,
            "old_probability": old,
            "new_probability": bet.predicted_value,
            "revision_penalty": 0.05,
            "revision_count": bet.revision_count,
        })

    # ------------------------------------------------------------------
    # Policy tools
    # ------------------------------------------------------------------

    def _adjust_policy_lever(self, lever: str, delta: float) -> ToolResult:
        """Adjust a macro policy lever (e.g. policy_rate +0.0025)."""
        allowed = {"policy_rate", "fiscal_stimulus", "trade_tariff"}
        bounds = {
            "policy_rate": (0.0, 0.12),
            "fiscal_stimulus": (-0.03, 0.06),
            "trade_tariff": (0.0, 0.25),
        }
        if lever not in allowed:
            return ToolResult("adjust_policy_lever", False, f"Lever '{lever}' not adjustable.")
        if abs(delta) > 0.02:
            return ToolResult("adjust_policy_lever", False, "Max single adjustment is ±0.02.")
        new_value = self.state.policy_levers.get(lever, 0.0) + delta
        lower, upper = bounds[lever]
        if not lower <= new_value <= upper:
            return ToolResult(
                "adjust_policy_lever",
                False,
                f"{lever} must remain between {lower:.3f} and {upper:.3f}.",
            )
        self.state.policy_levers[lever] = new_value
        self.state.event_log.append({
            "type": "policy_adjustment",
            "week": self.state.week,
            "lever": lever,
            "delta": delta,
            "new_value": round(new_value, 4),
        })
        return ToolResult("adjust_policy_lever", True, {
            "lever": lever, "delta": delta,
            "new_value": round(self.state.policy_levers[lever], 4),
        })

    def _request_policy_report(self) -> ToolResult:
        """Request a synthetic policy effectiveness report."""
        levers = self.state.policy_levers
        effects = []
        if levers.get("policy_rate", 0) > 0.01:
            effects.append("Rate hike expected to dampen inflation within 6–12 months.")
        if levers.get("fiscal_stimulus", 0) > 0.005:
            effects.append("Fiscal stimulus may support short-term GDP but risk inflationary pressure.")
        if levers.get("trade_tariff", 0) > 0.01:
            effects.append("Tariff increase likely to widen trade balance deficit and raise import costs.")
        if not effects:
            effects.append("No significant policy interventions detected. Status quo maintained.")
        return ToolResult("request_policy_report", True, effects)

    # ------------------------------------------------------------------
    # Meta tools
    # ------------------------------------------------------------------

    def _advance_time(self, weeks: int = 1) -> ToolResult:
        """Advance simulation by N weeks (triggers KPI step, market resolution)."""
        if weeks < 1 or weeks > 4:
            return ToolResult("advance_time", False, "weeks must be between 1 and 4.")
        return ToolResult("advance_time", True, {"advancing_weeks": weeks}, cost=weeks)

    def _end_episode(self, reason: str = "voluntary") -> ToolResult:
        """Terminate the episode early."""
        self.state.episode_done = True
        return ToolResult("end_episode", True, {"reason": reason, "week": self.state.week})
