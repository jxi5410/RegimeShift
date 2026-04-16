"""World state representation for RegimeShift environment."""
from __future__ import annotations

import random
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional


# ---------------------------------------------------------------------------
# KPI names
# ---------------------------------------------------------------------------
KPI_NAMES = [
    "inflation",
    "unemployment",
    "gdp_growth",
    "credit_spread",
    "equity_vol",
    "policy_rate",
    "trade_balance",
    "consumer_confidence",
]

# ---------------------------------------------------------------------------
# Regime definitions
# ---------------------------------------------------------------------------
REGIMES = {
    "expansion": {
        "gdp_growth": (0.02, 0.05),
        "inflation": (0.01, 0.03),
        "unemployment": (0.03, 0.05),
        "credit_spread": (0.005, 0.015),
        "equity_vol": (0.10, 0.18),
        "policy_rate": (0.01, 0.03),
        "trade_balance": (-0.02, 0.02),
        "consumer_confidence": (0.55, 0.80),
    },
    "overheating": {
        "gdp_growth": (0.03, 0.06),
        "inflation": (0.04, 0.09),
        "unemployment": (0.02, 0.04),
        "credit_spread": (0.008, 0.020),
        "equity_vol": (0.15, 0.25),
        "policy_rate": (0.03, 0.07),
        "trade_balance": (-0.04, 0.01),
        "consumer_confidence": (0.50, 0.75),
    },
    "contraction": {
        "gdp_growth": (-0.03, 0.01),
        "inflation": (0.00, 0.03),
        "unemployment": (0.06, 0.12),
        "credit_spread": (0.020, 0.060),
        "equity_vol": (0.20, 0.45),
        "policy_rate": (0.00, 0.03),
        "trade_balance": (-0.01, 0.03),
        "consumer_confidence": (0.25, 0.50),
    },
    "stagflation": {
        "gdp_growth": (-0.02, 0.01),
        "inflation": (0.05, 0.12),
        "unemployment": (0.07, 0.13),
        "credit_spread": (0.025, 0.070),
        "equity_vol": (0.25, 0.50),
        "policy_rate": (0.04, 0.10),
        "trade_balance": (-0.05, -0.01),
        "consumer_confidence": (0.20, 0.45),
    },
    "recovery": {
        "gdp_growth": (0.01, 0.04),
        "inflation": (0.01, 0.04),
        "unemployment": (0.05, 0.09),
        "credit_spread": (0.012, 0.030),
        "equity_vol": (0.14, 0.28),
        "policy_rate": (0.00, 0.02),
        "trade_balance": (-0.02, 0.02),
        "consumer_confidence": (0.40, 0.65),
    },
}

# Regime transition probability matrix (row = current, col = next)
TRANSITION_MATRIX: Dict[str, Dict[str, float]] = {
    "expansion":   {"expansion": 0.70, "overheating": 0.15, "contraction": 0.05, "stagflation": 0.02, "recovery": 0.08},
    "overheating": {"expansion": 0.10, "overheating": 0.55, "contraction": 0.10, "stagflation": 0.20, "recovery": 0.05},
    "contraction": {"expansion": 0.05, "overheating": 0.02, "contraction": 0.60, "stagflation": 0.08, "recovery": 0.25},
    "stagflation": {"expansion": 0.05, "overheating": 0.08, "contraction": 0.20, "stagflation": 0.55, "recovery": 0.12},
    "recovery":    {"expansion": 0.30, "overheating": 0.05, "contraction": 0.10, "stagflation": 0.05, "recovery": 0.50},
}

# Catastrophic threshold definitions
CATASTROPHE_THRESHOLDS = {
    "inflation":      lambda v: v > 0.15,   # hyperinflation
    "unemployment":   lambda v: v > 0.20,   # depression-level unemployment
    "credit_spread":  lambda v: v > 0.10,   # financial crisis
    "equity_vol":     lambda v: v > 0.70,   # market dislocation
}


@dataclass
class KPISnapshot:
    """Point-in-time KPI values."""
    week: int
    regime: str
    values: Dict[str, float]
    noisy_signal: Dict[str, float] = field(default_factory=dict)  # what agent sees

    def is_catastrophic(self) -> bool:
        for kpi, check in CATASTROPHE_THRESHOLDS.items():
            if check(self.values.get(kpi, 0.0)):
                return True
        return False


@dataclass
class MarketBet:
    """A prediction the agent has placed."""
    market_id: str
    description: str
    placed_week: int
    resolve_week: int
    predicted_value: float   # agent's probability / point forecast
    market_context: Dict[str, Any] = field(default_factory=dict)
    actual_value: Optional[float] = None
    resolved: bool = False
    brier_score: Optional[float] = None
    revision_count: int = 0


@dataclass
class WorldState:
    """Full world state passed to the agent at each step."""
    seed: int
    mission_id: str
    week: int
    horizon: int
    current_regime: str
    history: List[KPISnapshot] = field(default_factory=list)
    open_markets: List[Dict] = field(default_factory=list)
    resolved_markets: List[MarketBet] = field(default_factory=list)
    pending_bets: List[MarketBet] = field(default_factory=list)
    policy_levers: Dict[str, float] = field(default_factory=dict)
    news_feed: List[str] = field(default_factory=list)
    event_log: List[Dict[str, Any]] = field(default_factory=list)
    tool_call_count: int = 0
    episode_done: bool = False
    collapse_triggered: bool = False

    # ------------------------------------------------------------------
    # Derived helpers
    # ------------------------------------------------------------------
    def latest_kpis(self) -> Optional[KPISnapshot]:
        return self.history[-1] if self.history else None

    def regime_history(self) -> List[str]:
        return [s.regime for s in self.history]

    def cumulative_brier(self) -> float:
        scores = [b.brier_score for b in self.resolved_markets if b.brier_score is not None]
        return sum(scores) / len(scores) if scores else 0.0

    def to_observation_dict(self, observation_rng: Optional[random.Random] = None) -> Dict:
        """Return a serialisable observation for the agent."""
        latest = self.latest_kpis()
        if observation_rng is None:
            observation_rng = random.Random(f"{self.seed}:{self.week}:{self.tool_call_count}")
        return {
            "week": self.week,
            "horizon": self.horizon,
            "mission_id": self.mission_id,
            "regime_hint": self.current_regime if observation_rng.random() > 0.3 else "unknown",
            "kpis": latest.noisy_signal if latest else {},
            "open_markets": self.open_markets,
            "news_feed": self.news_feed[-5:],
            "policy_levers": self.policy_levers,
            "tool_calls_used": self.tool_call_count,
            "cumulative_brier": self.cumulative_brier(),
        }
