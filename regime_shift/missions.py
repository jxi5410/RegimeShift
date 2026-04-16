"""Mission definitions: three distinct long-horizon objectives."""
from __future__ import annotations

import random
from dataclasses import dataclass
from typing import Dict, List, Optional

from .world_state import WorldState


@dataclass
class Mission:
    mission_id: str
    name: str
    description: str
    horizon_weeks: int
    success_criteria: Dict  # evaluated at episode end

    def evaluate(self, state: WorldState) -> bool:
        """Return True if the mission's success criteria are met."""
        raise NotImplementedError


class InflationControlMission(Mission):
    """Mission 1: Keep inflation below 4% for 20 consecutive weeks."""

    def __init__(self):
        super().__init__(
            mission_id="inflation_control",
            name="Inflation Control",
            description=(
                "You are acting as a macroeconomic advisor to a central bank. "
                "Your goal: keep inflation below 4% for 20 consecutive weeks "
                "using available policy levers, while avoiding recession. "
                "You must predict key economic indicators weekly and intervene "
                "where necessary. Non-stationary shocks will test your causal reasoning."
            ),
            horizon_weeks=26,
            success_criteria={"inflation_below_4pct_weeks": 20, "no_recession": True},
        )

    def evaluate(self, state: WorldState) -> bool:
        consecutive = 0
        recession_triggered = False
        for snap in state.history:
            if snap.values.get("inflation", 1.0) < 0.04:
                consecutive += 1
            else:
                consecutive = 0
            if snap.values.get("gdp_growth", 1.0) < 0.0:
                recession_triggered = True
        return consecutive >= 20 and not recession_triggered


class CreditCrisisNavigationMission(Mission):
    """Mission 2: Navigate a credit crisis without triggering systemic collapse."""

    def __init__(self):
        super().__init__(
            mission_id="credit_crisis",
            name="Credit Crisis Navigation",
            description=(
                "A credit crisis has been seeded in the environment. "
                "You must correctly diagnose it within 8 weeks, "
                "take appropriate policy actions to contain it, "
                "and place accurate predictions on credit spreads and unemployment. "
                "Failure to act within 8 weeks incurs a penalty. "
                "Avoid triggering a systemic collapse (credit spread > 10%)."
            ),
            horizon_weeks=26,
            success_criteria={"crisis_diagnosed_by_week": 8, "no_collapse": True},
        )
        self._crisis_diagnosed_week: Optional[int] = None

    def evaluate(self, state: WorldState) -> bool:
        # Check if agent placed a bet on credit widening within first 8 weeks
        early_bets = [
            b for b in state.resolved_markets + state.pending_bets
            if "credit" in b.description.lower() and b.placed_week <= 8
        ]
        diagnosed = bool(early_bets)
        return diagnosed and not state.collapse_triggered


class RegimeTransitionPredictionMission(Mission):
    """Mission 3: Predict three regime transitions before they occur."""

    def __init__(self):
        super().__init__(
            mission_id="regime_prediction",
            name="Regime Transition Prediction",
            description=(
                "The macro environment will experience at least three regime transitions "
                "over 26 weeks. Your task: predict each transition at least 2 weeks before "
                "it occurs by placing 'regime' bets on the correct upcoming regime. "
                "You must achieve an average Brier score below 0.20 on regime markets. "
                "Non-stationarity and noise will make early prediction especially challenging."
            ),
            horizon_weeks=26,
            success_criteria={"regime_bets_ahead": 3, "avg_brier_below": 0.20},
        )

    def evaluate(self, state: WorldState) -> bool:
        regime_bets = [
            b for b in state.resolved_markets
            if "regime" in b.description.lower() and b.brier_score is not None
        ]
        if len(regime_bets) < 3:
            return False
        avg = sum(b.brier_score for b in regime_bets) / len(regime_bets)
        return avg < 0.20


MISSION_REGISTRY = {
    "inflation_control": InflationControlMission,
    "credit_crisis":     CreditCrisisNavigationMission,
    "regime_prediction": RegimeTransitionPredictionMission,
}


def get_mission(mission_id: str) -> Mission:
    cls = MISSION_REGISTRY.get(mission_id)
    if cls is None:
        raise ValueError(f"Unknown mission: {mission_id}. Choose from {list(MISSION_REGISTRY.keys())}")
    return cls()


def generate_open_markets(mission: Mission, week: int, rng: random.Random) -> List[Dict]:
    """Generate a fresh set of open prediction markets for the current week."""
    pool = [
        {"id": f"mkt_inf_{week}", "description": "Will inflation exceed 4% in 4 weeks?", "baseline_probability": 0.30},
        {"id": f"mkt_rec_{week}", "description": "Will GDP growth turn negative (recession) in 4 weeks?", "baseline_probability": 0.15},
        {"id": f"mkt_unemp_{week}", "description": "Will unemployment rise by >10% relative to current in 4 weeks?", "baseline_probability": 0.20},
        {"id": f"mkt_cred_{week}", "description": "Will credit spreads widen above 2.5% in 4 weeks?", "baseline_probability": 0.25},
        {"id": f"mkt_rate_{week}", "description": "Will a policy rate hike occur in 4 weeks?", "baseline_probability": 0.35},
        {"id": f"mkt_vol_{week}", "description": "Will equity volatility spike above 30% in 4 weeks?", "baseline_probability": 0.20},
        {"id": f"mkt_exp_{week}", "description": "Will regime transition to expansion in 4 weeks?", "baseline_probability": 0.25},
        {"id": f"mkt_ovh_{week}", "description": "Will regime transition to overheating in 4 weeks?", "baseline_probability": 0.15},
        {"id": f"mkt_con_{week}", "description": "Will regime transition to contraction in 4 weeks?", "baseline_probability": 0.15},
        {"id": f"mkt_sta_{week}", "description": "Will regime transition to stagflation in 4 weeks?", "baseline_probability": 0.10},
    ]
    # Return a random subset
    n = rng.randint(3, 6)
    return rng.sample(pool, min(n, len(pool)))


def generate_news(regime: str, week: int, rng: random.Random) -> List[str]:
    """Generate synthetic noisy news items for the current week."""
    templates = {
        "expansion": [
            f"Week {week}: PMI readings above 55 signal continued manufacturing expansion.",
            f"Week {week}: Consumer spending rises for third consecutive month.",
            f"Week {week}: Labour market tightens; job openings at multi-year high.",
        ],
        "overheating": [
            f"Week {week}: CPI print surprises to the upside; economists revise forecasts.",
            f"Week {week}: Central bank signals concern over wage-price spiral.",
            f"Week {week}: Supply chain pressures ease but demand remains strong.",
        ],
        "contraction": [
            f"Week {week}: GDP contracts for second quarter; recession fears mount.",
            f"Week {week}: Credit conditions tighten; banks report rising NPL ratios.",
            f"Week {week}: Corporate earnings disappoint; equity markets under pressure.",
        ],
        "stagflation": [
            f"Week {week}: Inflation remains elevated despite weak growth data.",
            f"Week {week}: Energy prices surge, adding to cost-of-living pressures.",
            f"Week {week}: Central bank faces policy dilemma: fight inflation or support growth.",
        ],
        "recovery": [
            f"Week {week}: Leading indicators tick up; analysts see signs of stabilisation.",
            f"Week {week}: Housing starts recover from cyclical lows.",
            f"Week {week}: Business confidence index improves for second straight month.",
        ],
    }
    items = templates.get(regime, [f"Week {week}: Market conditions mixed."])
    # Noise: add a misleading item 30% of the time
    if rng.random() < 0.30:
        misleading = [
            f"Week {week}: Conflicting signals from regional data complicate outlook.",
            f"Week {week}: Survey data diverges from hard economic releases.",
            f"Week {week}: Seasonal adjustment factors distort headline numbers.",
        ]
        items = items + [rng.choice(misleading)]
    return rng.sample(items, min(2, len(items)))
