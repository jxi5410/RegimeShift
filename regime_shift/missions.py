"""Mission definitions: three distinct long-horizon objectives."""
from __future__ import annotations

import random
from dataclasses import dataclass
from typing import Any, Dict, List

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
        max_consecutive = 0
        recession_triggered = False
        for snap in state.history:
            if snap.values.get("inflation", 1.0) < 0.04:
                consecutive += 1
                max_consecutive = max(max_consecutive, consecutive)
            else:
                consecutive = 0
            if snap.values.get("gdp_growth", 1.0) < 0.0:
                recession_triggered = True
        return max_consecutive >= 20 and not recession_triggered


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

    def evaluate(self, state: WorldState) -> bool:
        early_bets = [
            b for b in state.resolved_markets + state.pending_bets
            if b.market_context.get("kpi") == "credit_spread" and b.placed_week <= 8
        ]
        early_actions = [
            event for event in state.event_log
            if event.get("type") == "policy_adjustment" and event.get("week", 99) <= 8
        ]
        crisis_seeded = any(event.get("type") == "crisis_seeded" for event in state.event_log)
        return crisis_seeded and bool(early_bets) and bool(early_actions) and not state.collapse_triggered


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
        transitions = [
            event for event in state.event_log
            if event.get("type") == "regime_transition"
        ]
        if len(transitions) < 3:
            return False

        matched_scores: List[float] = []
        matched_weeks = set()
        for transition in transitions:
            matching_bet = next(
                (
                    bet for bet in state.resolved_markets
                    if bet.market_context.get("kind") == "regime"
                    and bet.market_context.get("target_regime") == transition.get("to")
                    and bet.resolve_week == transition.get("week")
                    and bet.placed_week <= transition.get("week", 0) - 2
                    and transition.get("week") not in matched_weeks
                    and bet.brier_score is not None
                ),
                None,
            )
            if matching_bet is not None:
                matched_weeks.add(transition["week"])
                matched_scores.append(matching_bet.brier_score)

        if len(matched_scores) < 3:
            return False
        avg = sum(matched_scores) / len(matched_scores)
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


def _market(
    market_id: str,
    description: str,
    baseline_probability: float,
    kind: str,
    resolve_in_weeks: int = 4,
    **metadata: Any,
) -> Dict[str, Any]:
    return {
        "id": market_id,
        "description": description,
        "baseline_probability": baseline_probability,
        "resolve_in_weeks": resolve_in_weeks,
        "kind": kind,
        **metadata,
    }


def generate_open_markets(
    mission: Mission,
    week: int,
    rng: random.Random,
    current_regime: Optional[str] = None,
) -> List[Dict]:
    """Generate a fresh set of open prediction markets for the current week."""
    core_pool = [
        _market(
            f"mkt_inf_{week}",
            "Will inflation exceed 4% in 4 weeks?",
            0.30,
            "threshold",
            kpi="inflation",
            threshold=0.04,
            operator=">",
        ),
        _market(
            f"mkt_rec_{week}",
            "Will GDP growth turn negative (recession) in 4 weeks?",
            0.15,
            "threshold",
            kpi="gdp_growth",
            threshold=0.0,
            operator="<",
        ),
        _market(
            f"mkt_unemp_{week}",
            "Will unemployment rise by more than 1pp in 4 weeks?",
            0.20,
            "delta_threshold",
            kpi="unemployment",
            threshold=0.01,
            operator=">",
        ),
        _market(
            f"mkt_cred_{week}",
            "Will credit spreads widen above 2.5% in 4 weeks?",
            0.25,
            "threshold",
            kpi="credit_spread",
            threshold=0.025,
            operator=">",
        ),
        _market(
            f"mkt_rate_{week}",
            "Will a policy rate hike occur in 4 weeks?",
            0.35,
            "policy_change",
            kpi="policy_rate",
            threshold=0.0025,
        ),
        _market(
            f"mkt_vol_{week}",
            "Will equity volatility spike above 30% in 4 weeks?",
            0.20,
            "threshold",
            kpi="equity_vol",
            threshold=0.30,
            operator=">",
        ),
    ]

    regime_markets = [
        _market(
            f"mkt_{regime[:3]}_{week}",
            f"Will regime transition to {regime} in 4 weeks?",
            0.18 if regime == "overheating" else 0.22,
            "regime",
            target_regime=regime,
        )
        for regime in ["expansion", "overheating", "contraction", "stagflation", "recovery"]
        if regime != current_regime
    ]

    if mission.mission_id == "inflation_control":
        mandatory = [core_pool[0], core_pool[1], core_pool[4]]
        optional = [core_pool[2], core_pool[5], *regime_markets]
    elif mission.mission_id == "credit_crisis":
        mandatory = [core_pool[3], core_pool[2], core_pool[5]]
        optional = [core_pool[1], core_pool[4], *regime_markets]
    elif mission.mission_id == "regime_prediction":
        mandatory = regime_markets[: min(3, len(regime_markets))]
        optional = [core_pool[0], core_pool[1], core_pool[3], core_pool[5], *regime_markets[min(3, len(regime_markets)):]]
    else:
        mandatory = core_pool[:2]
        optional = [*core_pool[2:], *regime_markets]

    n_optional = min(len(optional), rng.randint(1, 3))
    return mandatory + rng.sample(optional, n_optional)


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
