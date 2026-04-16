"""RegimeShiftEnv: main Gym-compatible long-horizon causal RL environment."""
from __future__ import annotations

import random
from typing import Any, Dict, Optional, Tuple

from .world_state import WorldState, KPISnapshot
from .simulator import KPISimulator
from .tools import ToolRegistry, ToolResult
from .reward import RewardCalculator
from .missions import get_mission, generate_open_markets, generate_news


class RegimeShiftEnv:
    """
    A long-horizon macroeconomic causal reasoning environment.

    Observation space : Dict (serialisable, see WorldState.to_observation_dict)
    Action space      : {"tool": str, **kwargs} — agent calls tools by name
    Reward            : Dense (Brier-based per resolved bet) + terminal

    Episode length    : 26 weeks (standard), usually 150–250 tool calls for the bundled agents
    """

    STARTING_REGIMES = ["expansion", "recovery", "contraction"]

    def __init__(self, mission_id: str = "inflation_control", seed: int = 42):
        self.mission_id = mission_id
        self.seed = seed
        self._rng = random.Random(seed)
        self._sim: Optional[KPISimulator] = None
        self._reward_calc: Optional[RewardCalculator] = None
        self._tools: Optional[ToolRegistry] = None
        self.state: Optional[WorldState] = None
        self._effective_policy_levers: Dict[str, float] = {}
        self._forced_transition_weeks: set[int] = set()

    # ------------------------------------------------------------------
    # Public API
    # ------------------------------------------------------------------

    def reset(self) -> Dict:
        """Reset the environment and return the initial observation."""
        self._rng = random.Random(self.seed)
        mission = get_mission(self.mission_id)

        starting_regime = self._choose_starting_regime()
        self._sim = KPISimulator(seed=self.seed)
        initial_snap = self._sim.initialise(starting_regime)
        initial_news = generate_news(starting_regime, week=0, rng=self._rng)
        self._apply_initial_mission_setup(initial_snap, initial_news)

        self.state = WorldState(
            seed=self.seed,
            mission_id=self.mission_id,
            week=0,
            horizon=mission.horizon_weeks,
            current_regime=starting_regime,
            history=[initial_snap],
            open_markets=[],
            policy_levers={"policy_rate": 0.02, "fiscal_stimulus": 0.0, "trade_tariff": 0.0},
            news_feed=initial_news,
        )
        if self.mission_id == "credit_crisis":
            self.state.event_log.append({"type": "crisis_seeded", "week": 0})
        self.state.open_markets = generate_open_markets(
            mission,
            week=0,
            rng=self._rng,
            current_regime=self.state.current_regime,
        )
        self._reward_calc = RewardCalculator()
        self._tools = ToolRegistry(self.state, self._rng)
        self._effective_policy_levers = dict(self.state.policy_levers)
        self._forced_transition_weeks = {6, 13, 20} if self.mission_id == "regime_prediction" else set()

        return self.state.to_observation_dict(observation_rng=self._rng)

    def step(self, action: Dict[str, Any]) -> Tuple[Dict, float, bool, Dict]:
        """
        Execute one agent action.

        action = {"tool": "tool_name", **kwargs}

        Returns
        -------
        observation, reward, done, info
        """
        assert self.state is not None, "Call reset() before step()."

        tool_name = action.get("tool")
        kwargs = {k: v for k, v in action.items() if k != "tool"}
        if self._check_done():
            info = {
                "tool_result": {
                    "tool": tool_name,
                    "success": False,
                    "data": "Episode already terminated. Call reset() to start a new run.",
                },
                "week": self.state.week,
                "regime": self.state.current_regime,
                "collapse": self.state.collapse_triggered,
                "tool_calls": self.state.tool_call_count,
            }
            return self.state.to_observation_dict(observation_rng=self._rng), 0.0, True, info

        result: ToolResult = self._tools.call(tool_name, **kwargs)
        reward = 0.0

        # Handle advance_time specially — it drives the simulation forward
        if tool_name == "advance_time" and result.success:
            weeks_to_advance = result.data.get("advancing_weeks", 1)
            reward = self._advance_weeks(weeks_to_advance)

        # Handle end_episode
        if tool_name == "end_episode":
            self.state.episode_done = True

        # Resolve any bets whose window has passed
        reward += self._reward_calc.resolve_bets(self.state)

        # Check termination
        done = self._check_done()
        if done:
            mission = get_mission(self.mission_id)
            mission_success = mission.evaluate(self.state)
            self.state.episode_done = True
            reward += self._reward_calc.terminal_reward(self.state, mission_success)
        else:
            mission_success = False

        info = {
            "tool_result": result.to_dict(),
            "week": self.state.week,
            "regime": self.state.current_regime,
            "collapse": self.state.collapse_triggered,
            "tool_calls": self.state.tool_call_count,
            "mission_success": mission_success,
        }

        return self.state.to_observation_dict(observation_rng=self._rng), reward, done, info

    def available_tools(self):
        return self._tools.available_tools if self._tools else []

    # ------------------------------------------------------------------
    # Internal helpers
    # ------------------------------------------------------------------

    def _advance_weeks(self, n: int) -> float:
        """Step the simulator forward by n weeks. Return accumulated step reward."""
        mission = get_mission(self.mission_id)
        for _ in range(n):
            if self.state.episode_done or self.state.week >= self.state.horizon:
                self.state.episode_done = True
                break
            self.state.week += 1
            policy_effect = self._compute_policy_effect()
            forced_regime = self._forced_transition_for_week(self.state.week, self.state.current_regime)
            previous_regime = self.state.current_regime
            new_regime, snap = self._sim.step(
                self.state.week,
                self.state.current_regime,
                policy_effect,
                forced_regime=forced_regime,
            )
            snap = self._sync_policy_snapshot(snap)
            self.state.current_regime = new_regime
            self.state.history.append(snap)
            if new_regime != previous_regime:
                self.state.event_log.append({
                    "type": "regime_transition",
                    "week": self.state.week,
                    "from": previous_regime,
                    "to": new_regime,
                })

            # Collapse check
            if snap.is_catastrophic():
                self.state.collapse_triggered = True
                self.state.episode_done = True
                break

            # Refresh markets and news every 4 weeks
            if self.state.week % 4 == 0:
                self.state.open_markets = generate_open_markets(
                    mission,
                    self.state.week,
                    self._rng,
                    current_regime=self.state.current_regime,
                )
                self.state.news_feed.extend(generate_news(new_regime, self.state.week, self._rng))

        return 0.0

    def _check_done(self) -> bool:
        if self.state.episode_done:
            return True
        if self.state.collapse_triggered:
            return True
        if self.state.week >= self.state.horizon:
            return True
        return False

    def _choose_starting_regime(self) -> str:
        if self.mission_id == "credit_crisis":
            return "contraction"
        if self.mission_id == "regime_prediction":
            return self._rng.choice(["expansion", "recovery"])
        return self._rng.choice(self.STARTING_REGIMES)

    def _apply_initial_mission_setup(self, initial_snap: KPISnapshot, initial_news: list[str]) -> None:
        if self.mission_id == "credit_crisis":
            initial_snap.values["credit_spread"] = max(initial_snap.values["credit_spread"], 0.038)
            initial_snap.values["unemployment"] = max(initial_snap.values["unemployment"], 0.075)
            initial_snap.values["equity_vol"] = max(initial_snap.values["equity_vol"], 0.29)
            initial_snap.values["gdp_growth"] = min(initial_snap.values["gdp_growth"], -0.005)
            initial_snap.noisy_signal.update({
                "credit_spread": initial_snap.values["credit_spread"],
                "unemployment": initial_snap.values["unemployment"],
                "equity_vol": initial_snap.values["equity_vol"],
                "gdp_growth": initial_snap.values["gdp_growth"],
            })
            initial_news.extend([
                "Week 0: Funding markets seize up as wholesale spreads gap wider overnight.",
                "Week 0: Bank treasury desks flag a sharp deterioration in short-term credit liquidity.",
            ])
        self._sync_policy_snapshot(initial_snap)

    def _compute_policy_effect(self) -> Dict[str, float]:
        for lever, current_value in self.state.policy_levers.items():
            previous = self._effective_policy_levers.get(lever, current_value)
            self._effective_policy_levers[lever] = previous * 0.65 + current_value * 0.35

        policy_rate_gap = self._effective_policy_levers.get("policy_rate", 0.02) - 0.02
        fiscal_stimulus = self._effective_policy_levers.get("fiscal_stimulus", 0.0)
        trade_tariff = self._effective_policy_levers.get("trade_tariff", 0.0)
        return {
            "inflation": (-0.18 * policy_rate_gap) + (0.35 * fiscal_stimulus) + (0.22 * trade_tariff),
            "gdp_growth": (-0.10 * max(policy_rate_gap, 0.0)) + (1.40 * fiscal_stimulus) - (0.45 * trade_tariff),
            "unemployment": 0.08 * max(policy_rate_gap, 0.0) - (0.04 * fiscal_stimulus),
            "credit_spread": 0.12 * max(policy_rate_gap, 0.0) - (0.10 * fiscal_stimulus),
            "trade_balance": -0.90 * trade_tariff + (0.15 * fiscal_stimulus),
            "equity_vol": 0.12 * max(policy_rate_gap, 0.0) + (0.06 * trade_tariff),
            "consumer_confidence": (-0.10 * max(policy_rate_gap, 0.0)) + (0.08 * fiscal_stimulus),
        }

    def _forced_transition_for_week(self, week: int, current_regime: str) -> Optional[str]:
        if week not in self._forced_transition_weeks:
            return None
        candidates = [
            regime for regime in ["expansion", "overheating", "contraction", "stagflation", "recovery"]
            if regime != current_regime
        ]
        return self._rng.choice(candidates)

    def _sync_policy_snapshot(self, snap: KPISnapshot) -> KPISnapshot:
        current_policy_rate = self.state.policy_levers["policy_rate"] if self.state is not None else 0.02
        snap.values["policy_rate"] = current_policy_rate
        noisy_policy_rate = current_policy_rate + self._rng.gauss(0, 0.0015)
        snap.noisy_signal["policy_rate"] = round(max(0.0, min(0.12, noisy_policy_rate)), 4)
        return snap
