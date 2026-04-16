"""RegimeShiftEnv: main Gym-compatible long-horizon causal RL environment."""
from __future__ import annotations

import random
from typing import Any, Dict, Optional, Tuple

from .world_state import WorldState, REGIMES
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

    Episode length    : 26 weeks (standard), up to 3000+ tool calls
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
        self._advance_buffer: int = 0  # weeks buffered from advance_time calls

    # ------------------------------------------------------------------
    # Public API
    # ------------------------------------------------------------------

    def reset(self) -> Dict:
        """Reset the environment and return the initial observation."""
        self._rng = random.Random(self.seed)
        mission = get_mission(self.mission_id)

        starting_regime = self._rng.choice(self.STARTING_REGIMES)
        self._sim = KPISimulator(seed=self.seed)
        initial_snap = self._sim.initialise(starting_regime)

        self.state = WorldState(
            seed=self.seed,
            mission_id=self.mission_id,
            week=0,
            horizon=mission.horizon_weeks,
            current_regime=starting_regime,
            history=[initial_snap],
            open_markets=generate_open_markets(mission, week=0, rng=self._rng),
            policy_levers={"policy_rate": 0.02, "fiscal_stimulus": 0.0, "trade_tariff": 0.0},
            news_feed=generate_news(starting_regime, week=0, rng=self._rng),
        )
        self._reward_calc = RewardCalculator()
        self._tools = ToolRegistry(self.state, self._rng)
        self._advance_buffer = 0

        return self.state.to_observation_dict()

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
            reward += self._reward_calc.terminal_reward(self.state, mission_success)

        info = {
            "tool_result": result.to_dict(),
            "week": self.state.week,
            "regime": self.state.current_regime,
            "collapse": self.state.collapse_triggered,
            "tool_calls": self.state.tool_call_count,
        }

        return self.state.to_observation_dict(), reward, done, info

    def available_tools(self):
        return self._tools.available_tools if self._tools else []

    # ------------------------------------------------------------------
    # Internal helpers
    # ------------------------------------------------------------------

    def _advance_weeks(self, n: int) -> float:
        """Step the simulator forward by n weeks. Return accumulated step reward."""
        reward = 0.0
        mission = get_mission(self.mission_id)
        for _ in range(n):
            self.state.week += 1
            policy_effect = {
                "inflation": -self.state.policy_levers.get("policy_rate", 0) * 0.5,
                "gdp_growth": self.state.policy_levers.get("fiscal_stimulus", 0) * 2.0,
                "trade_balance": -self.state.policy_levers.get("trade_tariff", 0) * 1.0,
            }
            new_regime, snap = self._sim.step(self.state.week, self.state.current_regime, policy_effect)
            self.state.current_regime = new_regime
            self.state.history.append(snap)

            # Collapse check
            if snap.is_catastrophic():
                self.state.collapse_triggered = True
                self.state.episode_done = True
                break

            # Refresh markets and news every 4 weeks
            if self.state.week % 4 == 0:
                self.state.open_markets = generate_open_markets(mission, self.state.week, self._rng)
                self.state.news_feed.extend(generate_news(new_regime, self.state.week, self._rng))

        return reward

    def _check_done(self) -> bool:
        if self.state.episode_done:
            return True
        if self.state.collapse_triggered:
            return True
        if self.state.week >= self.state.horizon:
            return True
        return False
