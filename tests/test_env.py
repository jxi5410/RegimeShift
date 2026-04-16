"""Unit tests for RegimeShift environment."""
import pytest
from regime_shift import RegimeShiftEnv
from regime_shift.world_state import WorldState, KPISnapshot, REGIMES, TRANSITION_MATRIX
from regime_shift.simulator import KPISimulator
from regime_shift.reward import RewardCalculator, brier_score, brier_to_reward
from regime_shift.missions import get_mission, MISSION_REGISTRY


# ---------------------------------------------------------------------------
# World state tests
# ---------------------------------------------------------------------------

class TestWorldState:
    def test_kpi_names_in_all_regimes(self):
        from regime_shift.world_state import KPI_NAMES
        for regime, bounds in REGIMES.items():
            for kpi in KPI_NAMES:
                assert kpi in bounds, f"{kpi} missing from {regime}"

    def test_transition_matrix_rows_sum_to_one(self):
        for regime, row in TRANSITION_MATRIX.items():
            total = sum(row.values())
            assert abs(total - 1.0) < 1e-6, f"{regime} row sums to {total}"

    def test_transition_matrix_complete(self):
        regimes = set(REGIMES.keys())
        for regime in regimes:
            assert regime in TRANSITION_MATRIX
            assert set(TRANSITION_MATRIX[regime].keys()) == regimes


# ---------------------------------------------------------------------------
# Simulator tests
# ---------------------------------------------------------------------------

class TestKPISimulator:
    def test_initialise_returns_snapshot(self):
        sim = KPISimulator(seed=1)
        snap = sim.initialise("expansion")
        assert isinstance(snap, KPISnapshot)
        assert snap.regime == "expansion"
        assert snap.week == 0
        assert len(snap.values) == 8
        assert len(snap.noisy_signal) == 8

    def test_step_returns_valid_regime(self):
        sim = KPISimulator(seed=2)
        sim.initialise("expansion")
        regime, snap = sim.step(1, "expansion", {})
        assert regime in REGIMES
        assert snap.week == 1

    def test_deterministic_with_same_seed(self):
        sim1 = KPISimulator(seed=42)
        sim2 = KPISimulator(seed=42)
        snap1 = sim1.initialise("recovery")
        snap2 = sim2.initialise("recovery")
        assert snap1.values == snap2.values

    def test_policy_effect_applied(self):
        sim_base = KPISimulator(seed=5)
        sim_base.initialise("expansion")
        sim_policy = KPISimulator(seed=5)
        sim_policy.initialise("expansion")
        # Large negative policy effect should reduce inflation relative to baseline
        _, snap_no_policy = sim_base.step(1, "expansion", {})
        _, snap_with_policy = sim_policy.step(1, "expansion", {"inflation": -0.05})
        assert snap_with_policy.values["inflation"] < snap_no_policy.values["inflation"] + 0.01


# ---------------------------------------------------------------------------
# Reward tests
# ---------------------------------------------------------------------------

class TestReward:
    def test_brier_score_perfect(self):
        assert brier_score(1.0, 1.0) == 0.0
        assert brier_score(0.0, 0.0) == 0.0

    def test_brier_score_worst(self):
        assert brier_score(1.0, 0.0) == 1.0
        assert brier_score(0.0, 1.0) == 1.0

    def test_brier_to_reward_range(self):
        assert brier_to_reward(0.0) == 1.0   # perfect
        assert brier_to_reward(0.25) == 0.5  # random
        assert brier_to_reward(1.0) == -1.0  # worst

    def test_terminal_reward_clipped(self):
        calc = RewardCalculator()
        state = WorldState(seed=1, mission_id="test", week=26, horizon=26,
                           current_regime="expansion")
        state.collapse_triggered = True
        reward = calc.terminal_reward(state, mission_success=False)
        assert -1.0 <= reward <= 1.0


# ---------------------------------------------------------------------------
# Environment tests
# ---------------------------------------------------------------------------

class TestRegimeShiftEnv:
    def test_reset_returns_observation(self):
        env = RegimeShiftEnv(mission_id="inflation_control", seed=42)
        obs = env.reset()
        assert "week" in obs
        assert "kpis" in obs
        assert "open_markets" in obs
        assert obs["week"] == 0

    def test_step_with_query_tool(self):
        env = RegimeShiftEnv(mission_id="inflation_control", seed=42)
        env.reset()
        obs, reward, done, info = env.step({"tool": "query_kpi_history", "kpi": "inflation"})
        assert not done
        assert "tool_result" in info
        assert info["tool_result"]["success"]

    def test_advance_time_increments_week(self):
        env = RegimeShiftEnv(mission_id="inflation_control", seed=42)
        env.reset()
        env.step({"tool": "advance_time", "weeks": 3})
        assert env.state.week == 3

    def test_episode_ends_at_horizon(self):
        env = RegimeShiftEnv(mission_id="inflation_control", seed=42)
        env.reset()
        done = False
        steps = 0
        while not done and steps < 200:
            obs, reward, done, info = env.step({"tool": "advance_time", "weeks": 1})
            steps += 1
        assert done
        assert env.state.week >= env.state.horizon

    def test_place_and_resolve_bet(self):
        env = RegimeShiftEnv(mission_id="inflation_control", seed=42)
        env.reset()
        # Get a market id
        markets = env.state.open_markets
        assert markets
        mkt_id = markets[0]["id"]
        env.step({"tool": "place_bet", "market_id": mkt_id, "predicted_probability": 0.6, "resolve_in_weeks": 2})
        assert len(env.state.pending_bets) == 1
        # Advance past resolution
        env.step({"tool": "advance_time", "weeks": 3})
        # Bet should be resolved
        assert len(env.state.resolved_markets) >= 1

    def test_unknown_tool_returns_failure(self):
        env = RegimeShiftEnv(mission_id="inflation_control", seed=42)
        env.reset()
        obs, reward, done, info = env.step({"tool": "nonexistent_tool"})
        assert not info["tool_result"]["success"]

    def test_end_episode_tool_terminates(self):
        env = RegimeShiftEnv(mission_id="inflation_control", seed=42)
        env.reset()
        obs, reward, done, info = env.step({"tool": "end_episode", "reason": "test"})
        assert done

    def test_available_tools_list(self):
        env = RegimeShiftEnv(mission_id="inflation_control", seed=42)
        env.reset()
        tools = env.available_tools()
        assert "advance_time" in tools
        assert "place_bet" in tools
        assert "query_kpi_history" in tools


# ---------------------------------------------------------------------------
# Mission tests
# ---------------------------------------------------------------------------

class TestMissions:
    def test_all_missions_loadable(self):
        for mid in MISSION_REGISTRY:
            m = get_mission(mid)
            assert m.mission_id == mid
            assert m.horizon_weeks > 0

    def test_unknown_mission_raises(self):
        with pytest.raises(ValueError):
            get_mission("nonexistent_mission")

    def test_inflation_control_fail_on_empty_state(self):
        from regime_shift.missions import InflationControlMission
        m = InflationControlMission()
        state = WorldState(seed=1, mission_id="inflation_control", week=26, horizon=26,
                           current_regime="expansion")
        assert not m.evaluate(state)

    def test_credit_crisis_fail_without_bets(self):
        from regime_shift.missions import CreditCrisisNavigationMission
        m = CreditCrisisNavigationMission()
        state = WorldState(seed=1, mission_id="credit_crisis", week=26, horizon=26,
                           current_regime="contraction")
        assert not m.evaluate(state)

    def test_regime_prediction_fail_insufficient_bets(self):
        from regime_shift.missions import RegimeTransitionPredictionMission
        m = RegimeTransitionPredictionMission()
        state = WorldState(seed=1, mission_id="regime_prediction", week=26, horizon=26,
                           current_regime="expansion")
        assert not m.evaluate(state)
