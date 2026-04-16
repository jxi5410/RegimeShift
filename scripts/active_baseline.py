"""
Active baseline: a scripted agent that uses basic heuristics.
Establishes a difficulty floor above naive random.
"""
import sys
import os
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from regime_shift import RegimeShiftEnv
from regime_shift.world_state import REGIMES


def run_active_baseline(mission_id: str, seed: int) -> dict:
    env = RegimeShiftEnv(mission_id=mission_id, seed=seed)
    obs = env.reset()

    total_reward = 0.0
    done = False
    investigate_counter = 0
    force_advance = False
    step_count = 0

    while not done:
        if force_advance:
            tool, kwargs = "advance_time", {"weeks": 1}
            force_advance = False
            investigate_counter = 0

        # Phase 1: Investigate (first 3 tool calls per week)
        elif investigate_counter < 3:
            if investigate_counter == 0:
                tool, kwargs = "query_kpi_history", {"kpi": "inflation", "lookback_weeks": 4}
            elif investigate_counter == 1:
                tool, kwargs = "query_kpi_history", {"kpi": "credit_spread", "lookback_weeks": 4}
            else:
                tool, kwargs = "scan_news", {}
            investigate_counter += 1

        # Phase 2: Place bets based on simple heuristics
        elif obs.get("open_markets") and investigate_counter < 6:
            market = obs["open_markets"][0]
            kpis = obs.get("kpis", {})
            inflation = kpis.get("inflation", 0.02)

            # Heuristic: if inflation high, bet on rate hike and more inflation
            if inflation > 0.04 and "inflation" in market["description"].lower():
                prob = 0.70
            elif inflation > 0.04 and "rate" in market["description"].lower():
                prob = 0.65
            elif inflation < 0.02 and "recession" in market["description"].lower():
                prob = 0.40
            else:
                prob = 0.50  # uncertain

            tool = "place_bet"
            kwargs = {
                "market_id": market["id"],
                "predicted_probability": prob,
                "resolve_in_weeks": 4,
            }
            investigate_counter += 1

        # Phase 3: Advance time
        else:
            kpis = obs.get("kpis", {})
            inflation = kpis.get("inflation", 0.02)

            # Apply at most one policy action before forcing the next weekly advance.
            if inflation > 0.05:
                tool = "adjust_policy_lever"
                kwargs = {"lever": "policy_rate", "delta": 0.005}
                force_advance = True
            else:
                tool = "advance_time"
                kwargs = {"weeks": 1}
            investigate_counter = 0

        obs, reward, done, info = env.step({"tool": tool, **kwargs})
        total_reward += reward
        step_count += 1
        if step_count >= 500:
            break

    return {
        "mission": mission_id,
        "seed": seed,
        "total_reward": round(total_reward, 4),
        "tool_calls": env.state.tool_call_count,
        "weeks_reached": env.state.week,
        "collapse": env.state.collapse_triggered,
        "resolved_bets": len(env.state.resolved_markets),
        "cumulative_brier": round(env.state.cumulative_brier(), 4),
        "completed": done,
    }


if __name__ == "__main__":
    import statistics
    print("=== RegimeShift Active Baseline ===\n")
    rewards = []
    missions = ["inflation_control", "credit_crisis", "regime_prediction"]
    for mission in missions:
        for seed in [42, 99, 7]:
            result = run_active_baseline(mission, seed)
            rewards.append(result["total_reward"])
            print(f"  {result['mission']} seed={result['seed']}: "
                  f"reward={result['total_reward']:.3f} "
                  f"brier={result['cumulative_brier']:.3f} "
                  f"collapse={result['collapse']} "
                  f"completed={result['completed']}")
    print(f"\nBaseline stats: mean={statistics.mean(rewards):.3f} "
          f"stdev={statistics.stdev(rewards):.3f} "
          f"min={min(rewards):.3f} max={max(rewards):.3f}")
    print("\n✓ Active baseline complete.")
