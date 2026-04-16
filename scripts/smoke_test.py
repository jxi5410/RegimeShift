"""
Smoke test: run one complete episode with a naive random agent.
Confirms environment runs end-to-end without crashing.
"""
import sys
import os
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import random
from regime_shift import RegimeShiftEnv

MISSIONS = ["inflation_control", "credit_crisis", "regime_prediction"]


def run_episode(mission_id: str, seed: int) -> dict:
    env = RegimeShiftEnv(mission_id=mission_id, seed=seed)
    obs = env.reset()
    rng = random.Random(seed + 1000)

    total_reward = 0.0
    tool_calls = 0
    done = False

    while not done:
        tool = rng.choice([t for t in env.available_tools() if t != "end_episode"])

        # Build kwargs based on tool
        if tool == "query_kpi_history":
            from regime_shift.world_state import KPI_NAMES
            kwargs = {"kpi": rng.choice(KPI_NAMES)}
        elif tool == "advance_time":
            kwargs = {"weeks": rng.randint(1, 2)}
        elif tool == "place_bet":
            markets = env.state.open_markets
            if not markets:
                kwargs = {"tool": "scan_news"}
                tool = "scan_news"
                kwargs = {}
            else:
                mkt = rng.choice(markets)
                kwargs = {
                    "market_id": mkt["id"],
                    "predicted_probability": rng.uniform(0.1, 0.9),
                    "resolve_in_weeks": rng.randint(2, 4),
                }
        elif tool == "adjust_policy_lever":
            kwargs = {
                "lever": rng.choice(["policy_rate", "fiscal_stimulus"]),
                "delta": rng.uniform(-0.005, 0.005),
            }
        elif tool == "inspect_market":
            markets = env.state.open_markets
            if markets:
                kwargs = {"market_id": rng.choice(markets)["id"]}
            else:
                tool = "scan_news"
                kwargs = {}
        elif tool == "cross_reference":
            from regime_shift.world_state import KPI_NAMES
            kpis = rng.sample(KPI_NAMES, 2)
            kwargs = {"kpi_a": kpis[0], "kpi_b": kpis[1]}
        elif tool == "estimate_causal_path":
            from regime_shift.world_state import KPI_NAMES
            kpis = rng.sample(KPI_NAMES, 2)
            kwargs = {"cause": kpis[0], "effect": kpis[1]}
        elif tool == "query_regime_analogue":
            from regime_shift.world_state import REGIMES
            kwargs = {"regime": rng.choice(list(REGIMES.keys()))}
        elif tool == "revise_bet":
            pending = env.state.pending_bets
            if pending:
                bet = rng.choice(pending)
                kwargs = {"market_id": bet.market_id, "new_probability": rng.uniform(0.1, 0.9)}
            else:
                tool = "scan_news"
                kwargs = {}
        else:
            kwargs = {}

        obs, reward, done, info = env.step({"tool": tool, **kwargs})
        total_reward += reward
        tool_calls += 1

        if tool_calls > 500:  # Safety cap for smoke test
            break

    return {
        "mission": mission_id,
        "seed": seed,
        "total_reward": round(total_reward, 4),
        "tool_calls": tool_calls,
        "weeks_reached": env.state.week,
        "collapse": env.state.collapse_triggered,
        "resolved_bets": len(env.state.resolved_markets),
    }


if __name__ == "__main__":
    print("=== RegimeShift Smoke Test ===\n")
    for mission in MISSIONS:
        for seed in [42, 99]:
            result = run_episode(mission, seed)
            print(f"  {result['mission']} seed={result['seed']}: "
                  f"reward={result['total_reward']:.3f} "
                  f"tools={result['tool_calls']} "
                  f"weeks={result['weeks_reached']} "
                  f"collapse={result['collapse']} "
                  f"resolved_bets={result['resolved_bets']}")
    print("\n✓ Smoke test complete — no crashes.")
