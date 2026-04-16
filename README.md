# RegimeShift

**A long-horizon causal reasoning RL environment for frontier model benchmarking.**

Submitted to the Complex Worlds Hackathon (General Reasoning × Entrepreneurs First × Air Street Capital).

---

## Overview

RegimeShift drops an agent into a seeded, non-stationary macroeconomic world. The agent must:

1. **Diagnose** the current macro regime (expansion / overheating / contraction / stagflation / recovery) from noisy KPI signals and synthetic news
2. **Predict** the evolution of key indicators by placing structured, Brier-scored prediction market bets
3. **Intervene** using policy levers (interest rates, fiscal stimulus, trade tariffs) to achieve mission objectives
4. **Adapt** as the world undergoes regime transitions, with mission-specific shocks and constraints

Episodes span **26 weeks**. The bundled smoke and baseline agents typically finish in roughly **150–250 tool calls**, while more investigative agents can spend substantially more. The environment is deterministic by seed and aimed at delayed credit assignment, causal attribution under noise, and non-stationary planning.

---

## Why it qualifies

| Criterion | How RegimeShift meets it |
|---|---|
| **Long horizon** | Decisions made at week 1 affect outcomes at week 20+; agents can keep investigating, betting, revising, and intervening across a 26-week episode |
| **Capability tangent** | Causal attribution under noise, regime transition prediction, delayed Brier scoring — none solvable by pattern-matching alone |
| **Hard but tractable** | Bundled smoke and scripted agents run end-to-end, but both leave clear headroom on mission success and risk-adjusted reward |

---

## Quick start

```bash
git clone https://github.com/jxi5410/RegimeShift.git
cd RegimeShift
pip install -e ".[dev]"
python3 -m pytest tests/ -v
python3 scripts/smoke_test.py
python3 scripts/active_baseline.py
```

---

## Environment API

```python
from regime_shift import RegimeShiftEnv

env = RegimeShiftEnv(mission_id="inflation_control", seed=42)
obs = env.reset()

done = False
while not done:
    action = {"tool": "query_kpi_history", "kpi": "inflation"}
    obs, reward, done, info = env.step(action)
```

---

## Missions

| ID | Name | Objective |
|---|---|---|
| `inflation_control` | Inflation Control | Keep inflation below 4% for any 20-week streak without triggering recession |
| `credit_crisis` | Credit Crisis Navigation | Start in a seeded credit-stress scenario, diagnose it early, take policy action by week 8, and avoid systemic collapse |
| `regime_prediction` | Regime Transition Prediction | Predict at least 3 actual regime transitions at least 2 weeks early with average matched Brier score below 0.20 |

Mission differences are now structural rather than cosmetic:

- `credit_crisis` starts in contraction with stressed credit spreads, weaker growth, and crisis-specific news.
- `regime_prediction` forces at least three regime transitions over the episode so the task is always achievable.
- Open markets are mission-aware and always include the relevant target markets for that mission.

---

## Tools (12 total)

**Investigation**: `query_kpi_history`, `query_regime_analogue`, `inspect_market`, `scan_news`, `cross_reference`, `estimate_causal_path`

**Prediction**: `place_bet`, `revise_bet`

**Policy**: `adjust_policy_lever`, `request_policy_report`

**Meta**: `advance_time`, `end_episode`

---

## Reward

- **Dense**: Each resolved market pays a centred Brier reward in `[-1, 1]`, where a random 50/50 forecast scores `0`
- **Revision cost**: Each `revise_bet` adds `+0.05` to that bet’s final Brier score at resolution
- **Terminal**: Mission success bonus (`+0.20`) plus collapse penalty (`−0.50`)
- **Episode total**: Cumulative across resolved markets, so total episode return is not globally clipped to `[-1, 1]`

Market integrity rules:

- Each market has a fixed `resolve_in_weeks` horizon; agents cannot override it.
- Only one live position per market is allowed; use `revise_bet` to change an existing forecast.
- Market resolution uses structured metadata rather than description parsing, so judge runs stay deterministic across processes.

---

## Bundled baselines

| Script | Purpose | Current behaviour |
|---|---|---|
| `scripts/smoke_test.py` | Random-agent crash/sanity check | On the default seeds, completes episodes without crashes and usually lands between roughly `-3.8` and `-0.8` total return |
| `scripts/active_baseline.py` | Conservative scripted policy/betting baseline | On the default seeds, completes episodes and currently lands between roughly `-1.0` and `+1.3` total return |

These scripts are intended as reproducible sanity checks, not as frozen benchmark claims. If you change environment dynamics, rerun them and update this section.

---

## Project structure

```
regime_shift/
  __init__.py      — public API
  env.py           — RegimeShiftEnv (main class)
  world_state.py   — KPISnapshot, WorldState, regime/transition definitions
  simulator.py     — KPI simulator with regime-switching dynamics
  tools.py         — ToolRegistry (all 12 agent-callable tools)
  reward.py        — RewardCalculator (Brier scoring)
  missions.py      — 3 mission classes + market/news generators
tests/
  test_env.py      — unit tests for env, mission logic, determinism, and reward integrity
scripts/
  smoke_test.py    — end-to-end smoke test (naive agent)
  active_baseline.py — scripted baseline for difficulty calibration
```

## Notes for judges

- Seeded runs are deterministic across interpreter processes.
- Post-terminal actions are rejected rather than mutating finished episodes.
- `python3` is the expected interpreter for local runs.
- The environment is intentionally stylised rather than macroeconometrically realistic, but policy levers now include bounded trade-offs instead of one-way free wins.

---

## Licence

MIT
