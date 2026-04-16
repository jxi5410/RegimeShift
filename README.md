# RegimeShift

**A long-horizon causal reasoning RL environment for frontier model benchmarking.**

Submitted to the Complex Worlds Hackathon (General Reasoning × Entrepreneurs First × Air Street Capital).

---

## Overview

RegimeShift drops an agent into a non-stationary macroeconomic world. The agent must:

1. **Diagnose** the current macro regime (expansion / overheating / contraction / stagflation / recovery) from noisy KPI signals and synthetic news
2. **Predict** the evolution of key indicators by placing Brier-scored prediction market bets
3. **Intervene** using policy levers (interest rates, fiscal stimulus, trade tariffs) to achieve mission objectives
4. **Adapt** as the world undergoes unannounced regime transitions

Episodes span **26 weeks**, require **500–3,000+ tool calls**, and test capabilities that only emerge at long horizons: delayed credit assignment, causal attribution under noise, and non-stationary planning.

---

## Why it qualifies

| Criterion | How RegimeShift meets it |
|---|---|
| **Long horizon** | 500–3,000+ tool calls per episode; decisions made at week 1 affect outcomes at week 20+ |
| **Capability tangent** | Causal attribution under noise, regime transition prediction, delayed Brier scoring — none solvable by pattern-matching alone |
| **Hard but tractable** | Naive baseline ~0.32 reward; scripted baseline ~0.37; skilled agent headroom 0.55–0.75 |

---

## Quick start

```bash
git clone https://github.com/jxi5410/RegimeShift.git
cd RegimeShift
pip install -e ".[dev]"
pytest tests/ -v
python scripts/smoke_test.py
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
| `inflation_control` | Inflation Control | Keep inflation <4% for 20 consecutive weeks without triggering recession |
| `credit_crisis` | Credit Crisis Navigation | Diagnose and contain a seeded credit crisis; no systemic collapse |
| `regime_prediction` | Regime Transition Prediction | Predict 3 regime transitions with avg Brier score <0.20 |

---

## Tools (12 total)

**Investigation**: `query_kpi_history`, `query_regime_analogue`, `inspect_market`, `scan_news`, `cross_reference`, `estimate_causal_path`

**Prediction**: `place_bet`, `revise_bet`

**Policy**: `adjust_policy_lever`, `request_policy_report`

**Meta**: `advance_time`, `end_episode`

---

## Reward

- **Dense**: Brier-score-based reward on each resolved prediction market bet
- **Terminal**: Mission success bonus (+0.20) + collapse penalty (−0.50)
- **Range**: [−1.0, +1.0]

---

## Difficulty calibration

| Agent type | Mean reward | Collapse rate |
|---|---|---|
| Naive random | ~0.32 | ~17% |
| Scripted active baseline | ~0.37 | ~17% |
| Skilled agent (expected) | 0.55–0.75 | <5% |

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
  test_env.py      — 16 unit tests
scripts/
  smoke_test.py    — end-to-end smoke test (naive agent)
  active_baseline.py — scripted baseline for difficulty calibration
```

---

## Licence

MIT
