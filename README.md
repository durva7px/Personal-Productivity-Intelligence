# Hourly Productivity Patterns

Predicting and explaining my productive hours from 144 days of hourly self-tracking (Feb-Jun 2026).

**[Live dashboard](https://github.com/durva7px/Personal-Productivity-Intelligence)** | [Notebook walkthrough](project.ipynb)

## Key results
- Best model (Random Forest): PR-AUC **0.59** (95% CI 0.49-0.70) vs 0.06 base rate; 7.4x lift in the top 10% of hours.
- Most predictability is momentum: "time since last productive hour" dominates; time of day adds little.
- Sleep does not predict next-day productivity (rho 0.05, p 0.64).

## Pipeline
Clean and validate -> EDA -> leakage-safe lag features -> walk-forward CV (LR, RF, GBM vs 3 baselines)
-> day-block bootstrap CIs -> grouped permutation importance -> dashboard.
A GenAI module (`genai_coach.py`) narrates results with an LLM and flags any number not traceable to the data.

## Run it
```
pip install -r requirements.txt
python pipeline.py        # regenerates results.json
jupyter notebook project.ipynb
```
The raw CSV is not included for privacy; `results.json` holds the aggregates the dashboard uses.

## Limits
One person, 144 days, ~20% of hours unlogged; "productive" is a definition set in `PROD`.
