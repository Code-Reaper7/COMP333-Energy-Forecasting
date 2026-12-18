# COMP333 Energy Forecasting

LLM-assisted data science pipeline predicting hourly electricity consumption (`total_energy_consumed`) in Québec, substations A/B/C, Jan 2022 – Jun 2024. Regression, metric: RMSE (lower is better; negative delta = improvement). Due Dec 18, 2026, 9:00 am.

## Git rules (IMPORTANT)

- **NEVER push to `main`.** Never commit on `main`, never `git push origin main`, never merge into `main`. `main` only receives the final, team-approved version.
- All work happens on the **`development`** branch:
  1. `git checkout development`
  2. `git pull` before starting work
  3. Make changes, then **test locally**: the code must run without errors
  4. `git add` only your own files, then commit with a message like `Issue #X: description`
  5. `git pull` again, then `git push` (to `development`)
- Never use `git push --force` or rewrite shared history.
- On a merge conflict, stop and ask the user; do not resolve it by discarding teammates' work.

## Repository layout

- `data/`: original CSVs (electricity, Montréal weather, Québec calendar, Québec holidays). Do not modify.
- `src/`: one Python script per stage (`integration.py`, `baseline.py`, `cleaning.py`, `transformation.py`, `feature_selection.py`, `modeling.py`, `testing.py`, `llm_prediction.py`)
- `prompts/chatgpt/`, `prompts/gemini/`: every prompt and LLM response, one `.md` per stage
- `results/`: CSV outputs, improvement table, comparisons, `verification.md`
- `notebooks/`: copy of the final Colab notebook

## Project rules

- Use the chronological train/validation/test split from Issue #1; never tune on the test set.
- Fit imputation, scaling and thresholds on training data only (no leakage).
- Report RMSE on the original consumption scale; compare every step against the same baseline.
- Each stage must use both ChatGPT and Gemini and document prompts, recommendations, validation and human decisions.
