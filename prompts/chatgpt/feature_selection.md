# Issue #4 · Feature selection

**COMP 333 · Bashar Eid · ChatGPT (GPT-6.3 Astra) · December 16, 2026**

## Feature selection prompt

I'm working on Issue #4. We have 26 features from Issue #3. Can we use fewer of them and still predict electricity consumption an hour ahead just as well across substations A, B and C?

First, check what we'd actually know when making the prediction. For example, if it's 9 a.m. and we're predicting demand for 10 a.m., can we use the weather readings and event flags in the dataset? I'd also like to see how the model does without the event schedule.

Check which features are correlated and use permutation importance to help decide which smaller sets to try. Keep the same model and time split as Issue #3 so we can compare the results fairly.

Show me the validation RMSE for each set and explain what you'd keep or drop. Once we've picked the features, compare the test RMSE with the original baseline and Issue #3.

## Results for the one-hour forecast

The model predicts hourly electricity consumption for substations A, B and C using **21 of the 26 inputs from [Issue #3](https://github.com/Code-Reaper7/COMP333-Energy-Forecasting/pull/9)**. Test RMSE fell from 9.2410 to 9.2007, a 0.44% improvement. The larger reduction since the original baseline includes the earlier stages of the pipeline.

| Split | Rows | Baseline | After transformation | After selection | Δ vs. baseline | Δ vs. transformation |
|---|---:|---:|---:|---:|---:|---:|
| Validation | 6,486 | 107.2291 | 19.0262 | **18.3565** | −88.8725 | −0.6697 |
| Test | 6,279 | 34.8655 | 9.2410 | **9.2007** | −25.6648 | −0.0403 |

All scores are RMSE in the original consumption units. A negative change means the error decreased.

## How the inputs were chosen

### 1. Check what is known one hour ahead

The transformation model used observed temperature, humidity, wind speed and dew point for the hour being predicted. At 9 a.m., for example, the observations for the 10 a.m. prediction would still be unavailable. Removing these four columns left 22 candidates. The published reference scores keep the original weather inputs, so the comparison also reflects a change in what information the model can use.

The forecast assumes that the previous hour’s meter and sensor readings have arrived. The two event flags also require an advance schedule. The original 22-input comparison kept both holiday flags. The follow-up below checks the schedule assumption directly on the selected 21 inputs.

### 2. Test the two holiday flags

The two flags had a training correlation of 0.9146 but disagreed on 216 training records. Issue #3 suggested trying to remove the calendar flag. Keeping only `calendar_is_holiday` and dropping `is_holiday` gave the lowest validation error on the cleaned data.

| Holiday information retained | Inputs | Validation RMSE |
|---|---:|---:|
| Both flags | 22 | 18.5461 |
| Meter flag only | 21 | 18.7498 |
| Calendar flag only | 21 | **18.3565** |
| Neither flag | 20 | 18.4381 |

### 3. Compare accuracy with simplicity

ChatGPT ranked the eligible inputs by shuffling one column at a time on validation data, repeating each shuffle five times with seed 42. The biggest average increases in RMSE came from shuffling consumption one hour earlier (+74.60), consumption 24 hours earlier (+17.45) and hour of day (+8.42).

Related inputs can substitute for each other, so a low individual importance score was only a reason to test a smaller model. Of [12 validation trials](../../results/feature_selection.csv), the best 21-input set scored **18.3565**. The 10 highest-ranked inputs scored **18.4193**, a difference of 0.0628. The selection procedure fixed the winner using validation RMSE before scoring it on the test set.

## Human judgment

*Bashar Eid · December 17, 2026. These are my decisions after reviewing the results. ChatGPT helped check the numbers and edit the wording. The original feature selection and test scores stayed fixed.*

### Why I kept 21 features

I’d keep the 21 features for this project. Our goal was to get the lowest validation RMSE across all three substations. The 21-feature model scored **18.3565** compared with **18.4193** for the top 10. That’s a drop of 0.0628, or about **0.34%**. It’s a small gain, and the 10-feature model actually did better at station B. I still went with 21 because we’re evaluating one model across A, B and C together.

If the schedule were available in production, I’d lean toward 10 features for simplicity. I’d want to know how often the extra readings arrive late and what it costs to maintain them. We already have the columns in our dataset, but that doesn’t tell us how reliable or expensive they’d be in production.

### Would I use the event schedule?

I’d keep the 21 features for the project comparison as long as we make the forecast assumption clear. If I’m predicting 10 a.m. demand at 9 a.m., I need to know whether the event was already announced by 9 a.m. Seeing a flag in the dataset later doesn’t answer that question.

Both the 21-feature model and the top 10 rely on the schedule. If we can’t confirm that it was available in time, I’d use the five-feature alternative. Its validation RMSE was **21.2620** compared with **18.3565** for the 21 features. I’d accept the higher error because I could make that forecast without knowing the event schedule.

### What did the test set miss?

None of the **6,279 test observations** had either flag turned on. That changes how I’d explain our test RMSE of **9.2007**. It tells us how the model did from April to June, but it leaves out the hours I’m most concerned about. I’d compare actual event hours, the hours around them and regular hours separately. I’d also want to repeat that check on a new winter period before relying on the model during events.

### Could winter have influenced our choice?

We used January through March twice, first to rank features and then to pick the best combination. That could favour features that happened to work well that winter. The 21-feature model and the alternative based on Gemini’s advice each won two earlier quarters. That made me wonder whether I’d pick the same features at a different time of year. I’d repeat the selection using past data only and see how the chosen features do in the following quarter.

### What I’d take from Gemini

I’d keep [Gemini’s suggestion to check different seasons](../gemini/feature_selection.md), but I wouldn’t choose sensors just because their readings vary more. A sensor can fluctuate throughout the day without helping us predict electricity use. Even changing the units can change its variance ranking.

I’d use permutation importance to see which readings the model relies on, then retrain with different combinations and compare validation RMSE. If two sensors carry similar information, the model can rely on one when the other is shuffled. That’s why I wouldn’t drop a sensor based on one ranking alone.

## Evidence from the AI-assisted checks

**ChatGPT’s validation check.** ChatGPT proposed the following questions and ran the comparisons after the feature list was fixed.

> Does the 21-feature model outperform the 10-feature model at every substation? How much does it rely on advance event schedules?

Each run used the same 51,840 training rows and 6,486 validation rows. The overall RMSE pools the squared errors from all three stations before taking the square root. The test set played no part in these checks.

| Substation | Validation rows | 21 inputs | 10 inputs | 19 inputs without event flags |
|---|---:|---:|---:|---:|
| A | 2,162 | **16.2306** | 16.3818 | 18.6064 |
| B | 2,162 | 12.9961 | **12.7491** | 13.8283 |
| C | 2,162 | **24.0532** | 24.2261 | 29.7227 |
| All substations | 6,486 | **18.3565** | 18.4193 | 21.7628 |

- **Accuracy and complexity.** The 10-feature model lowered RMSE at B by 0.2470. The 21-feature model did better at A and C. Its 11 extra inputs comprise five prior-hour sensor readings, five calendar fields and the station identifier. [The feature lists](../../results/feature_selection.csv) establish the difference in inputs. The experiment measured neither maintenance costs nor statistical significance.
- **Schedule availability.** Removing only `challenge_flag` and `pre_post_challenge_flag` raised overall RMSE by 3.4063. Station C had the largest increase (+5.6695). This 21-to-19 comparison keeps the selected holiday flag fixed. The earlier 22-to-20 comparison kept both holiday flags.
- **Sensor ranking.** ChatGPT checked the eight lagged sensors on the training data through 2023. Indoor temperature ranked seventh by raw variance. Yet shuffling it in the 22-input model raised validation RMSE by **3.6420** on average, the largest increase among the sensors. Solar radiance ranked first by variance and its increase was **0.5697**. The [column audit](../../results/selected_features.csv) records the permutation scores.
- **Seasonal check.** Gemini suggested an expanding training window and high-variance sensors. ChatGPT chose four sensors to implement that suggestion. The resulting 15-feature model and the 21-feature model each won two of four earlier quarters. The comparison also changed calendar inputs, so it cannot isolate the effect of ranking sensors by variance. This retrospective check did not provide an independent test of the winner.

## Follow-up checks on the three concerns

*Bashar proposed checking forecast-time availability, event coverage and the choice of season. ChatGPT ran the checks below after the original selection. They leave the official model and scores unchanged.*

### Two ways to remove the event schedule

| January–March 2024 comparison | Inputs | Validation RMSE |
|---|---:|---:|
| Original selection with both flags | 21 | 18.3565 |
| Remove just the two flags and refit | 19 | 21.7628 |
| Exclude both flags before ranking and repeat selection | 5 | 21.2620 |

The new search compared 10 distinct subsets. The best one used hour of day, consumption one and 24 hours earlier, and the previous hour’s thermostat setpoint and indoor temperature. It still assumes timely meter and sensor readings. Its score comes from the same validation period used to choose it. The five-feature option has no official test score.

### When did the errors occur?

The 21-feature model made the following errors in the three quarters with events from January 2023 to June 2024. Counts refer to substation observations. For each 2023 quarter, the model was refitted using only earlier rows. The 21 inputs were chosen later, so the 2023 results are retrospective.

| Observation group | Jan–Mar 2023 | Oct–Dec 2023 | Jan–Mar 2024 |
|---|---:|---:|---:|
| Event | 87.8795 (255) | 67.3880 (84) | 27.5418 (357) |
| Before or after only | 178.1371 (252) | 75.4594 (84) | 45.9898 (348) |
| Neither flag | 58.3681 (5,913) | 18.6870 (6,348) | 14.2790 (5,781) |

Each cell shows RMSE with the number of observations in parentheses. Rows with `challenge_flag = 1` count as events even if both flags are active. The middle group includes only rows with `pre_post_challenge_flag = 1` and no active event. In all three quarters, the largest errors occurred around events. This pattern alone cannot tell us what caused the errors. All 6,279 test rows fell in the group with neither flag, so event RMSE for the test period is undefined.

### Would a different quarter change the selection?

The earlier Gemini comparison scored two fixed selection rules. This check repeated the selection itself. For each 2023 quarter, we trained on data starting in January 2022, ranked and selected features on the preceding quarter, then refitted on all available history before scoring the next quarter. For example, the first run trained through September 2022, selected on October–December and scored January–March 2023. Each scoring quarter stayed separate from its own ranking and selection.

| Quarter scored | Inputs when flags allowed | RMSE | Inputs when flags excluded | RMSE |
|---|---:|---:|---:|---:|
| 2023Q1 | 5 | 82.6822 | 5 | 82.6822 |
| 2023Q2 | 15 | 19.5862 | 10 | 20.1881 |
| 2023Q3 | 14 | 12.1327 | 15 | 11.9416 |
| 2023Q4 | 22 | 21.6211 | 15 | 22.1001 |

For Q1, both searches chose station identity, three demand lags and a weekly average. That five-input list differs from the five chosen during the 2024 schedule-free search. Later selections changed across quarters. This supports checking stability, but it does not prove winter caused the differences. The training history also grew, and the candidate features came from the existing pipeline. A future winter would provide a stronger check.

## Reproducibility

- **Data and split.** The pipeline preserved all 64,605 substation, timestamp and target records. It trained on 51,840 rows through 2023, selected features on January–March 2024 and evaluated the locked subset on April–June 2024.
- **Model.** The baseline estimator was `HistGradientBoostingRegressor`. Issues #3 and #4 trained on `log1p` consumption and applied `expm1` before scoring. Training rows alone supplied the correlations in the [column audit](../../results/selected_features.csv).
- **Versions.** An initial run with scikit-learn 1.8.0 and pandas 2.2.3 changed the upstream selection. Using the [pinned versions](../../requirements.txt) reproduced all 30 rows in the Issue #3 results.
- **Timing checks.** Rebuilding the hourly grid matched 839,865 lag, rolling and sensor values. Changing the target and two sensor readings from April 1, 2024 at 10 a.m. onward left all selected inputs through that hour unchanged.

Run `python src/feature_selection.py` from the repository root with Python 3.12 and the pinned packages. The [implementation](../../src/feature_selection.py) also worked as a module in a local notebook-style test. Both runs produced identical CSVs.

For Issue #5, use the returned feature names in order. The timestamp and target are retained for alignment and scoring. Fit any required imputation on training data alone.

```python
from src.feature_selection import load_selected_data
from src.baseline import split_data

df, features = load_selected_data()
train, validation, test = split_data(df)
```

<details>
<summary>Reproduce the substation, schedule and sensor checks</summary>

Run this block from the repository root using the pinned dependencies and the saved trial CSV. It reads the two original validation feature lists and leaves both result files untouched. All differences use unrounded scores.

```python
import numpy as np
import pandas as pd
from src import feature_selection as fs

raw = fs.integrate_data()
history = raw.loc[raw.timestamp_local < "2024-04-01"].copy()
train, val, unused = fs.split_data(fs.transform(fs.clean_data(history)))
assert unused.empty and (len(train), len(val)) == (51840, 6486)
trials = pd.read_csv("results/feature_selection.csv")
v = trials.loc[trials.split == "validation"].set_index("subset")
full = v.at["no_meter_holiday", "features"].split("|")
small = v.at["top_10", "features"].split("|")
reduced = [c for c in full if c not in fs.CHALLENGE]
assert (len(full), len(small), len(reduced)) == (21, 10, 19)

# Fit once per input list, then score the same predictions by station.
def errors(cols):
    model = fs.fit(train, cols)
    pred = np.expm1(model.predict(fs.prepare_features(val, cols)))
    return (val[fs.TARGET] - pred) ** 2

sq = pd.DataFrame({"selected_21": errors(full), "top_10": errors(small),
                   "without_flags_19": errors(reduced)})
assert np.isfinite(sq.to_numpy()).all()
group = sq.groupby(val.substation)
scores = np.sqrt(group.mean())
scores.loc["All"] = np.sqrt(sq.mean())
scores["rows"] = [*group.size(), len(val)]
scores["delta_21_minus_10"] = scores.selected_21 - scores.top_10
scores["delta_19_minus_21"] = scores.without_flags_19 - scores.selected_21
np.testing.assert_allclose(scores.loc["All", ["selected_21", "top_10"]],
                           v.loc[["no_meter_holiday", "top_10"], "rmse"])
print(scores.round(4).to_string())

# Compare training variance with the original validation permutation scores.
audit = pd.read_csv("results/selected_features.csv").set_index("feature")
sensors = train[fs.SENSOR_FEATURES].var().sort_values(ascending=False)
comparison = sensors.rename("training_variance").to_frame()
comparison["permutation_delta_rmse"] = audit.loc[sensors.index, "permutation_delta_rmse"]
print(comparison.round(4).to_string())
print("Additional inputs", [c for c in full if c not in small])
print("Event flags shared by both lists", sorted(set(fs.CHALLENGE) & set(small) & set(full)))
```

</details>

<details>
<summary>Reproduce the schedule-free search, event errors and rolling validation</summary>

Run the following block from the cloned repository root with the pinned dependencies. It calls the existing selection procedure, temporarily limiting the eligible columns for the schedule-free runs. It prints results without modifying the saved CSVs. Only the coverage check uses the official test flags. The remaining calculations stop before April 2024.

```python
import numpy as np
import pandas as pd
from unittest.mock import patch
from threadpoolctl import threadpool_limits
from src import feature_selection as fs
from src.cleaning import fit_cleaner, transform_data

def flags(df):
    assert df[fs.CHALLENGE].isin([0, 1]).all().all()
    return df[fs.CHALLENGE].eq(1).any(axis=1)

def partition(raw, split, end):
    data = raw[raw.timestamp_local < end].copy()
    state = fit_cleaner(data[data.timestamp_local < split])
    frame = fs.transform(transform_data(data, state))
    return frame[frame.timestamp_local < split], frame[frame.timestamp_local >= split]

def choose(train, valid, allow):
    omit = [] if allow else fs.CHALLENGE
    pool = [x for x in fs.ELIGIBLE if x not in omit]
    # Limit eligibility for this search only. Run in a single notebook thread.
    with patch.object(fs, "ELIGIBLE", pool):
        winner, trials, _ = fs.select(train.drop(columns=omit), valid.drop(columns=omit))
    assert all(set(t["columns"]) <= set(pool) for t in trials)
    return winner, trials

def errors(train, frame, cols):
    pred = np.expm1(fs.fit(train, cols).predict(fs.prepare_features(frame, cols)))
    return (frame[fs.TARGET] - pred)**2

def summarize(label, frame, se):
    event = frame.challenge_flag.eq(1)
    adjacent = flags(frame) & ~event
    for name, mask in [("event", event), ("adjacent_only", adjacent),
                       ("neither", ~flags(frame)), ("either", flags(frame)),
                       ("all", frame.index.isin(frame.index))]:
        if mask.sum():
            print(label, name, mask.sum(), round(np.sqrt(se[mask].mean()), 4))

def review():
    raw = fs.integrate_data()
    # Count flags in the official test partition. No new test predictions.
    for frame in fs.split_data(raw):
        print("coverage", len(frame), int(flags(frame).sum()), int(frame.challenge_flag.sum()))
    history = raw[raw.timestamp_local < "2024-04-01"].copy()
    train, valid = partition(history, "2024-01-01", "2024-04-01")
    trial = pd.read_csv("results/feature_selection.csv")
    selected = trial[(trial.split == "validation") & trial.selected].iloc[0]
    locked = selected.features.split("|")
    adjusted, trials = choose(train, valid, False)
    for t in trials:
        print("no_schedule", t["subset"], len(t["columns"]), round(t["rmse"], 6))
    print("fallback", adjusted)
    for tag, cols in [("locked", locked), ("drop_two", [x for x in locked if x not in fs.CHALLENGE]),
                      ("fallback", adjusted["columns"])]:
        se = errors(train, valid, cols)
        if tag == "locked":
            np.testing.assert_allclose(np.sqrt(se.mean()), selected.rmse)
        summarize("2024Q1 "+tag, valid, se)
    for q in pd.period_range("2023Q1", "2023Q4", freq="Q"):
        # Rank and select on the preceding quarter. Refit before scoring q.
        inner, tune = partition(history, (q-1).start_time, q.start_time)
        past, hold = partition(history, q.start_time, (q+1).start_time)
        assert inner.timestamp_local.max() < tune.timestamp_local.min()
        assert tune.timestamp_local.max() < hold.timestamp_local.min()
        summarize(str(q)+" fixed21", hold, errors(past, hold, locked))
        for allow in [True, False]:
            chosen, _ = choose(inner, tune, allow)
            cols = chosen["columns"]
            print("fold", q, allow, chosen["subset"], len(cols), "|".join(cols))
            summarize(str(q)+" flags_allowed="+str(allow), hold, errors(past, hold, cols))

with threadpool_limits(limits=1):
    review()
```

</details>

## Conversation record

The [feature selection prompt](#feature-selection-prompt) is a summary ChatGPT drafted from the course instructions, [Issue #4](https://github.com/Code-Reaper7/COMP333-Energy-Forecasting/issues/4) and several messages from Bashar. Bashar agreed to proceed with feature selection and asked ChatGPT for progress updates.

**Original project requirement**

> After each data preparation step, report the baseline score, the new score, and the difference. For RMSE, lower is better, so a negative difference is an improvement.

**ChatGPT’s initial recommendation**

> For feature selection, I recommend starting with Issue #3’s retained inputs, excluding same-hour observations, and testing a version without event flags in case the schedule is unavailable. I’ll compare the two holiday flags, rank predictors by how much shuffling them hurts validation RMSE, and test smaller subsets. I’ll lock the selection before scoring it on the test set.

<details>
<summary>GitHub Issue #4 · objective and tasks</summary>

> ## Objective
> Identify the most relevant features for predicting hourly electricity consumption and measure the impact of feature selection on model performance.
>
> ## Tasks
> - [ ] Analyze all available features in the transformed dataset.
> - [ ] Perform correlation analysis between numerical features and the target variable.
> - [ ] Identify redundant, irrelevant and highly correlated features.
> - [ ] Evaluate feature importance using appropriate regression techniques.
> - [ ] Identify and exclude features that introduce target leakage.
> - [ ] Compare model performance using different feature subsets.
> - [ ] Select the final set of features based on validation performance and relevance.
> - [ ] Retrain the baseline regression model using the selected features.
> - [ ] Calculate the new RMSE and its difference from the baseline.
> - [ ] Compare recommendations from ChatGPT and Gemini.
> - [ ] Document human validation, corrections and decisions.

</details>

<details>
<summary>Technical follow-up prompt and response</summary>

> Given our transformed dataset, what feature selection techniques would you recommend for predicting hourly electricity consumption? Explain how to identify redundant features, prevent target leakage and evaluate different feature subsets using validation RMSE while maintaining the original baseline model and chronological split.

*ChatGPT suggested this question, and Bashar chose it for a review of the completed experiment.*

**ChatGPT’s response**

> For the technical review, I’d keep the baseline estimator and chronological split fixed. Exclude measurements unavailable at forecast time, then use training correlations to flag possible duplicates. Test each holiday flag separately because they disagree on 216 training rows. Use permutation importance to propose smaller subsets and compare them on validation RMSE in the original units. Your 21-feature choice follows the stated rule: it beat the 10-feature alternative by 0.0628 on validation. Keep the test set out of that decision.

</details>

<details>
<summary>Follow-up question and student response</summary>

> Optional for the human-review section. The 21-input model scored 18.3565 on validation. The 10-input model scored 18.4193. Which trade-off do you personally support? I’ll keep the measured results unchanged.
>
> I’d keep 21 because our priority is the lowest validation RMSE.

</details>

<details>
<summary>Follow-up on station B and review of the three decisions · December 17</summary>

**Bashar’s earlier response about station B**

> Even though 10 inputs performed better at station B, I think the overall RMSE is more important for our project.

**Analysis submitted for review**

> **1. Is a 0.34% improvement really worth maintaining 11 additional features?**
>
> Personally, I don't think a 0.34% improvement is significant enough to justify 11 additional features in every situation. However, since our project's main objective is to minimize overall RMSE across all three substations and the additional features are already available in our dataset, I would still keep the 21 features. If we were deploying this model in a real-world environment, I would lean towards the 10-feature model because of its simplicity and lower maintenance requirements.
>
> **2. Would you still select 21 features if the event schedules were unavailable?**
>
> No. Removing the two event flags increased our validation RMSE from 18.3565 to 21.7628, which shows how much the model relies on that information. However, using information that wouldn't be available at prediction time would give us unrealistic results. I would rerun the feature selection process without the event flags and determine which remaining combination performs best.
>
> **3. What recommendation from ChatGPT or Gemini would you reject, and why?**
>
> I would reject Gemini's recommendation to select sensors based on their variance. Just because a feature varies more doesn't necessarily mean it's more useful for predicting electricity consumption. For example, a sensor could fluctuate significantly throughout the day while having very little relationship with energy consumption. I would prefer using permutation importance and comparing validation RMSE to determine whether a feature actually improves the model. However, I would keep Gemini's suggestion of testing across multiple seasons since it addresses a genuine limitation in our validation approach.

**Review request**

> I want to strengthen the human judgment section of Issue #4. Below is my analysis of the three questions. Please evaluate my reasoning critically, verify it against our experimental results, and point out any weaknesses or inconsistencies. Integrate the valid conclusions into the human judgment section using a natural university student tone. Clearly distinguish my decisions from AI-assisted suggestions, preserve the existing results, and update the ZIP and Git bundle accordingly. Do not push anything to GitHub yet.

**ChatGPT’s review, summarized**

The 0.34% figure describes the validation comparison with 10 features. The test improvement over Issue #3 was 0.44%. Lower maintenance costs are plausible but unmeasured. Both subsets need the event schedule. A new search without it would be a separate experiment. The sensor rankings support questioning raw variance, and the quarterly comparison supports checking seasonal stability. The detailed checks appear above.

</details>

<details>
<summary>Follow-up on forecast timing, event coverage and winter selection · December 17</summary>

**Bashar’s analysis submitted for review**

> **1. Event schedule availability**
>
> My main concern is whether we actually have access to the event schedules an hour before making our predictions. Just because the information is in our dataset doesn't mean it was available beforehand. Without the event flags, our best model had an RMSE of 21.2620 compared to 18.3565. Personally, I'd rather accept a higher RMSE than rely on information we might not have access to.
>
> **2. Absence of events in the test set**
>
> What stood out to me was that none of the 6,279 test observations had an active event flag. This raises a question about how reliable our model would be during an actual event. I think it would be worth testing it on another period that includes events and comparing the errors during and outside those events.
>
> **3. Potential validation overfitting**
>
> Since we used January to March for both feature ranking and selection, we might have unintentionally favoured features that work better during winter. This is especially relevant in Quebec, where electricity consumption varies considerably between seasons. Seeing that both models won two quarters each makes me question whether we would have selected the same features during another season. I'd use rolling cross-validation to look into this further.

**ChatGPT’s assessment**

The two schedule-free scores answer different questions. The new search reproduced 21.2620, while removing just two columns produced 21.7628. The flags identify event periods but carry no publication times. The April–June test provides no event cases. The [follow-up checks](#follow-up-checks-on-the-three-concerns) separate event periods and repeat the selection in earlier quarters. These checks cannot establish performance in a future winter.

</details>
