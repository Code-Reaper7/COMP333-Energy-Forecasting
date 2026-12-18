# Issue #4 · Gemini review and seasonal validation

**COMP 333 · Bashar Eid · Google Gemini, Auto mode · December 16, 2026**

Gemini reviewed the [ChatGPT feature selection plan](../chatgpt/feature_selection.md) after the 21 inputs had been selected. The signed-out web app did not disclose a specific model version. Gemini received the method and feature descriptions without any data rows or scores.

## What changed after the critique?

Both models recommended excluding weather observations from the hour being predicted. Gemini also raised a concern about ranking and comparing subsets on the same winter validation period. That can make the winning validation score optimistic. January–March 2024 had already informed the choice, so it could no longer serve as an independent check.

The response led to an additional experiment using four earlier quarters. The original test result and the selected inputs stayed fixed.

## Comparing the two approaches

For each quarter of 2023, the model trained on all earlier observations beginning in 2022 and predicted the next quarter one hour at a time. Both versions used the same regression model and inverse log transform. Each forecast could use readings that had arrived by then.

- **Selected model, 21 inputs.** Keep the calendar holiday flag, all eight previous-hour sensors, and the remaining selected calendar, event, station and consumption features.
- **Gemini alternative, 15 inputs.** Drop day of month and the weekend indicator. Keep the calendar holiday flag and the four sensors with the highest variance in that fold’s training data. Gemini left the flag source and number of sensors unspecified. ChatGPT chose these details to make the comparison reproducible.

| Quarter scored | Training rows | Scored rows | Selected RMSE | Gemini alternative RMSE |
|---|---:|---:|---:|---:|
| 2023 Q1 | 26,277 | 6,420 | **68.4845** | 69.0076 |
| 2023 Q2 | 32,697 | 6,279 | 19.3093 | **18.9531** |
| 2023 Q3 | 38,976 | 6,348 | **11.8178** | 11.9476 |
| 2023 Q4 | 45,324 | 6,516 | 21.7289 | **21.5018** |
| Mean across quarters | | | **30.3351** | 30.3525 |

**Each version won two quarters.** The unweighted mean RMSE differed by just 0.0174. Gemini helped identify the seasonal limitation, but the comparison provided little evidence that one version consistently predicts better.

Solar radiance, the number of connected smart thermostats, relative humidity and outdoor temperature ranked highest in all four folds. Raw variance depends on the measurement units, which limits its value as a general measure of importance. The 21-input list also came from a later validation period. This retrospective check measures sensitivity to the period chosen. The Gemini alternative was never scored on the official test set.

To repeat the check from the repository root, use the [project dependencies](../../requirements.txt) and run the following command.

```bash
python -c "from src.feature_selection import check_seasons; check_seasons()"
```

## Appendix · Gemini interaction

<details>
<summary>Prompt sent to Gemini</summary>

> For a university regression project, critique this feature selection plan in under 180 words. Give one concrete alternative subset from the listed features or a robustness check and explain how to validate it. Do not invent scores or write code. State your model/version if known, otherwise say unknown.
>
> Predict next-hour electricity consumption at three substations using a rolling forecast. Previous readings are available by the next forecast. Use HistGradientBoostingRegressor, log1p target, inverse-transform predictions and minimize original-scale RMSE. Chronological split: train through 2023, validate Jan-Mar 2024, test Apr-Jun 2024. Freeze choices before test. The upstream model uses station, hour, month, day, weekday, weekend, two different holiday flags, same-hour observed weather (temperature, humidity, wind, dew point), 1/24/168-hour consumption lags, prior 168-hour mean, two advance event schedule flags and eight prior-hour building sensors. Our plan drops same-hour observations, checks training correlations, ranks inputs by five validation permutations and compares smaller subsets, including dropping each holiday flag separately, on validation only. What leakage or redundancy risks matter most?

</details>

<details>
<summary>Gemini response · original text with formatting normalized</summary>

> Model/version: Gemini (specific version unknown).
>
> Critique & Key Risks
> Dropping same-hour observed weather prevents target-time leakage. However, two major risks remain:
>
> Validation overfitting: Repeatedly tuning subsets via validation permutation importance and picking the best subset on Jan–Mar 2024 leaks validation information into feature selection and shifts importance away from collinear lags/rolling means.
>
> Seasonal mismatch & redundancy: Jan–Mar (winter) lacks cooling-season dynamics tested in Apr–Jun, making holiday flags or weather sensitivities unstable. Furthermore, weekend is redundant with weekday, and dew point strongly correlates with temperature/humidity.
>
> Alternative Subset & Validation
>
> Subset: Keep station, hour, weekday, month, lags (1h, 24h, 168h), 168h mean, one primary holiday flag, advance event flags, and top-variance prior-hour sensors (dropping weekend, day, and redundant holiday/weather proxies).
>
> Validation: Use rolling-origin cross-validation (expanding window across multiple quarters/years within the 2023 training set) to select features based on mean inverse-transformed RMSE, reserving Jan–Mar 2024 strictly as a single holdout check before freezing for the test set.

</details>
