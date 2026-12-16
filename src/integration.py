from pathlib import Path
import pandas as pd


def integrate_data(data_dir="data"):
    data_dir = Path(data_dir)

    # Load datasets
    e = pd.read_csv(data_dir / "electricity_consumption.csv")
    w = pd.read_csv(data_dir / "montreal_weather_2022_2024.csv")
    c = pd.read_csv(data_dir / "quebec_calendar_2022_2024.csv")
    h = pd.read_csv(data_dir / "quebec_holidays_2022_2024.csv")

    # Standardize timestamps and dates
    e["timestamp_local"] = pd.to_datetime(e["timestamp_local"])
    w["Date/Time (LST)"] = pd.to_datetime(w["Date/Time (LST)"])

    for df in (e, c, h):
        df["date"] = pd.to_datetime(df["date"])

    # Validate join keys
    for df, keys in [
        (e, ["substation", "timestamp_local"]),
        (w, ["Date/Time (LST)"]),
        (c, ["date"]),
        (h, ["date"])
    ]:
        assert not df[keys].isna().any().any()
        assert not df.duplicated(keys).any()

    # Convert local time to local standard time
    t = e["timestamp_local"]

    lst = (
        t.dt.tz_localize(
            "America/Toronto",
            ambiguous="NaT",
            nonexistent="NaT"
        )
        .dt.tz_convert("Etc/GMT+5")
        .dt.tz_localize(None)
    )

    # Validate timestamp alignment using training data
    temp = w.set_index("Date/Time (LST)")["Temp (°C)"]

    mask = (
        (t != lst)
        & lst.notna()
        & (t < "2024-01-01")
    )

    errors = pd.DataFrame({
        "clock": (
            e["average_outside_temperature"] - t.map(temp)
        ).abs(),
        "standard": (
            e["average_outside_temperature"] - lst.map(temp)
        ).abs()
    }).loc[mask].dropna()

    print("DST alignment diagnostic:")
    print(errors.mean().round(4))

    e["_weather_key"] = lst

    # Select and rename weather columns
    w = w[[
        "Date/Time (LST)",
        "Temp (°C)",
        "Rel Hum (%)",
        "Wind Spd (km/h)",
        "Precip. Amount (mm)",
        "Dew Point Temp (°C)"
    ]].copy()

    w.columns = [
        "_weather_key",
        "weather_temp",
        "weather_humidity",
        "weather_wind_speed",
        "weather_precipitation",
        "weather_dew_point"
    ]

    # Select and rename calendar columns
    c = c[[
        "date", "year", "day_of_week",
        "is_weekend", "is_holiday", "holiday_name"
    ]].rename(columns={
        "year": "calendar_year",
        "day_of_week": "calendar_day_of_week",
        "is_weekend": "calendar_is_weekend",
        "is_holiday": "calendar_is_holiday",
        "holiday_name": "calendar_holiday_name"
    })

    # Select and rename holiday columns
    h = h[[
        "date", "holiday_name", "local_name"
    ]].rename(columns={
        "holiday_name": "official_holiday_name",
        "local_name": "official_local_name"
    })

    # Integrate datasets
    result = (
        e.merge(
            w, on="_weather_key", how="left",
            validate="many_to_one",
            indicator="_weather_match"
        )
        .merge(
            c, on="date", how="left",
            validate="many_to_one",
            indicator="_calendar_match"
        )
        .merge(
            h, on="date", how="left",
            validate="many_to_one",
            indicator="_holiday_match"
        )
    )

    # Verify data integrity
    assert len(result) == len(e)

    assert not result.duplicated(
        ["substation", "timestamp_local"]
    ).any()

    assert result["total_energy_consumed"].equals(
        e["total_energy_consumed"]
    )

    for name in ["weather", "calendar", "holiday"]:
        print(
            f"{name} matched:",
            (result[f"_{name}_match"] == "both").sum()
        )

    print("Ambiguous weather keys:", lst.isna().sum())

    print(
        "Missing weather temperature:",
        result["weather_temp"].isna().sum()
    )

    print(
        "Holiday conflicts:",
        (
            result["is_holiday"].astype(int)
            != result["calendar_is_holiday"]
        ).sum()
    )

    result = result.drop(columns=[
        "_weather_key",
        "_weather_match",
        "_calendar_match",
        "_holiday_match"
    ])

    print("Integrated dataset:", result.shape)

    return result


if __name__ == "__main__":
    integrate_data()