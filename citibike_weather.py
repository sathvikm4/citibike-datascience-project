"""Reproduce the 2024–2025 NYC Citi Bike weather study."""
import argparse
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from http.client import HTTPException
import json
from os import getpid
from pathlib import Path
import re
import shutil
from time import sleep
from urllib.parse import urlencode
from urllib.request import Request, urlopen
import xml.etree.ElementTree as ET
from zipfile import ZipFile

import numpy as np
import pandas as pd
from pandas.tseries.holiday import USFederalHolidayCalendar

START, END = "2024-01-01", "2026-01-01"
ZONE = "America/New_York"
BUCKET = "https://s3.amazonaws.com/tripdata/"
WEATHER = ["temperature_2m", "relative_humidity_2m", "precipitation", "rain", "snowfall", "wind_speed_10m"]
TARGETS = ["total", "member", "casual"]


def download(url, path):
    if path.exists():
        return path
    print(f"Fetching {path.name}", flush=True)
    partial = path.with_suffix(path.suffix + ".part")
    archive = path.suffix == ".zip"
    failures = 0
    while True:
        size = partial.stat().st_size if partial.exists() else 0
        headers = {}
        if archive and (size or failures):
            headers["Range"] = f"bytes={size}-{size + 32 * 1024 * 1024 - 1}"
        try:
            with urlopen(Request(url, headers=headers), timeout=90) as source:
                if source.status == 206:
                    match = re.fullmatch(r"bytes (\d+)-(\d+)/(\d+)", source.headers["Content-Range"])
                    if not match or int(match[1]) != size:
                        raise OSError(f"Unexpected byte range for {path.name}")
                    expected, total = int(match[2]) + 1, int(match[3])
                    mode = "ab"
                else:
                    total = expected = int(source.headers.get("Content-Length", 0))
                    mode = "wb"
                with partial.open(mode) as target:
                    shutil.copyfileobj(source, target, length=1024 * 1024)
            received = partial.stat().st_size
            if expected and received != expected:
                raise OSError(f"Incomplete download for {path.name}")
            if not total or received == total:
                partial.replace(path)
                return path
            failures = 0
        except (OSError, HTTPException):
            failures += 1
            if failures == 4:
                raise
            sleep(2 ** (failures - 1))


def archive_keys(month, cache=None):
    prefix = month.strftime("%Y%m")
    canonical = f"{prefix}-citibike-tripdata.zip"
    if cache is not None and (cache / canonical).is_file():
        return [canonical]
    query = urlencode({"list-type": 2, "prefix": prefix})
    with urlopen(BUCKET + "?" + query, timeout=60) as response:
        listing = ET.fromstring(response.read())
    keys = [element.text for element in listing.findall(".//{*}Key")
            if element.text.lower().endswith(".zip") and "tripdata" in element.text.lower()]
    if not keys:
        raise RuntimeError(f"No official NYC archive found for {month}")
    return keys


def trip_chunks(path):
    with ZipFile(path) as archive:
        files = [file for file in archive.namelist() if file.lower().endswith(".csv")
                 and "__MACOSX" not in file and not Path(file).name.startswith("._")]
        if not files:
            raise ValueError(f"{path.name} has no trip CSVs")
        for file in files:
            with archive.open(file) as stream:
                yield from pd.read_csv(stream, usecols=["ride_id", "started_at", "member_casual"],
                                       dtype="string", chunksize=300_000)


def boundary_records(cache, month, keys):
    destination = cache / f"{month}-boundary.csv"
    if destination.exists():
        return destination
    parts = []
    lo, hi = month.start_time, (month + 1).start_time
    for key in keys:
        for chunk in trip_chunks(download(BUCKET + key, cache / key)):
            # Modern trip files use ISO local timestamps. Parse only the retained rows.
            time = chunk.started_at
            interior = time.ge(str((lo + pd.Timedelta(days=7)).date())) & time.lt(
                str((hi - pd.Timedelta(days=7)).date()))
            retained = chunk.loc[~interior.fillna(False)].copy()
            retained["hour"] = pd.to_datetime(retained.pop("started_at"),
                                              format="mixed", errors="coerce").dt.floor("h")
            retained = retained.dropna(subset=["ride_id", "hour"])
            parts.append(retained.loc[retained.member_casual.isin(TARGETS[1:])])
    frame = pd.concat(parts, ignore_index=True).drop_duplicates(["ride_id", "hour"])
    staging = destination.with_suffix(f".{getpid()}.part")
    frame.to_csv(staging, index=False)
    staging.replace(destination)
    return destination


def add_boundary_trips(counts, records, cache, archives, out, end):
    spans = []
    for archive_month, path in records.items():
        frame = pd.read_csv(path, dtype={"ride_id": "string"}, parse_dates=["hour"])
        shifted = frame.loc[frame.hour.dt.to_period("M").ne(archive_month)].copy()
        shifted["archive_month"] = str(archive_month)
        spans.append(shifted)
    spills = pd.concat(spans, ignore_index=True)
    spills = spills.loc[(spills.hour >= START) & (spills.hour < end)].copy()
    spills["start_month"] = spills.hour.dt.to_period("M")
    additions = []
    spill_report = []
    for month, sample in spills.groupby("start_month"):
        lo, hi = month.start_time, (month + 1).start_time
        interior = sample.hour.ge(lo + pd.Timedelta(days=7)) & sample.hour.lt(hi - pd.Timedelta(days=7))
        native = pd.read_csv(records[month], dtype={"ride_id": "string"}, parse_dates=["hour"])
        same_month = native.loc[native.hour.dt.to_period("M").eq(month)]
        matches = same_month.loc[same_month.ride_id.isin(sample.ride_id)]
        if interior.any():
            # Check unusually late filings against all records in their start month.
            wanted = sample.loc[interior, "ride_id"]
            extra = []
            for key in archives[month]:
                for chunk in trip_chunks(download(BUCKET + key, cache / key)):
                    matching = chunk.loc[chunk.ride_id.isin(wanted) &
                                         chunk.member_casual.isin(TARGETS[1:])].copy()
                    matching["hour"] = pd.to_datetime(matching.pop("started_at"),
                                                      format="mixed", errors="coerce").dt.floor("h")
                    extra.append(matching.loc[matching.hour.dt.to_period("M").eq(month)])
            matches = pd.concat([matches, *extra], ignore_index=True)
        if pd.concat([sample, matches]).groupby("ride_id").hour.nunique().gt(1).any():
            raise ValueError(f"Conflicting start hours for the same spill ride ID in {month}")
        fresh = sample.drop_duplicates("ride_id")
        fresh = fresh.loc[~fresh.ride_id.isin(matches.ride_id)]
        additions.append(fresh)
        spill_report.append({"start_month": str(month), "spill_rows": len(sample), "added": len(fresh)})
    pd.DataFrame(spill_report, columns=["start_month", "spill_rows", "added"]).to_csv(
        out / "boundary_audit.csv", index=False)
    if not additions:
        return counts
    extra = pd.concat(additions).groupby(["hour", "member_casual"]).size()
    return counts.add(extra.unstack().reindex(columns=TARGETS[1:]), fill_value=0).astype(int)


def monthly_counts(cache, month):
    result = cache / f"{month}-counts.csv"
    audit_path = cache / f"{month}-audit.json"
    if result.exists() and audit_path.exists():
        return pd.read_csv(result, parse_dates=["hour"]), json.loads(audit_path.read_text())
    keys = archive_keys(month, cache)
    counts, audit, seen = Counter(), Counter(), set()
    for key in keys:
        for chunk in trip_chunks(download(BUCKET + key, cache / key)):
            audit["raw_rows"] += len(chunk)
            time = pd.to_datetime(chunk.started_at, errors="coerce", format="mixed")
            valid = time.notna() & chunk.ride_id.notna() & chunk.member_casual.isin(TARGETS[1:])
            in_month = time.dt.to_period("M").eq(month)
            audit["invalid"] += int((~valid).sum())
            audit["outside_archive_month"] += int((valid & ~in_month).sum())
            eligible = chunk.loc[valid & in_month].copy()
            eligible["hour"] = time.loc[eligible.index].dt.floor("h")
            unique = eligible.drop_duplicates("ride_id")
            fresh = unique.loc[~unique.ride_id.map(seen.__contains__).astype(bool)]
            seen.update(fresh.ride_id)
            audit["duplicate_ids"] += len(eligible) - len(fresh)
            for group, size in fresh.groupby(["hour", "member_casual"]).size().items():
                counts[group] += int(size)
    frame = pd.DataFrame([(hour, rider, size) for (hour, rider), size in counts.items()],
                         columns=["hour", "rider", "count"])
    expected = pd.date_range(month.start_time, (month + 1).start_time, freq="h",
                             inclusive="left", tz=ZONE).tz_localize(None).unique()
    if frame.empty or len(expected.difference(frame.hour)) > 0:
        raise ValueError(f"{month} has missing systemwide trip hours. Inspect source coverage.")
    destination = result.with_suffix(f".{getpid()}.part")
    frame.to_csv(destination, index=False)
    destination.replace(result)
    audit["kept_rows"] = sum(counts.values())
    metadata = {"month": str(month), "archives": keys, **dict(audit)}
    audit_staging = audit_path.with_suffix(f".{getpid()}.part")
    audit_staging.write_text(json.dumps(metadata, indent=2))
    audit_staging.replace(audit_path)
    return frame, metadata


def prepare(cache, out, workers=2, end=END):
    weather_url = "https://archive-api.open-meteo.com/v1/archive?" + urlencode({
        "latitude": 40.7829, "longitude": -73.9654, "start_date": START, "end_date": END,
        "hourly": ",".join(WEATHER), "timezone": "UTC", "models": "era5"})
    payload = json.loads(download(weather_url, cache / "open_meteo_era5.json").read_text())
    wx = pd.DataFrame(payload["hourly"])
    utc = pd.to_datetime(wx.pop("time"), utc=True)
    if not utc.diff().iloc[1:].eq(pd.Timedelta(hours=1)).all():
        raise ValueError("Open-Meteo timestamps are not consecutive UTC hours")
    # Accumulated weather variables are reported at the end of each interval.
    accumulated = ["precipitation", "rain", "snowfall"]
    wx[accumulated] = wx[accumulated].shift(-1)
    wx["hour"] = utc.dt.tz_convert(ZONE).dt.tz_localize(None)
    wx = wx.loc[(wx.hour >= START) & (wx.hour < end)]
    expected = pd.date_range(START, end, freq="h", inclusive="left", tz=ZONE)
    expected_local = expected.tz_localize(None).unique()
    if (len(wx) != len(expected) or not pd.Index(wx.hour.unique()).equals(expected_local) or
            wx[WEATHER].isna().any().any()):
        raise ValueError("Unexpected weather coverage or missing weather values")
    aggregation = {col: "mean" for col in WEATHER}
    aggregation.update(precipitation="sum", rain="sum", snowfall="sum")
    lookahead = pd.Period(end, freq="M")
    months = pd.period_range(START, lookahead - 1, freq="M")
    with ThreadPoolExecutor(max_workers=workers) as pool:
        chunks, audits = zip(*pool.map(lambda month: monthly_counts(cache, month), months))
        audit_path = cache / f"{lookahead}-audit.json"
        next_keys = (json.loads(audit_path.read_text())["archives"] if audit_path.exists()
                     else archive_keys(lookahead, cache))
        keys = [audit["archives"] for audit in audits] + [next_keys]
        window = [*months, lookahead]
        records = dict(zip(window, pool.map(lambda pair: boundary_records(cache, *pair),
                                            zip(window, keys))))
    trip = pd.concat(chunks).pivot(index="hour", columns="rider", values="count").fillna(0)
    trip = trip.reindex(columns=TARGETS[1:], fill_value=0).astype(int)
    trip = add_boundary_trips(trip, records, cache, dict(zip(window, keys)), out, end)
    hourly = wx.groupby("hour").agg(aggregation).join(trip, how="outer", validate="one_to_one")
    if hourly.isna().any().any():
        raise ValueError("Weather and trip hours did not match")
    hourly["total"] = hourly.member + hourly.casual
    daily_weather = wx.groupby(wx.hour.dt.normalize()).agg(aggregation)
    daily = daily_weather.join(hourly.groupby(hourly.index.normalize())[TARGETS].sum(),
                              validate="one_to_one")
    if len(daily) != len(pd.date_range(START, end, inclusive="left")):
        raise ValueError("Daily series does not cover the expected local dates")
    pd.DataFrame(audits).to_csv(out / "trip_audit.csv", index=False)
    (out / "weather_units.json").write_text(json.dumps(payload["hourly_units"], indent=2))
    return {"daily": daily, "hourly": hourly}


def noaa_check(daily, cache, out):
    url = "https://www.ncei.noaa.gov/pub/data/ghcn/daily/by_station/USW00094728.csv.gz"
    columns = ["station", "date", "element", "value", "measurement_flag", "quality_flag",
               "source_flag", "observation_time"]
    noaa = pd.read_csv(download(url, cache / "USW00094728.csv.gz"), header=None, names=columns,
                       usecols=["date", "element", "value", "quality_flag"], dtype={"quality_flag": "string"})
    fields = ["TAVG", "TMIN", "TMAX", "PRCP", "SNOW"]
    noaa = noaa.loc[noaa.date.between(20240101, 20251231) & noaa.element.isin(fields) &
                    noaa.quality_flag.isna()]
    noaa = noaa.pivot(index="date", columns="element", values="value").reindex(columns=fields)
    noaa.index = pd.to_datetime(noaa.index.astype(str), format="%Y%m%d")
    pairs = {"precipitation": noaa.PRCP / 10, "snowfall": noaa.SNOW / 10}
    midpoint = (noaa.TMAX + noaa.TMIN) / 2
    pairs["temperature_2m"] = noaa.TAVG.fillna(midpoint) / 10
    rows = []
    for field, values in pairs.items():
        paired = pd.concat({"era5": daily[field], "noaa": values}, axis=1).dropna()
        rows.append(dict(field=field, unit={"precipitation": "mm", "snowfall": "cm",
                         "temperature_2m": "C"}[field], paired_days=len(paired),
                         correlation=paired.era5.corr(paired.noaa),
                         mean_difference=(paired.era5 - paired.noaa).mean(),
                         mae=(paired.era5 - paired.noaa).abs().mean()))
    pd.DataFrame(rows).to_csv(out / "noaa_comparison.csv", index=False)


def add_calendar(frame):
    data = frame.copy()
    index = data.index
    data["weekday"], data["month"], data["hour_of_day"] = index.dayofweek, index.month, index.hour
    data["season"] = ((index.month % 12) // 3).map(dict(enumerate(["DJF", "MAM", "JJA", "SON"])))
    holidays = USFederalHolidayCalendar().holidays(START, END)
    data["holiday"] = index.normalize().isin(holidays).astype(int)
    data["wet"] = data.rain.ge(1)
    return data


def metrics(y, predicted):
    from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
    return dict(mae=mean_absolute_error(y, predicted),
                rmse=np.sqrt(mean_squared_error(y, predicted)),
                r2=r2_score(y, predicted) if len(y) > 1 else np.nan)


def evaluate(data, scale):
    from sklearn.compose import ColumnTransformer
    from sklearn.ensemble import HistGradientBoostingRegressor, RandomForestRegressor
    from sklearn.inspection import permutation_importance
    from sklearn.linear_model import Ridge
    from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
    from sklearn.pipeline import make_pipeline
    from sklearn.preprocessing import OneHotEncoder, StandardScaler
    training = data.loc[data.index < "2025-01-01"]
    validation = data.loc[(data.index >= "2025-01-01") & (data.index < "2025-07-01")]
    test = data.loc[data.index >= "2025-07-01"]
    development = pd.concat([training, validation])
    categories = ["weekday", "month", "holiday"]
    baseline_keys = ["weekday", "season"]
    if scale == "hourly":
        categories.append("hour_of_day")
        baseline_keys.append("hour_of_day")
    scores, predictions, importance, native, tuning = [], [], [], [], []
    for target in TARGETS:
        def record(name, features, stage, rows, values, setting=""):
            values = np.maximum(0, np.asarray(values))
            scores.append(dict(scale=scale, rider=target, model=name, features=features,
                               split=stage, n=len(rows), setting=setting, **metrics(rows[target], values)))
            if stage == "test":
                predictions.append(pd.DataFrame({"scale": scale, "timestamp": rows.index,
                    "rider": target, "model": name, "features": features,
                    "actual": rows[target].to_numpy(), "predicted": values,
                    "season": rows.season.to_numpy(), "wet": rows.wet.to_numpy()}))
        for fit, holdout, stage in [(training, validation, "validation"), (development, test, "test")]:
            averages = fit.groupby(baseline_keys, as_index=False)[target].mean()
            baseline = holdout[baseline_keys].merge(averages, on=baseline_keys, how="left")
            record("Historical average", "calendar", stage, holdout,
                   baseline[target].fillna(fit[target].mean()))
        for mode, numeric in [("calendar", []), ("calendar+weather", WEATHER)]:
            columns = categories + numeric
            candidates = {
                "Ridge": [(f"alpha={v}", Ridge(alpha=v)) for v in (1, 30, 300)],
                "Random forest": [(f"leaf={v}", RandomForestRegressor(n_estimators=100,
                    min_samples_leaf=v, random_state=42, n_jobs=2)) for v in (3, 12)],
                "Gradient boosting": [(f"leaves={v}", HistGradientBoostingRegressor(
                    max_leaf_nodes=v, max_iter=150, early_stopping=False, random_state=42))
                    for v in (7, 15, 31)],
            }
            for name, choices in candidates.items():
                fitted = []
                for setting, estimator in choices:
                    transforms = [("calendar", OneHotEncoder(handle_unknown="ignore", sparse_output=False), categories)]
                    if numeric:
                        transforms.append(("weather", StandardScaler(), numeric))
                    model = make_pipeline(ColumnTransformer(transforms), estimator)
                    model.fit(training[columns], training[target])
                    values = model.predict(validation[columns]).clip(min=0)
                    loss = mean_absolute_error(validation[target], values)
                    tuning.append(dict(scale=scale, rider=target, model=name, features=mode,
                                       setting=setting, validation_mae=loss))
                    fitted.append((loss, setting, model, values))
                _, setting, model, values = min(fitted, key=lambda result: result[0])
                record(name, mode, "validation", validation, values, setting)
                model.fit(development[columns], development[target])
                record(name, mode, "test", test, model.predict(test[columns]), setting)
                if mode == "calendar+weather":
                    result = permutation_importance(model, test[columns], test[target],
                        scoring=lambda estimator, x, y: -mean_absolute_error(
                            y, estimator.predict(x).clip(min=0)), n_repeats=5, random_state=42)
                    for feature, mean, std in zip(columns, result.importances_mean, result.importances_std):
                        importance.append(dict(scale=scale, rider=target, model=name, feature=feature,
                                               mae_increase=mean, repeat_std=std))
                    estimator = model.steps[-1][1]
                    if name in ("Ridge", "Random forest"):
                        values = estimator.coef_ if name == "Ridge" else estimator.feature_importances_
                        for feature, value in zip(model.steps[0][1].get_feature_names_out(), values):
                            native.append(dict(scale=scale, rider=target, model=name, feature=feature,
                                               value=value))
    return (pd.DataFrame(scores), pd.concat(predictions, ignore_index=True), pd.DataFrame(importance),
            pd.DataFrame(native), pd.DataFrame(tuning))



def ride_period(hourly):
    hour = hourly.hour_of_day
    commute = hour.between(7, 10, inclusive="left") | hour.between(16, 19, inclusive="left")
    return pd.Series(np.select([hourly.weekday.ge(5), commute],
                               ["Weekend", "Weekday commute"], default="Other weekday"),
                     index=hourly.index, name="period")


def temperature_summary(daily):
    binned = pd.cut(daily.temperature_2m, np.arange(-30, 46, 5))
    return daily.groupby(binned, observed=True)[TARGETS].agg(["size", "mean"])


def exploratory_figures(data, out):
    import matplotlib.pyplot as plt

    plt.switch_backend("Agg")
    daily, hourly = data["daily"], data["hourly"]
    plt.rcParams.update({"figure.dpi": 130, "axes.spines.top": False, "axes.spines.right": False})
    blue, amber = "#146a83", "#c66b22"

    fig, ax = plt.subplots(figsize=(10, 3.1), layout="constrained")
    ax.plot(daily.index, daily.total, color=blue, alpha=.35, label="Daily")
    ax.plot(daily.index, daily.total.rolling(7).mean(), color=blue, label="7-day trailing mean")
    ax.set(ylabel="Trip starts", title="NYC Citi Bike daily trip starts")
    ax.legend(frameon=False)
    fig.savefig(out / "daily-rides.png")
    plt.close(fig)

    profile = hourly.groupby(["weekday", "hour_of_day"]).total.mean().unstack()
    fig, ax = plt.subplots(figsize=(9, 3.1), layout="constrained")
    chart = ax.imshow(profile, aspect="auto", cmap="YlGnBu")
    ax.set(yticks=range(7), yticklabels=["Mon", "Tue", "Wed", "Thu", "Fri", "Sat", "Sun"],
           xticks=range(0, 24, 2), xlabel="Local hour", title="Average trip starts by weekday and hour")
    fig.colorbar(chart, ax=ax, label="Trip starts")
    fig.savefig(out / "hourly-profile.png")
    plt.close(fig)
    hourly.groupby([ride_period(hourly), hourly.wet])[TARGETS].agg(["size", "mean"]).to_csv(
        out / "hourly_rain_by_period.csv")

    grouped = temperature_summary(daily)
    grouped.to_csv(out / "temperature_bins.csv")
    rain = daily.groupby(["season", "wet"])[TARGETS].agg(["size", "mean"])
    rain.to_csv(out / "daily_rain_by_season.csv")
    fig, axes = plt.subplots(1, 3, figsize=(12, 3.6), layout="constrained")
    for ax, rider in zip(axes[:2], TARGETS[1:]):
        summary = rain[rider]["mean"].unstack().reindex(
            index=[season for season in ["DJF", "MAM", "JJA", "SON"] if season in rain.index],
            columns=[False, True])
        summary.columns = ["<1 mm rain" if not wet else "≥1 mm rain" for wet in summary.columns]
        summary.plot.bar(ax=ax, color=[blue, amber], rot=0)
        ax.set(title=rider.capitalize(), xlabel="Season", ylabel="Mean daily starts")
        ax.legend(frameon=False, fontsize=8)
    for rider, color in zip(TARGETS[1:], (blue, amber)):
        subset = grouped[rider].loc[grouped[rider]["size"].ge(5)]
        axes[2].plot([i.mid for i in subset.index], subset["mean"], "o-", color=color, label=rider)
    axes[2].set(title="Temperature and ridership", xlabel="Mean daily temperature (°C)",
                ylabel="Mean daily starts")
    axes[2].legend(frameon=False)
    fig.savefig(out / "weather-and-riders.png")
    plt.close(fig)

def model_figures(scores, predictions, out):
    import matplotlib.pyplot as plt
    from matplotlib.ticker import MaxNLocator, StrMethodFormatter

    plt.switch_backend("Agg")
    plt.rcParams.update({"figure.dpi": 130, "axes.spines.top": False, "axes.spines.right": False})
    blue, amber = "#146a83", "#c66b22"
    test = scores.query("split == 'test'")
    comparison = (test.pivot(index=["scale", "rider", "model"], columns="features", values="mae")
                  .dropna().reset_index())
    comparison["mae_reduction_pct"] = 100 * (1 - comparison["calendar+weather"] / comparison.calendar)
    comparison.to_csv(out / "weather_comparison.csv", index=False)
    fig, axes = plt.subplots(1, 2, figsize=(11, 4), sharex=True, layout="constrained")
    for ax, (scale, table) in zip(axes, comparison.groupby("scale")):
        gains = table.pivot(index="model", columns="rider", values="mae_reduction_pct")[TARGETS]
        gains.plot.barh(ax=ax, color=["#4a649b", "#177f78", amber])
        ax.axvline(0, color=".3", linewidth=.75)
        ax.set(title=scale.capitalize(), xlabel="Test MAE reduction with weather (%)", ylabel="")
        ax.legend(frameon=False, fontsize=8)
    fig.savefig(out / "weather-model-gain.png")
    plt.close(fig)

    fig, axes = plt.subplots(1, 2, figsize=(10, 4), layout="constrained")
    for ax, (scale, group) in zip(axes, test.query("rider == 'total'").groupby("scale")):
        best = scores.loc[(scores.scale == scale) & (scores.rider == "total") &
                          (scores.split == "validation")].sort_values("mae").iloc[0]
        pair = predictions.loc[(predictions.scale == scale) & (predictions.rider == "total") &
                               (predictions.model == best.model) & (predictions.features == best.features)]
        ax.scatter(pair.actual, pair.predicted, s=8, alpha=.3, color=blue)
        max_count = pair[["actual", "predicted"]].max().max()
        ax.plot([0, max_count], [0, max_count], color=amber)
        ax.set(title=f"{scale.capitalize()} · {best.model}", xlabel="Actual starts",
               ylabel="Predicted starts", xlim=(0, max_count * 1.04), ylim=(0, max_count * 1.04))
        for axis in (ax.xaxis, ax.yaxis):
            axis.set_major_locator(MaxNLocator(nbins=5, integer=True))
            axis.set_major_formatter(StrMethodFormatter("{x:,.0f}"))
    fig.savefig(out / "predicted-vs-actual.png")
    plt.close(fig)
    return comparison


def fit_models(data, out):
    evaluated = []
    for scale, frame in data.items():
        print(f"Fitting {scale} models", flush=True)
        evaluated.append(evaluate(frame, scale))
    scores, predictions, importance, native, tuning = (
        pd.concat(frames, ignore_index=True) for frames in zip(*evaluated))
    tables = {"metrics": scores, "test_predictions": predictions, "permutation_importance": importance,
              "model_coefficients_and_importance": native, "validation_tuning": tuning}
    for name, table in tables.items():
        table.to_csv(out / f"{name}.csv", index=False)
    rows = []
    keys = ["scale", "rider", "model", "features"]
    for dimension in ["season", "wet"]:
        for group, sample in predictions.groupby(keys + [dimension]):
            rows.append({**dict(zip(keys, group[:-1])), "slice": dimension, "value": group[-1],
                         "n": len(sample), **metrics(sample.actual, sample.predicted)})
    pd.DataFrame(rows).to_csv(out / "test_error_slices.csv", index=False)
    return scores, predictions, importance


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cache", type=Path, default=Path("cache"))
    parser.add_argument("--out", type=Path, default=Path("results"))
    parser.add_argument("--from-merged", type=Path, metavar="DIR",
                        help="Refit models from the published daily.csv and hourly.csv")
    parser.add_argument('--workers', type=int, default=2)
    parser.add_argument("--explore-through", metavar="YYYY-MM",
                        help="Generate exploratory outputs through this month, without model fitting")
    args = parser.parse_args()
    if args.from_merged:
        if args.explore_through or args.from_merged.resolve() == args.out.resolve():
            parser.error("--from-merged requires a separate --out and cannot be used with --explore-through")
        data = {}
        for scale, frequency in (("daily", "D"), ("hourly", "h")):
            frame = pd.read_csv(args.from_merged / f"{scale}.csv",
                                index_col="local_timestamp", parse_dates=True)
            expected = pd.date_range(START, END, freq=frequency, inclusive="left",
                                     tz=ZONE).tz_localize(None).unique()
            if not frame.index.equals(expected):
                parser.error(f"{scale}.csv does not cover the complete study period")
            data[scale] = frame
        args.out.mkdir(parents=True, exist_ok=True)
        exploratory_figures(data, args.out)
        scores, predictions, _ = fit_models(data, args.out)
        model_figures(scores, predictions, args.out)
        return
    end = str((pd.Period(args.explore_through, freq="M") + 1).start_time.date()) if args.explore_through else END
    if not START < end <= END:
        parser.error("--explore-through must be between 2024-01 and 2025-12")
    for path in (args.cache, args.out):
        path.mkdir(parents=True, exist_ok=True)
    data = {scale: add_calendar(frame) for scale, frame in prepare(args.cache, args.out, args.workers, end).items()}
    for scale, frame in data.items():
        frame.rename_axis("local_timestamp").to_csv(args.out / f"{scale}.csv")
    try:
        noaa_check(data["daily"], args.cache, args.out)
        noaa = pd.read_csv(args.out / "noaa_comparison.csv")
        noaa_status = "Central Park comparison: " + ", ".join(
            f"{row.field} had {row.paired_days} paired days (MAE {row.mae:.2f})"
            for row in noaa.itertuples()) + ". See noaa_comparison.csv for units and details."
        print(noaa_status, flush=True)
    except (OSError, ValueError, KeyError, AttributeError) as error:
        noaa_status = f"The NOAA cross-check was unavailable in this run ({type(error).__name__})."
        print(noaa_status, flush=True)
    exploratory_figures(data, args.out)
    if args.explore_through:
        return
    scores, predictions, _ = fit_models(data, args.out)
    model_figures(scores, predictions, args.out)


if __name__ == "__main__":
    main()
