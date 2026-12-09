# NYC Citi Bike and weather

CS 439 · Pritam and Sathvik · January 2024 through December 2025

The study measures whether weather improves daily and hourly predictions of NYC
Citi Bike trip starts after accounting for the calendar. It evaluates total,
member and casual starts separately. Weather was specified in a project proposal
as a possible predictor. The results and figures are generated from source data.

## Reproduce the results from the included datasets

Clone the GitHub repository or download its source ZIP and open a terminal at
the repository root. Use Python 3.11 or later. 

On Linux, macOS, or a Linux-based course environment:

```bash
python3 -m venv .venv
.venv/bin/python -m pip install -r requirements.txt
.venv/bin/python citibike_weather.py --from-merged results --out reproduced
```

On Windows with PowerShell:

```powershell
python -m venv .venv
.venv\Scripts\python -m pip install -r requirements.txt
.venv\Scripts\python citibike_weather.py --from-merged results --out reproduced
```

This refits the daily and hourly models from the included merged CSVs. It needs
no trip archive downloads once the dependencies are installed. The run writes
CSV results and PNG charts. Compare `reproduced/metrics.csv` with the checked-in
`results/metrics.csv`. Small numerical differences can occur between library
versions. The original source audits and NOAA comparison are in `results/`.

## Rebuild the merged datasets from original sources

Use Python 3.11 or later with an internet connection. From this folder: on Windows with PowerShell:
```powershell
python -m venv .venv
.venv\Scripts\python -m pip install -r requirements.txt
.venv\Scripts\python citibike_weather.py --cache cache --out rebuilt
```
On Linux or macOS:

```bash
python3 -m venv .venv
.venv/bin/python -m pip install -r requirements.txt
.venv/bin/python citibike_weather.py --cache cache --out rebuilt
```

The first run can require many gigabytes of storage and a long download. The
cache reuses completed downloads and monthly aggregates. Data comes from the
24 NYC monthly archives and the January 2026 archive,
which is checked for rides that started in December 2025. The JC archives are excluded.

To reproduce the January–July 2024 exploratory outputs, add
`--explore-through 2024-07 --out pilot` to the script command. This option
generates merged data, figures, and the NOAA cross-check for the selected
months. Run without the option for the full chronological model evaluation.

## Outputs

| File | Contents |
| --- | --- |
| PNG charts | Daily ridership, hourly patterns, weather comparisons and prediction diagnostics |
| `daily.csv`, `hourly.csv` | Merged local-time series with counts, weather and calendar features |
| `trip_audit.csv`, `boundary_audit.csv`, `weather_units.json` | Archive names, filtering counts and source units |
| `metrics.csv`, `validation_tuning.csv` | Model metrics and candidate validation scores |
| `test_predictions.csv`, `test_error_slices.csv` | Held-out predictions and seasonal/rain error breakdowns |
| `weather_comparison.csv` | Paired test MAE and percentage reduction from adding weather |
| `permutation_importance.csv`, `model_coefficients_and_importance.csv` | Held-out permutation importance, Ridge coefficients and forest impurity importance |
| `noaa_comparison.csv` | Central Park comparisons, when the source returns usable records |
| `daily_rain_by_season.csv`, `hourly_rain_by_period.csv`, `temperature_bins.csv` | Exploratory group sizes and mean starts |

The target columns are trip starts per interval. The weather columns use °C
(temperature), % (relative humidity), km/h (wind), mm (rain and total
precipitation), and cm (snowfall). Rain, precipitation and snowfall are interval
totals. Temperature, wind and humidity are means for daily intervals. The local
clock key collapses the two fall-back occurrences into one interval, and no row
is created for the nonexistent spring-forward hour. Weekday uses 0 for Monday
through 6 for Sunday. The `wet` flag means at least 1 mm of rain in the interval.
Daily and hourly thresholds therefore represent different rates of rainfall.
Holiday flags use observed U.S. federal holidays.

The NOAA check reports Open-Meteo minus NOAA for mean differences and uses
matching local dates. NOAA temperature uses the daily mean when available and
the midpoint of the daily extremes otherwise. A single station and an ERA5
grid cell can record different values. The comparison also can reflect
differences in measurement and observation windows.

The historical average uses weekday and season, plus local hour where
applicable. Candidate settings and model selection use January–June 2025 MAE
after training on 2024, with a final refit through June. The held-out test spans
July–December 2025. Both feature sets omit ridership lags to keep the comparison
focused on weather's contribution over the calendar. Weather values are
historical reanalysis available after the fact. The evaluation estimates
retrospective predictive value and the exploratory summaries show associations.

## Sources

- [Citi Bike System Data](https://citibikenyc.com/system-data)
- [Open-Meteo Historical Weather API](https://open-meteo.com/en/docs/historical-weather-api)
- [NOAA Daily Summaries](https://www.ncei.noaa.gov/access/search/data-search/daily-summaries)
