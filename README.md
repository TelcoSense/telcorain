# TelcoRain

**Version 0.1.0**

TelcoRain is a Python pipeline for estimating rainfall from commercial microwave link (CML) data.
It reads link metadata from MariaDB, reads telemetry from InfluxDB, classifies wet and dry periods,
estimates rainfall intensity on each link, interpolates the link values to spatial grids, and exports
the results to PNG, JSON, NPY, and InfluxDB outputs.

The project is designed around a configurable processing pipeline driven by `config.ini`. The same core
calculation code is used for realtime runs, historic backfills, and web-triggered jobs.

The output is used in the [TelcoSense platform](https://telcosense.cz/rain).

---

## What The Pipeline Does

- Loads CML metadata from MariaDB.
- Loads signal time series from InfluxDB 2.x.
- Builds per-link datasets from the raw IP-based telemetry.
- Classifies wet and dry periods with rolling statistics or a CNN.
- Applies optional temperature filtering or compensation.
- Computes rainfall intensity `R` in mm/h.
- Computes optional rolling hour-sum rainfall in mm.
- Interpolates link values to a spatial grid using IDW.
- Writes map products and time series outputs.

---

## Main Features

- Realtime processing loop for operational rainfall maps.
- Historic processing mode for backfills and analysis.
- Optional web-triggered calculation mode.
- Threshold, rolling-statistics, and CNN/MLP wet-dry detection paths.
- Optional temperature-aware signal filtering/compensation.
- IDW interpolation in lon/lat or EPSG:3857 Mercator coordinates.
- Geographic masking using GeoJSON.
- PNG map rendering plus optional raw NPY grid export.
- JSON sidecar metadata for downstream consumers.
- InfluxDB export of link-level rainfall time series.

---

## Processing Flow

```text
MariaDB metadata or custom dataset
    |
    v
InfluxDB telemetry query or pycomlink dataset loader
    |
    v
load_calc_data_for_source()
    |
    v
convert_to_link_datasets()
    |
    v
wet/dry detection
    |
    v
rainfall estimation
    |
    v
optional hour-sum computation
    |
    v
generate_rainfields()
    |
    v
Writer
```

At a high level, the important stages are:

- `telcorain/dataprocessing.py`: data loading and conversion from IP-level telemetry to CML datasets.
- `telcorain/procedures/wet_dry/`: wet/dry classification logic.
- `telcorain/procedures/rain/rain_calculation.py`: attenuation, WAA, and rain-rate computation.
- `telcorain/procedures/rain/rainfields_generation.py`: spatial interpolation and hour-sum grids.
- `telcorain/writer.py`: PNG, JSON, NPY, and InfluxDB output writing.

---

## Execution Modes

### Realtime mode

`run_cli.py` runs the operational loop.

Current realtime behavior:

- Keeps an in-memory rolling raw-data buffer for the configured time window.
- Fetches only an overlapping tail plus new samples instead of querying the full window every cycle.
- Periodically forces a full raw-data refresh to resynchronize late or backfilled data.
- Periodically reloads MariaDB metadata so added or removed links can be picked up without restarting.
- Reuses a persistent writer instance so expensive static assets such as the polygon mask are cached.
- Interpolates and writes only newly available timesteps instead of regenerating the full output window.

Typical loop:

1. Cleanup old outputs if enabled.
2. Refresh metadata when configured to do so.
3. Fetch incremental InfluxDB data.
4. Run rainfall calculation.
5. Generate new rainfields.
6. Write outputs for new timesteps.
7. Sleep until the next cycle.

### Historic mode

`run_historic.py` runs a one-shot calculation for a fixed time interval.

Historic mode is intended for:

- backfills
- validation
- reanalysis
- web-driven custom jobs

Historic runs use the full requested interval and can include warm-up samples for rolling windows and
CNN-based wet/dry workflows. The example at the bottom of `run_historic.py` overrides the
dates, link selection and output folder. Review those values before starting a backfill.

Historic and web runs write batches of 24 maps by default. Change
`[historic].flush_every_timesteps` to tune memory use, or set it to `0` to keep all maps in
memory until the end. Batching limits grid memory only. Link time series still span the
full request, so rolling totals continue across batches. Earlier batches remain on disk
if a later batch fails.

### Web mode

`run_web.py` executes a calculation from a JSON configuration payload and writes results to web-facing
output directories.

### Custom dataset mode

`run_custom.py` runs a one-shot calculation from a non-Influx source.

It also supports `--cfg` with the same JSON override style as `run_web.py`, so a web app can keep a base INI config and override values such as the historic time window at runtime.

Currently documented example configs:
- `configs/config_pycomlink_example.ini` for the bundled pycomlink example dataset
- `configs/config_netherlands.ini` for the public Netherlands raw CML dataset
- `configs/config_openrainer.ini` for the OpenRainER Italy dataset

Run them with:

```bash
python run_custom.py --config configs/config_pycomlink_example.ini
python run_custom.py --config configs/config_netherlands.ini
python run_custom.py --config configs/config_openrainer.ini
```

Example with a JSON time override:

```bash
python run_custom.py --config configs/config_openrainer.ini --cfg "{\"time\":{\"start\":\"2021-01-01T00:00:00Z\",\"end\":\"2021-01-01T06:00:00Z\"}}"
```

`run_cli.py` remains realtime-only and still expects `mode=influx`.

---

## Installation

### Prerequisites

- Conda or Miniconda
- Python 3.10
- InfluxDB 2.x and MariaDB for database-backed runs

### Create the environment

Linux:

```bash
conda env create -f env_info/environment_linux.yml
conda activate telcorain_env
```

Windows:

```bash
conda env create -f env_info/environment_win.yml
conda activate telcorain_env
```

### Configure `config.ini`

Start from:

```text
configs/config.ini.dist
```

Then create:

```text
configs/config.ini
```

The logging and database modules read this file at import time, including when you
pass a different file to `run_custom.py`. The bundled example can run offline with a
local copy of the template and both InfluxDB write options disabled.

The most important sections are:

- `[influx2]`: InfluxDB URL, token, organization, and buckets.
- `[mariadb]`: MariaDB connection and metadata database settings.
- `[data_source]`: choose `influx`, `pycomlink_example`, or `pycomlink_netcdf`.
- `[time]`: base input step, output step, and historic start/end range.
- `[realtime]`: realtime window, retention window, and metadata refresh cadence.
- `[cml]`: link filtering such as minimum and maximum link length.
- `[cml_filter]`: optional Influx-backed data quality filter for active CML IDs.
- `[wet_dry]`: wet/dry classification settings.
- `[temp]`: temperature filtering and compensation settings.
- `[waa]`: wet-antenna attenuation method.
- `[interp]`: interpolation grid and IDW settings.
- `[raingrids]`: rainfield thresholds and overall intensity scoring.
- `[directories]`: output folders and save/cleanup flags.
- `[rendering]`: GeoJSON mask and base map settings.
- `[logging]`: logging level.

---

## Build the Cython extension

The writer imports `telcorain.cython.raincolor` at startup. Build it from the repository root before running any entry point or the tests.

On Linux, install build tools first:

```bash
sudo apt-get install -y build-essential python3-dev
```

Then install Cython and build the extension:

```bash
conda install cython
python telcorain/cython/setup.py build_ext --inplace
```

---

## Offline checks

Run these commands from the repository root after configuration and the Cython build.

```bash
python -m unittest discover -s tests -v
python run_custom.py --config configs/config_pycomlink_example.ini
```

The tests cover time alignment, rainfall accumulation, batched interpolation, the Czech
polygon mask, temperature handling, CNN inference and output formatting. Database
operations use test doubles. The second command processes the bundled dataset and
writes to the example output directories. Neither check measures agreement with
Czech rain gauges or radar.

## Running The Project

### Realtime CLI

```bash
python run_cli.py
```

Use the configured `startup_window` for the first calculation, then continue realtime processing.
With InfluxDB writes enabled, this first pass writes every available value from
the earliest complete output interval through the last complete interval.
Running it again can rewrite points for the same timestamps. Normal startup
only writes the latest repetition interval, then follows the realtime cursor.

```bash
python run_cli.py --first
```

### Historic run

```bash
python run_historic.py
```

### Web-triggered run

```bash
python run_web.py --cfg "{...json payload...}"
```

### Custom dataset run

```bash
python run_custom.py --config configs/config_openrainer.ini
python run_custom.py --config configs/config_openrainer.ini --cfg "{\"time\":{\"start\":\"2021-01-01T00:00:00Z\",\"end\":\"2021-01-01T06:00:00Z\"}}"
```

---

## InfluxDB Data Access

InfluxDB queries are executed with Flux and currently use:

- server-side `aggregateWindow`
- server-side pivot to a wide DataFrame
- chunked IP batches to avoid oversized Flux queries
- conditional temperature loading
- incremental buffering in realtime mode

Logical fields returned by the wide query:

- `_time`
- `agent_host`
- `rx_power`
- `tx_power`
- `temperature` when requested

### Conditional temperature fetching

Temperature is queried only when it is needed later in the pipeline.

It is fetched when at least one of these is enabled:

- `temp.is_temp_filtered = true`
- `temp.is_temp_compensated = true`

If both are disabled, temperature is omitted from the query to reduce load and memory use.

### Realtime buffering

Realtime mode keeps a rolling DataFrame cache of the current processing window.

The cache is:

- merged with newly fetched tail data
- deduplicated by `(_time, agent_host)`
- trimmed to the configured realtime window
- reset when the metadata selection changes

This design allows the number of active CMLs to change over time without assuming a fixed matrix shape.

### CML quality filter

The template enables `[cml_filter]` for InfluxDB runs. Realtime checks the previous
14 days at startup, every 144 runs (daily at a 10-minute cadence), and after metadata
changes. A failed or empty realtime read keeps the previous selection and schedules
a retry. The first run has only the configured selection to fall back on. Each
successful scan can readmit recovered links. Static exclusions in
`[cml].exclude_cmls_path` remain separate. Set `[cml_filter].enabled=False` to skip
the scan. Custom datasets skip this filter.

Historic jobs screen the requested period. The scan uses the last observation per
field per completed UTC hour. Requests shorter than a day use the calculation step
for coverage and channel checks. Rainfall calculations still use interval means.

The rules adapt the signal checks from `cml_data_analysis/filter_rules.json` and
`experiments/05_filtering.md`. The temperature study's annual exclusion list and
temperature-only criteria do not apply to this screen.

| Evidence | Default action |
| --- | --- |
| Missing endpoint, identical addresses, or no matching SQL radio family | Reject the link |
| Duplicate RX, TX or MSE samples, mixed RX families or multiple RX/MSE interfaces | Mask the affected UTC day |
| RX outside ?110 to ?10 dBm after Summit sign correction, or Ceragon RX or MSE at or below ?99 | Mask the paired interval |
| Fewer than 18 jointly valid hours in a full UTC day | Mask the day |
| At least four adjacent hourly jumps of 6 dB or more, or median absolute step above 2.5 dB | Mask the noisy day. Gaps and midnight break comparisons |
| At least 10 well-sampled days on a side | Reject blocks with at least 20% noisy days, 50% days spanning at least 8 dB, or 90% completely flat days |
| At least 14 full days in a block | Require 70% clean full days |

Long windows use approximately equal blocks of up to 31 UTC days. Both endpoints
and their overlap must each cover at least half the scan. The default minimum is
12 samples, capped at the number of requested bins. At least one direction must
pass the TX and attenuation checks. Failed directions are excluded from the channel
mean. A single deep fade does not by itself trigger the noise rule.

The existing rainfall estimator requires RX above ?70 dBm. The filter masks
unusable input samples again after signal interpolation. New samples between scans
receive the base RX check. The hourly scan cannot catch every short fault or
retroactively update published maps. Review the logged rejection counts and compare
storm coverage against radar before tuning thresholds. Technology-specific overrides
such as `[cml_filter:ceragon_ip_50]` still take precedence. Review older overrides
when migrating, especially raw Summit RX limits.

#### Reproduce the offline signal check

With the analysis checkout and cached outputs in a sibling directory, run

```bash
python check_cml_filter.py --analysis ../cml_data_analysis
```

The check uses stable, supported pairs from 22 June through 5 July 2026 UTC. With
the template settings, 771 of 951 links passed using the archived SQL model.
Substituting the observed family for diagnostic purposes gave 886 passes. The
archive lacks TX power, so this check uses the optional-TX fallback. These counts
describe that inventory and period only. Production runs use the configured SQL
metadata and current telemetry.

---

## Wet/Dry Detection

With `[wet_dry].is_mlp_enabled=False`, the classifier compares a rolling standard
deviation with `wet_dry_deviation`. Setting the flag to `True` selects the CNN path.
Use `cnn_model=polz` for the Polz model or `cnn_model=ours` with the filename in
`cnn_model_name` for the custom model. The latter uses a separate 30-second query
for InfluxDB runs and maps the segment predictions to the base intervals.
The custom CNN groups 60 samples into a 30-minute segment, working back from the
latest observation. A partial segment at the start is treated as dry. A different
window end can change the segment boundaries and predictions. Use the same end
time when comparing runs.

---

## Rainfall Estimation

For each link and time step, the pipeline:

1. preprocesses `tsl` and `rsl`
2. builds `trsl`
3. estimates a baseline
4. applies the configured WAA method
5. converts attenuation to rainfall intensity `R`

If a link has two channels, the downstream spatial interpolation uses the mean channel value.

Set `[waa].waa_method` to `pastorek`, `leijnse`, `schleiss` or `none`.
The last option disables wet antenna correction. Unknown names raise an error.

Timestamps are UTC interval ends. A naive configuration date means UTC, and explicit
offsets are converted to UTC. The output interval must be a positive multiple of
`[time].step` in minutes. For example, with 10-minute inputs and 30-minute outputs,
the 12:30 map averages 12:10, 12:20 and 12:30. Coarser output skips incomplete
intervals at the edges of the requested data.

---

## Hour-Sum Rainfall

If `[hour_sum].enabled = true`, the pipeline also computes rolling accumulated rainfall over the configured
window, typically 60 minutes.

Use a positive `window_minutes` divisible by `output_step`. Each link contributes its
channel-mean rate multiplied by `output_step / 60`. Totals use elapsed time and
remain missing during warm-up or when all observations are missing. Partially
observed windows sum available steps, so gaps can underestimate accumulation.
`[setting].dry_as_nan=True` excludes zero values from both interpolations while
preserving measured zeros in the link totals.

The resulting `R_hour_sum` in millimeters can be:

- rendered to PNG
- written to JSON
- optionally exported to InfluxDB

---

## Spatial Interpolation

Spatial interpolation is performed with inverse distance weighting (IDW).

Key options:

- `interp.use_mercator`
- `interp.grid_nx`
- `interp.grid_ny`
- `interp.grid_step_m`
- `interp.idw_power`
- `interp.idw_near`
- `interp.idw_dist` or `interp.idw_dist_m`

Supported coordinate modes:

- lon/lat grid
- EPSG:3857 Mercator grid

If rendering crop is enabled, the output grid is masked using the configured GeoJSON polygon.

---

## Outputs

Depending on configuration, the pipeline can produce:

- PNG intensity maps
- PNG hour-sum maps
- JSON metadata for each frame
- raw NPY grids
- InfluxDB link-level time series
- log files

Main output folders are configured under `[directories]`. For both intensity and
accumulation maps, `[directories].save_web` controls PNGs and
`[setting].output_json_info` controls frame JSON independently.

### Realtime output layout

`run_cli.py` (including its `--first` startup batch) creates folders using
each frame's **UTC timestamp**. A batch that crosses midnight writes to
both dates. The example below shows all five products when enabled.

```text
images/
  outputs_web/2026-12/29/*.png
  outputs_json/2026-12/29/*.json
  outputs_raw/2026-12/29/*.npy
  outputs_sum/2026-12/29/*.png
  outputs_sum_json/2026-12/29/*.json
```

Set `output_root` in the existing `[directories]` section of `configs/config.ini`.

```ini
[directories]
output_root=images
```

The default is `images` relative to the working directory. Absolute roots
such as `F:\data\telcorain\images` and `/mnt/data/telcorain/images` also work.
The existing `outputs_*` settings name the product folders. An absolute
product path overrides the root and still receives the UTC date folders.

`save_raw` enables NPY grids. Accumulations require `[hour_sum] enabled=True`.
Retention applies to dated intensity PNGs and raw NPYs according to
`clean_web` and `clean_raw`. Existing flat files stay in place. Historical,
web-request and custom dataset exports keep their previous paths.
Logs and InfluxDB writes are unchanged.

---

## Important Realtime Notes

The three windows under `[realtime]` have independent purposes.

- `startup_window=7d` selects the initial InfluxDB lookback for `run_cli.py --first`.
  It defaults to seven days even for older configs. For a different initial
  lookback, set it explicitly to 1h, 3h, 4h, 6h, 12h, 1d, 2d, 7d, 14d or 30d.
- `realtime_timewindow` controls subsequent iterations.
- `retention_window=7d` controls file cleanup only. Any positive whole number
  of hours or days is valid, including `90d`. The `clean_web` and `clean_raw`
  switches still determine which files can be deleted.


- Realtime map generation is append-only for newly detected timesteps.
- The internal raw-data buffer can resync late samples, but already written older PNG/JSON outputs are not
  automatically regenerated.
- Metadata changes are detected on a run cadence controlled by:

```ini
[realtime]
metadata_refresh_interval_runs=60
```

Set `metadata_refresh_interval_runs=0` to disable periodic metadata reloads.

---

## Repository Layout

```text
configs/                Configuration templates
assets/                 GeoJSON masks and base images
cml_info/               Link exclusion lists and related metadata files
env_info/               Conda environments and requirements
logs/                   Runtime logs
telcorain/
  calculation.py        Main orchestration logic
  dataprocessing.py     Influx loading and dataset conversion
  writer.py             Output writing
  database/             InfluxDB and MariaDB access
  procedures/
    wet_dry/            Wet/dry classification logic
    rain/               Rain-rate and rainfield generation logic
run_cli.py              Realtime CLI entry point
run_historic.py         Historic runner
run_web.py              Web-triggered runner
```

## Custom Dataset Mode

TelcoRain can now bypass MariaDB and InfluxDB for one-shot runs when `[data_source] mode`
is set to a pycomlink-backed source.

Supported modes:

- `influx`
- `pycomlink_example`
- `pycomlink_netcdf`

## Custom Dataset Examples

The repository currently ships three ready-made non-Influx example configs for `run_custom.py`.

> Note: The Netherlands and OpenRainER examples require local copies of the source datasets.
> Netherlands raw CML dataset: https://data.4tu.nl/datasets/be252844-b672-471e-8d69-27269a862ec1/1
> OpenRainER dataset: https://zenodo.org/records/14731404

### 1. Pycomlink Example

Config: `configs/config_pycomlink_example.ini`

Use this for the packaged pycomlink demo dataset. It is helpful for quickly testing the custom-data path without downloading any extra open dataset.

Highlights:
- `[data_source] mode=pycomlink_example`
- uses the bundled pycomlink NetCDF example data
- exports `cml_metadata_example.json` into `outputs_json_example`
- uses a fixed bbox and a dedicated example-region crop polygon

Run it with:

```bash
python run_custom.py --config configs/config_pycomlink_example.ini
```

### 2. Netherlands Raw CSV Dataset

Config: `configs/config_netherlands.ini`

Use this for the public Netherlands raw CML dataset based on daily `NEC_*.csv.gz` files.

Highlights:
- `[data_source] mode=netherlands_raw_csv`
- `dataset_path` should point to the extracted `RawCMLdata/RawCMLdata` directory
- the dataset is natively 15-minute, so the example config uses `step=15` and `output_step=15`
- raw coordinates are converted from milli-arcseconds to degrees internally
- `netherlands_signal_stat` controls whether `RXMIN_1`, `RXMAX_1`, or their midpoint is used as the input signal
- the example config uses `assets/nl.json` for cropping

Run it with:

```bash
python run_custom.py --config configs/config_netherlands.ini
```

### 3. OpenRainER (Italy)

Config: `configs/config_openrainer.ini`

Use this for the OpenRainER dataset from Italy.

Highlights:
- `[data_source] mode=openrainer_tar` reads monthly `.nc.gz` members directly from `CML.tar`
- the CML data are natively 1 minute and are resampled to the configured base step
- the example config uses `step=15` to align with the 15-minute radar rainfall products
- `openrainer_reference_source=radadj` exports gauge-adjusted radar rainfall PNGs to `outputs_reference_web_openrainer`
- the OpenRainER radar products already carry regular `lat`/`lon` coordinates, so they are map-ready and do not need georeferencing reconstruction
- the example config uses `assets/it.json` for cropping

Run it with:

```bash
python run_custom.py --config configs/config_openrainer.ini
```

### Notes

- `run_cli.py` remains realtime-only and still expects `mode=influx`.
- `run_custom.py` accepts `--cfg` and deep-merges the JSON payload on top of the INI config, just like `run_web.py`.
- `time.start` and `time.end` values passed through `--cfg` can be ISO timestamps such as `2021-01-01T00:00:00Z`.
- The custom-data path can export a static CML inventory JSON for web-map reconstruction with `export_cml_metadata_json=True` under `[data_source]`.
- The OpenRainER reference export writes separate radar-reference PNGs and a manifest so the web app can compare CML-derived maps with dataset reference products.

---

## Acknowledgements

This output was financed through the project Precipitation Detection and Quantification System Based on
Networks of Microwave Links (SS06020416), co-funded with state support from the Technology Agency of the
Czech Republic under the Environment for Life Programme. The project was further funded within the National
Recovery Plan from the European Recovery and Resilience Facility.

<p align="center">
  <img src="assets/tacr.png" alt="Technology Agency of the Czech Republic" height="64" />
  &nbsp;&nbsp;&nbsp;&nbsp;
  <img src="assets/eu.png" alt="European Union" height="64" />
</p>