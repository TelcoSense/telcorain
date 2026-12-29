from datetime import timedelta
from typing import Optional

import numpy as np
import xarray as xr

from telcorain.database.influx_manager import InfluxManager
from telcorain.handlers import logger
from telcorain.custom_data import is_influx_source, load_calc_data_for_source
from telcorain.cml_filter import CmlQualityFilter
from telcorain.dataprocessing import RealtimeInfluxBuffer, convert_to_link_datasets
from telcorain.procedures.exceptions import (
    ProcessingException,
    RaincalcException,
    RainfieldsGenException,
)
from telcorain.procedures.rain import rain_calculation
from telcorain.procedures.rain.rainfields_generation import generate_rainfields
from telcorain.helpers import measure_time, MwLink


class Calculation:
    """
    Unified Calculation (realtime / historic).

    x_grid, y_grid:
        - If interp.use_mercator = False: lon/lat in degrees.
        - If interp.use_mercator = True:  EPSG:3857 coordinates in metres.
    """

    def __init__(
        self,
        influx_man: InfluxManager,
        links: dict[int, MwLink],
        selection: dict[int, int],
        config: dict,
        *,
        is_historic: bool = False,
        results_id: Optional[int] = None,
    ):
        self.influx_man = influx_man
        self.links = links
        self.selection = selection
        self.config = config

        # realtime-specific counters
        self.realtime_runs = 0
        self.thousands_runs = 0

        # historic mode settings
        self.is_historic = is_historic
        self.results_id = results_id

        # persistent grids/state
        self.rain_grids: list[np.ndarray] = []
        self.rain_grids_sum: list[np.ndarray] = []
        self.x_grid: Optional[np.ndarray] = None
        self.y_grid: Optional[np.ndarray] = None
        self.calc_data_steps: Optional[xr.Dataset] = None
        self.last_time: Optional[np.datetime64] = None
        self.realtime_buffer = RealtimeInfluxBuffer()
        self.force_data_refresh = False
        self.results_streamed = False
        self.cml_quality_filter = CmlQualityFilter(config)

    # =====================================================================
    # RUN
    # =====================================================================

    @measure_time
    def run(
        self,
        realtime_timewindow: str = "1d",
        *,
        historic_flush_every: int = 0,
        historic_flush_callback=None,
    ):
        """
        Unified RUN function that behaves either like realtime or historic calculation.
        """

        # A failed iteration must never expose the previous iteration's maps.
        self.rain_grids = []
        self.rain_grids_sum = []
        self.calc_data_steps = None
        self.results_streamed = False

        if self.is_historic:
            log_run_id = "Historic run"
            further_info = "Historic"
        else:
            self.realtime_runs += 1
            log_run_id = f"RUN: {self.realtime_runs}"
            further_info = "Realtime"
            force_realtime_refresh = (
                self.force_data_refresh or self.realtime_runs % 1000 == 0
            )
            self.force_data_refresh = force_realtime_refresh
            if force_realtime_refresh:
                logger.info(
                    "[%s] Forcing a full realtime Influx refresh to resync the rolling buffer.",
                    log_run_id,
                )

        logger.info(
            f"[{log_run_id}] {further_info} rainfall calculation procedure started."
        )

        if is_influx_source(self.config) and self.cml_quality_filter.should_run(
            is_historic=self.is_historic,
            realtime_run=self.realtime_runs,
        ):
            previous_selection = self.selection
            self.selection = self.cml_quality_filter.inspect_and_filter(
                influx_man=self.influx_man,
                links=self.links,
                selection=self.selection,
                log_run_id=log_run_id,
                is_historic=self.is_historic,
                realtime_timewindow=(
                    realtime_timewindow if not self.is_historic else "1d"
                ),
                realtime_run=self.realtime_runs,
            )
            if not self.is_historic and self.selection != previous_selection:
                self.realtime_buffer = RealtimeInfluxBuffer()
                self.force_data_refresh = True

        # =====================================================================
        # 1. LOAD DATA FROM THE CONFIGURED SOURCE
        # =====================================================================
        try:
            if is_influx_source(self.config) and not any(self.selection.values()):
                logger.warning("[%s] No eligible CMLs remain.", log_run_id)
                return
            source_bundle = load_calc_data_for_source(
                influx_man=self.influx_man,
                config=self.config,
                selected_links=self.selection,
                links=self.links,
                log_run_id=log_run_id,
                realtime=not self.is_historic,
                realtime_timewindow=(
                    realtime_timewindow if not self.is_historic else "1d"
                ),
                realtime_buffer=(
                    self.realtime_buffer if not self.is_historic else None
                ),
                force_realtime_refresh=(
                    self.force_data_refresh if not self.is_historic else False
                ),
            )
            self.force_data_refresh = False
            self.realtime_buffer = source_bundle.realtime_buffer or RealtimeInfluxBuffer()
            self.links = source_bundle.links
            self.selection = source_bundle.selection

            calc_data: list[xr.Dataset] = source_bundle.calc_data
            ips = source_bundle.ips
            df_time_min = source_bundle.time_min
            df_time_max = source_bundle.time_max

        except ProcessingException:
            if self.is_historic:
                raise
            return

        # =====================================================================
        # Quality masks apply only to the Influx-backed datasets.
        self.cml_quality_filter.mask_periods(calc_data)

        # 1b. Optional: compute *custom* CNN wet/dry on 30 s data, then map to 10 min
        # =====================================================================
        try:
            wd_cfg = self.config.get("wet_dry", {})
            if bool(wd_cfg.get("is_mlp_enabled", False)) and wd_cfg.get("cnn_model") not in [None, "", "polz"] and is_influx_source(self.config):
                from telcorain.procedures.wet_dry.cnn_resample import (
                    compute_wet_mask_10min_from_30s,
                )

                # If bounds not available, fall back to config range.
                start_utc = (df_time_min.to_pydatetime() if df_time_min is not None else self.config["time"]["start"])
                end_utc = (df_time_max.to_pydatetime() if df_time_max is not None else self.config["time"]["end"])

                # Include the main interval ending at the first timestamp.
                step = int(self.config["time"]["step"])
                if df_time_min is not None:
                    start_utc -= timedelta(minutes=step)

                df30 = self.influx_man.query_units_seconds(
                    ips=ips,
                    start=start_utc,
                    end=end_utc,
                    interval_seconds=30,
                    rolling_values=None,
                    compensate_historic=False,
                    include_temperature=False,
                )

                if df30 is not None and not df30.empty:
                    calc_data_30s = convert_to_link_datasets(
                        selected_links=self.selection,
                        links=self.links,
                        df=df30,
                        missing_links=[],
                        log_run_id=f"{log_run_id} CNN30s",
                    )

                    # Map by cml_id
                    by_id_30s = {int(ds.cml_id.values): ds for ds in calc_data_30s}
                    for i, ds10 in enumerate(calc_data):
                        cml_id = int(ds10.cml_id.values)
                        ds30 = by_id_30s.get(cml_id)
                        if ds30 is None:
                            continue

                        wet10 = compute_wet_mask_10min_from_30s(
                            ds30,
                            ds10.time,
                            model_param_dir=wd_cfg["cnn_model_name"],
                            sample_size=60,
                            threshold=0.5,
                            target_rule="max",
                            target_minutes=step,
                            fillna_dry=True,
                        )

                        # Attach, so rain_calculation can reuse it.
                        ds10["wet"] = (("time",), wet10.astype(bool))
                        calc_data[i] = ds10
        except Exception as e:
            logger.warning(
                f"[{log_run_id}] Custom CNN 30 s wet/dry precomputation failed, falling back to in-pipeline logic. Error: {e}"
            )

        # =====================================================================
        # 2. COMPUTE RAIN RATES
        # =====================================================================
        try:
            calc_data = rain_calculation.get_rain_rates(
                calc_data=calc_data,
                config=self.config,
                ips=ips,
                log_run_id=log_run_id,
            )
            self.cml_quality_filter.mask_periods(calc_data, after_calculation=True)
        except RaincalcException:
            if self.is_historic:
                raise
            return

        # =====================================================================
        # 3. RAINFIELDS (Unified)
        # =====================================================================
        try:
            self.results_streamed = bool(
                self.is_historic and historic_flush_callback is not None and historic_flush_every > 0
            )
            result = generate_rainfields(
                calc_data=calc_data,
                config=self.config,
                rain_grids=self.rain_grids,
                rain_grids_sum=self.rain_grids_sum,
                is_historic=self.is_historic,
                realtime_runs=self.realtime_runs,
                last_time=self.last_time,
                log_run_id=log_run_id,
                historic_flush_every=historic_flush_every,
                historic_flush_callback=historic_flush_callback,
            )

            if not self.is_historic:
                (
                    self.rain_grids,
                    self.rain_grids_sum,
                    self.calc_data_steps,
                    self.x_grid,
                    self.y_grid,
                    self.realtime_runs,
                    self.last_time,
                ) = result
            else:
                (
                    self.rain_grids,
                    self.rain_grids_sum,
                    self.calc_data_steps,
                    self.x_grid,
                    self.y_grid,
                ) = result

        except RainfieldsGenException:
            if self.is_historic:
                raise
            return

        # =====================================================================
        # 4. REALTIME housekeeping
        # =====================================================================
        if not self.is_historic:
            # prevent overflow
            if self.realtime_runs == 99999:
                self.realtime_runs = 1
                self.thousands_runs += 1
                logger.info(
                    "Refreshing realtime_runs to 1 after 99999 runs. "
                    f"No. of thousand runs: {self.thousands_runs}"
                )

    def update_realtime_metadata(
        self,
        links: dict[int, MwLink],
        selection: dict[int, int],
        *,
        reset_realtime_buffer: bool = True,
    ) -> None:
        """
        Swap in refreshed metadata for realtime mode.

        When IP membership can change, resetting the raw-data buffer is the safest
        way to guarantee the next fetch fully reflects the new link set.
        """
        self.links = links
        self.selection = self.cml_quality_filter.apply_known_exclusions(selection)
        if self.cml_quality_filter.enabled():
            # A reassigned address or model invalidates the previous decision.
            self.cml_quality_filter.retry_scan = True

        if reset_realtime_buffer:
            self.realtime_buffer = RealtimeInfluxBuffer()
            self.force_data_refresh = True
