from __future__ import annotations

from collections import Counter
from dataclasses import dataclass, field
from datetime import datetime, timedelta, timezone
from typing import Optional, TYPE_CHECKING

import numpy as np
import pandas as pd

from telcorain.handlers import logger
from telcorain.helpers import MwLink

if TYPE_CHECKING:
    from telcorain.database.influx_manager import InfluxManager


REALTIME_WINDOWS: dict[str, timedelta] = {
    "1h": timedelta(hours=1),
    "3h": timedelta(hours=3),
    "4h": timedelta(hours=4),
    "6h": timedelta(hours=6),
    "12h": timedelta(hours=12),
    "1d": timedelta(days=1),
    "2d": timedelta(days=2),
    "7d": timedelta(days=7),
    "14d": timedelta(days=14),
    "30d": timedelta(days=30),
}


@dataclass
class CmlQualityResult:
    inspected_count: int
    # Interval-end timestamps, stored in integer UTC minutes for fast masking.
    interval_minutes: int = 60
    rejected_channels: dict[int, tuple[int, ...]] = field(default_factory=dict)
    blocked_bins: dict[int, np.ndarray] = field(default_factory=dict)
    accepted_ids: set[int] = field(default_factory=set)
    rejected_reasons: dict[int, str] = field(default_factory=dict)

    @property
    def rejected_ids(self) -> set[int]:
        return set(self.rejected_reasons)


def is_cml_quality_filter_enabled(config: dict) -> bool:
    return _as_bool(config.get("cml_filter", {}).get("enabled", False))


def _as_bool(value) -> bool:
    if isinstance(value, bool):
        return value
    if isinstance(value, str):
        return value.strip().lower() in {"1", "true", "yes", "on"}
    return bool(value)


class CmlQualityFilter:
    """
    Stateful CML quality filter.

    The filter stores rejected CML IDs in memory and applies them to the active
    selection. Metadata stays available, so later scans can re-enable recovered
    links without restarting the process.
    """

    def __init__(self, config: dict):
        self.config = config
        self.rejected_cml_ids: set[int] = set()
        self.last_result: Optional[CmlQualityResult] = None
        self.last_run_id: Optional[int] = None
        self.retry_scan = False

    def enabled(self) -> bool:
        return is_cml_quality_filter_enabled(self.config)

    def should_run(self, *, is_historic: bool, realtime_run: int) -> bool:
        if not self.enabled():
            return False
        cfg = self.config.get("cml_filter", {})
        if is_historic or self.retry_scan:
            return True
        if _as_bool(cfg.get("run_realtime_at_start", True)) and realtime_run == 1:
            return True
        interval = int(cfg.get("realtime_interval_runs", 1000) or 0)
        return interval > 0 and realtime_run > 0 and realtime_run % interval == 0

    def apply_known_exclusions(self, selection: dict[int, int | bool]) -> dict[int, bool]:
        if not self.rejected_cml_ids:
            return {int(k): bool(v) for k, v in selection.items()}
        return {
            int(link_id): bool(enabled) and int(link_id) not in self.rejected_cml_ids
            for link_id, enabled in selection.items()
        }

    def inspect_and_filter(
        self,
        *,
        influx_man: InfluxManager,
        links: dict[int, MwLink],
        selection: dict[int, int | bool],
        log_run_id: str,
        is_historic: bool,
        realtime_timewindow: str,
        realtime_run: int = 0,
    ) -> dict[int, bool]:
        if not self.enabled():
            return {int(k): bool(v) for k, v in selection.items()}

        # Revisit automatic exclusions without enabling a user's disabled links.
        candidates = {
            cid: link for cid, link in links.items()
            if selection.get(cid) or cid in self.rejected_cml_ids
        }
        try:
            result = inspect_cml_quality(
                influx_man=influx_man,
                config=self.config,
                links=candidates,
                log_run_id=log_run_id,
                is_historic=is_historic,
                realtime_timewindow=realtime_timewindow,
            )
        except QualityReadError:
            if is_historic:
                raise
            self.retry_scan = True
            logger.exception("[%s] Quality scan failed, retaining prior selection.", log_run_id)
            return self.apply_known_exclusions(selection)

        if not is_historic and candidates and all(
            result.rejected_reasons.get(cid) == "no_influx_data" for cid in candidates
        ):
            self.retry_scan = True
            logger.warning("[%s] Empty quality scan, keeping prior selection.", log_run_id)
            return self.apply_known_exclusions(selection)

        self.retry_scan = False
        self.last_result = result
        self.last_run_id = realtime_run if not is_historic else None
        self.rejected_cml_ids = result.rejected_ids

        filtered_selection = {
            int(link_id): int(link_id) in result.accepted_ids
            for link_id in links
        }

        logger.info(
            "[%s] CML quality filter: accepted %d/%d links, rejected %d.",
            log_run_id,
            len(result.accepted_ids),
            result.inspected_count,
            len(result.rejected_ids),
        )
        logger.info("[%s] Quality exclusions by reason: %s. Links with masked periods: %d.",
                    log_run_id, dict(Counter(result.rejected_reasons.values())),
                    len(result.blocked_bins))
        if result.rejected_reasons:
            preview = ", ".join(
                f"{link_id}:{reason}"
                for link_id, reason in list(sorted(result.rejected_reasons.items()))[:10]
            )
            if len(result.rejected_reasons) > 10:
                preview += ", ..."
            logger.info("[%s] CML quality filter rejected IDs: %s", log_run_id, preview)

        return filtered_selection

    def mask_periods(self, datasets, *, after_calculation=False):
        """Mask both inputs and rates, since signal interpolation can fill gaps."""
        result = self.last_result
        if result is None:
            return
        interval = result.interval_minutes
        for ds in datasets:
            cid = int(ds.cml_id.item())
            if after_calculation:
                if "quality_invalid" in ds:
                    ds["R"] = ds.R.where(~ds.quality_invalid)
                    del ds["quality_invalid"]
                if cid in result.rejected_channels:
                    rejected = ds.channel_id.values[list(result.rejected_channels[cid])]
                    ds["R"] = ds.R.where(~ds.channel_id.isin(rejected))
                continue

            # Also check new samples arriving between scheduled scans. The
            # converter has already normalized Summit polarity at this point.
            rsl = ds.rsl.values
            invalid = ~np.isfinite(rsl) | (rsl <= -70) | (rsl > -10)
            bins = result.blocked_bins.get(cid)
            if bins is not None:
                minutes = ds.time.values.astype("datetime64[m]").astype(np.int64)
                ends = ((minutes + interval - 1) // interval) * interval
                invalid |= np.isin(ends, bins)
            if invalid.any():
                ds["quality_invalid"] = (ds.rsl.dims, invalid)
                for field in ("rsl", "tsl"):
                    ds[field] = ds[field].where(~ds.quality_invalid)



class QualityReadError(RuntimeError):
    """The database could not provide a complete quality scan."""


def inspect_cml_quality(
    *,
    influx_man: InfluxManager,
    config: dict,
    links: dict[int, MwLink],
    log_run_id: str,
    is_historic: bool,
    realtime_timewindow: str,
) -> CmlQualityResult:
    selected_ids = [int(link_id) for link_id in links]
    result = CmlQualityResult(inspected_count=len(selected_ids))
    if not selected_ids:
        return result

    cfg = config.get("cml_filter", {})
    interval_minutes = int(config["time"]["step"])
    start, end = _inspection_window(config, cfg, is_historic, realtime_timewindow)
    # Match the study's hourly last observations. Short requests keep the
    # calculation cadence so a sub-day backfill still has usable evidence.
    if end - start >= timedelta(days=1):
        interval_minutes = 60
    result.interval_minutes = interval_minutes
    start = pd.Timestamp(start).floor(f"{interval_minutes}min")
    end = pd.Timestamp(end).floor(f"{interval_minutes}min")
    if start.tzinfo is None:
        start = start.tz_localize("UTC")
    if end.tzinfo is None:
        end = end.tz_localize("UTC")
    times = pd.date_range(start, end, freq=f"{interval_minutes}min", inclusive="right")

    ips = _ips_for_selected_links(links, selected_ids)
    try:
        df = influx_man.query_units(
            ips=ips, start=start, end=end, interval=interval_minutes,
            rolling_values=None, compensate_historic=False,
            include_temperature=False, quality_scan=True,
        )
    except Exception as exc:
        raise QualityReadError("Could not read quality telemetry") from exc
    if df is None or df.empty:
        for link_id in selected_ids:
            result.rejected_reasons[link_id] = "no_influx_data"
        return result

    groups = _endpoint_groups(df)
    for link_id, link in links.items():
        thresholds = _thresholds_for_link(config, link)
        rejected_channels = []
        reason, blocked = _screen_link(
            link, groups, times, interval_minutes, thresholds, rejected_channels
        )
        if reason:
            result.rejected_reasons[link_id] = reason
        else:
            result.accepted_ids.add(link_id)
            if rejected_channels:
                result.rejected_channels[link_id] = tuple(rejected_channels)
            if blocked.any():
                result.blocked_bins[link_id] = times[blocked].values.astype("datetime64[m]").astype(np.int64)

    return result


def _inspection_window(
    config: dict,
    filter_cfg: dict,
    is_historic: bool,
    realtime_timewindow: str,
) -> tuple[datetime, datetime]:
    if is_historic:
        return config["time"]["start"], config["time"]["end"]

    window_name = str(filter_cfg.get("realtime_quality_window", "") or realtime_timewindow)
    delta = REALTIME_WINDOWS.get(window_name)
    if delta is None:
        logger.warning(
            "Unsupported cml_filter.realtime_quality_window=%s; falling back to %s.",
            window_name,
            realtime_timewindow,
        )
        delta = REALTIME_WINDOWS.get(realtime_timewindow, timedelta(days=1))

    end = datetime.now(timezone.utc)
    return end - delta, end


def _ips_for_selected_links(links: dict[int, MwLink], selected_ids: list[int]) -> list[str]:
    ips: set[str] = set()
    for link_id in selected_ids:
        link = links[link_id]
        ips.add(str(link.ip_a))
        ips.add(str(link.ip_b))
    return sorted(ips)


def _thresholds(config: dict) -> dict[str, float | int | bool]:
    cfg = config.get("cml_filter", {})
    return {
        "min_paired_coverage": float(cfg.get("min_paired_coverage", 0.5)),
        "min_hours_per_day": int(cfg.get("min_hours_per_day", 18)),
        "min_clean_day_fraction": float(cfg.get("min_clean_day_fraction", 0.70)),
        "min_sampled_days": int(cfg.get("min_sampled_days", 10)),
        "rx_jump": float(cfg.get("rx_jump", 6)),
        "noisy_jumps": int(cfg.get("noisy_jumps", 4)),
        "max_rx_median_step": float(cfg.get("max_rx_median_step", 2.5)),
        "noisy_fraction": float(cfg.get("noisy_fraction", 0.20)),
        "rx_large_span": float(cfg.get("rx_large_span", 8)),
        "rx_large_fraction": float(cfg.get("rx_large_fraction", 0.50)),
        "rx_flat_fraction": float(cfg.get("rx_flat_fraction", 0.90)),
        "min_endpoint_coverage": float(cfg.get("min_endpoint_coverage", 0.5)),
        "min_channel_coverage": float(cfg.get("min_channel_coverage", 0.5)),
        "min_valid_samples": int(cfg.get("min_valid_samples", 12)),
        "minimum_good_channels": int(cfg.get("minimum_good_channels", 1)),
        "rsl_min_dbm": float(cfg.get("rsl_min_dbm", -120.0)),
        "rsl_max_dbm": float(cfg.get("rsl_max_dbm", 120.0)),
        "effective_rsl_min_dbm": float(cfg.get("effective_rsl_min_dbm", -70.0)),
        "tsl_min_dbm": float(cfg.get("tsl_min_dbm", -20.0)),
        "tsl_max_dbm": float(cfg.get("tsl_max_dbm", 40.0)),
        "trsl_min_db": float(cfg.get("trsl_min_db", 0.0)),
        "trsl_max_db": float(cfg.get("trsl_max_db", 99.0)),
        "min_trsl_p05_p95_range_db": float(cfg.get("min_trsl_p05_p95_range_db", 0.02)),
        "require_tsl": _as_bool(cfg.get("require_tsl", False)),
    }


def _thresholds_for_link(config: dict, link: MwLink) -> dict[str, float | int | bool]:
    thresholds = _thresholds(config)
    tech = str(link.tech).strip()
    if not tech:
        return thresholds

    for section_name in (
        f"cml_filter:{tech}",
        f"cml_filter.technology.{tech}",
        f"technology:{tech}",
    ):
        section = config.get(section_name)
        if not isinstance(section, dict):
            continue
        for key in list(thresholds):
            if key not in section:
                continue
            if key == "require_tsl":
                thresholds[key] = _as_bool(section[key])
            elif isinstance(thresholds[key], int) and not isinstance(thresholds[key], bool):
                thresholds[key] = int(section[key])
            elif isinstance(thresholds[key], bool):
                thresholds[key] = _as_bool(section[key])
            else:
                thresholds[key] = float(section[key])
        break
    return thresholds


def _endpoint_groups(df):
    """Combine complementary fields, never choose between duplicate RX series."""
    df = df.copy()
    df["_time"] = pd.to_datetime(df["_time"], utc=True)
    if "_measurement" not in df:
        raise QualityReadError("Missing measurement name in quality telemetry")
    if "MSE" not in df:
        df["MSE"] = np.nan
    fields = ["rx_power", "tx_power", "MSE"]
    for field in fields:
        df[field] = pd.to_numeric(df[field], errors="coerce")
    keys = ["agent_host", "_measurement"]
    day = (df["_time"] - pd.Timedelta(1, "ns")).dt.floor("D")
    # Mixing model assignments at the same address can cross-pair radios.
    models = df["_measurement"].where(df.rx_power.notna())
    df["ambiguous"] = models.groupby([df.agent_host, day]).transform("nunique") > 1
    if "interface-name" in df:
        ports = df["interface-name"].astype("string").fillna("default").str.lower()
        ports = ports.where(df.rx_power.notna() | df.MSE.notna())
        df["ambiguous"] |= ports.groupby([df[k] for k in keys] + [day]).transform("nunique") > 1

    bins = keys + ["_time"]
    if df.duplicated(bins).any():
        grouped = df.groupby(bins, sort=False)
        duplicated = grouped[fields].transform("count").gt(1).any(axis=1)
        df["ambiguous"] |= duplicated
        df = df.groupby(bins, sort=False, as_index=False).first()
    return {
        (str(ip), str(model)): rows.set_index("_time")
        for (ip, model), rows in df.groupby(keys, sort=False)
    }


def _daily_restrictions(rx, paired, times, thresholds):
    """Screen each endpoint on a complete UTC hour grid, retaining day boundaries."""
    hours = times - pd.Timedelta(hours=1)
    slots = np.arange(len(times)) + hours[0].hour
    days = slots // 24
    shape = (days[-1] + 1, 24)
    enough = thresholds["min_hours_per_day"]
    counts = np.bincount(days, minlength=shape[0])
    joint = np.bincount(days, weights=paired, minlength=shape[0])
    bad_days = (counts == 24) & (joint < enough)
    # Keep useful periods in long historic runs when a fault is temporary.
    blocks = np.array_split(np.arange(len(counts)), int(np.ceil(len(counts) / 31)))
    for side, values in zip("ab", rx):
        matrix = np.full(shape, np.nan)
        matrix.flat[slots] = values
        sampled = np.isfinite(matrix).sum(axis=1) >= enough
        if not sampled.any():
            continue
        good = matrix[sampled]
        steps = np.abs(np.diff(good, axis=1))
        noisy = ((steps >= thresholds["rx_jump"]).sum(axis=1) >= thresholds["noisy_jumps"]) | (
            np.ma.median(np.ma.masked_invalid(steps), axis=1).filled(0)
            > thresholds["max_rx_median_step"]
        )
        bad_days[sampled] |= noisy
        spans = np.nanmax(good, axis=1) - np.nanmin(good, axis=1)
        for block in blocks:
            tested = np.isin(np.flatnonzero(sampled), block)
            if tested.sum() < thresholds["min_sampled_days"]:
                continue
            for reason, flags, limit in (
                ("noisy_rx", noisy, "noisy_fraction"),
                ("wide_rx", spans >= thresholds["rx_large_span"], "rx_large_fraction"),
                ("flat_rx", spans == 0, "rx_flat_fraction"),
            ):
                if flags[tested].mean() >= thresholds[limit]:
                    if len(blocks) == 1:
                        return f"{reason}_ip_{side}", None
                    bad_days[block] = True
                    break
    for block in blocks:
        full = block[counts[block] == 24]
        if len(full) >= 14 and (~bad_days[full]).mean() < thresholds["min_clean_day_fraction"]:
            bad_days[block] = True
    return None, bad_days[days]


def _screen_link(link, groups, times, interval, thresholds, rejected_channels):
    if not link.ip_a or not link.ip_b or link.ip_a == link.ip_b:
        return "invalid_endpoint_pair", None
    if not len(times):
        return "empty_interval", None
    model = str(link.tech).strip()
    rx, tx = [], []
    paired = np.ones(len(times), dtype=bool)
    minimum = min(len(times), thresholds["min_valid_samples"])
    for side, ip in zip("ab", (link.ip_a, link.ip_b)):
        frame = groups.get((str(ip), model))
        if frame is None:
            return f"missing_or_wrong_model_ip_{side}", None
        frame = frame.reindex(times)
        ambiguous = frame.ambiguous.eq(True).to_numpy()
        if ambiguous.any():
            days = (times - pd.Timedelta(1, "ns")).normalize()
            ambiguous = days.isin(days[ambiguous])
            if ambiguous.all():
                return f"ambiguous_series_ip_{side}", None
        raw = frame.rx_power.to_numpy(dtype=float)
        signal = -raw if model in {"summit", "summit_bt"} else raw
        valid = (
            np.isfinite(signal) & ~ambiguous & (signal >= -110) & (signal <= -10)
            & (raw >= thresholds["rsl_min_dbm"]) & (raw <= thresholds["rsl_max_dbm"])
        )
        if model.startswith("ceragon"):
            valid &= (signal > -99) & ~frame.MSE.le(-99).to_numpy()
        if valid.sum() < minimum or valid.mean() < thresholds["min_endpoint_coverage"]:
            return f"low_rx_coverage_ip_{side}", None
        paired &= valid
        rx.append(np.where(valid, signal, np.nan))
        tx.append(frame.tx_power.to_numpy(dtype=float))

    if paired.sum() < minimum or paired.mean() < thresholds["min_paired_coverage"]:
        return "low_paired_coverage", None
    if interval == 60:
        reason, bad = _daily_restrictions(rx, paired, times, thresholds)
        if reason:
            return reason, None
        paired &= ~bad
        if paired.sum() < minimum or paired.mean() < thresholds["min_paired_coverage"]:
            return "insufficient_clean_hours", None

    for channel, (signal, power) in enumerate(zip(rx, reversed(tx))):
        tx_ok = (power >= thresholds["tsl_min_dbm"]) & (power < thresholds["tsl_max_dbm"])
        if not thresholds["require_tsl"]:
            tx_ok |= np.isnan(power)
        loss = np.where(np.isnan(power), 0., power) - signal
        valid = (paired & tx_ok & (signal > thresholds["effective_rsl_min_dbm"])
                 & (loss >= thresholds["trsl_min_db"]) & (loss <= thresholds["trsl_max_db"]))
        if valid.sum() < minimum or valid.mean() < thresholds["min_channel_coverage"]:
            rejected_channels.append(channel)
            continue
        spread = np.ptp(np.percentile(loss[valid], [5, 95]))
        if valid.sum() >= 2 and spread < thresholds["min_trsl_p05_p95_range_db"]:
            rejected_channels.append(channel)
    if 2 - len(rejected_channels) < max(1, thresholds["minimum_good_channels"]):
        return "bad_trsl_quality", None
    return None, ~paired
