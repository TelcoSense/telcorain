"""Replay the June 2026 RX/MSE example from a local cml_data_analysis checkout."""

import argparse
from collections import Counter
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock

import numpy as np
import pandas as pd

from telcorain.cml_filter import inspect_cml_quality
from telcorain.helpers import create_config_dict


START = "2026-06-22"
MIDDLE = "2026-06-29"
STOP = "2026-07-06"


def read_week(path):
    data = pd.read_csv(path)
    signal = data.model.isin(["ceragon_ip_20", "ceragon_ip_50"])
    rx = (signal & data.field.eq("Signal")) | (~signal & data.field.eq("PrijimanaUroven"))
    data = data.loc[rx | data.field.eq("MSE")].copy()
    # The cache stores observation times, Flux labels the end of each hour.
    times = pd.to_datetime(data.utc, utc=True, format="ISO8601")
    return pd.DataFrame({
        "_time": times.dt.floor("h") + pd.Timedelta(hours=1),
        "_measurement": data.model,
        "agent_host": data.ip,
        "interface-name": data.port,
        "rx_power": data.value.where(data.field.ne("MSE")),
        "MSE": data.value.where(data.field.eq("MSE")),
        "tx_power": np.nan,
    })


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--analysis", type=Path, default=Path("../cml_data_analysis"))
    parser.add_argument("--config", default="configs/config.ini.dist")
    args = parser.parse_args()
    outputs = args.analysis / "outputs"
    inventory = pd.read_csv(outputs / "history_2025-12-24_2026-12-24/link_intervals.csv")
    stable = inventory.loc[
        (inventory.start <= START) & (inventory.stop >= STOP)
        & inventory.pairing.eq("supported")
    ]
    if stable.empty or not stable.link_id.is_unique:
        raise ValueError("Expected one stable inventory assignment per selected link")
    folder = outputs / "filter/samples"
    db = Mock()
    db.query_units.return_value = pd.concat([
        read_week(folder / f"{START}_{MIDDLE}.csv.gz"),
        read_week(folder / f"{MIDDLE}_{STOP}.csv.gz"),
    ], ignore_index=True)
    config = create_config_dict(args.config)
    config["time"].update(start=pd.Timestamp(START, tz="UTC"), end=pd.Timestamp(STOP, tz="UTC"))
    print(f"RX/MSE replay, no TX data, UTC [{START}, {STOP})")
    for model in ("expected", "observed_A"):
        links = {
            row.link_id: SimpleNamespace(ip_a=row.ip_A, ip_b=row.ip_B, tech=getattr(row, model))
            for row in stable.itertuples()
        }
        result = inspect_cml_quality(
            influx_man=db, config=config, links=links, log_run_id="offline",
            is_historic=True, realtime_timewindow="1d",
        )
        print(f"{model} accepted {len(result.accepted_ids)}/{result.inspected_count}, "
              f"{len(result.blocked_bins)} with masked periods, "
              f"{len(result.rejected_channels)} with a rejected direction")
        print(dict(Counter(result.rejected_reasons.values())))


if __name__ == "__main__":
    main()
