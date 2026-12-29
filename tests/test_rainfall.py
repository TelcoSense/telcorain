import json
import tempfile
import unittest
from datetime import datetime, timezone
from pathlib import Path
from unittest.mock import Mock, patch

import numpy as np
import xarray as xr
import pandas as pd

from telcorain.dataprocessing import load_data_from_influxdb
from telcorain.procedures.rain.temperature_compensation import apply_temperature_correction
from telcorain.procedures.wet_dry import cnn_resample

from telcorain.calculation import Calculation
from telcorain.helpers import create_config_dict
from telcorain.procedures.exceptions import ProcessingException
from telcorain.procedures.rain.rainfields_generation import generate_rainfields
from telcorain.procedures.rain.rain_calculation import get_rain_rates
from telcorain.writer import Writer


def link(minutes, rates, cid=1):
    return xr.Dataset(
        {"R": (("channel_id", "time"), np.atleast_2d(np.asarray(rates, float)))},
        coords=dict(
            cml_id=cid, channel_id=np.arange(np.atleast_2d(rates).shape[0]),
            time=np.datetime64("2025-01-01", "ns") + np.array(minutes, dtype="timedelta64[m]"),
            site_a_latitude=50., site_b_latitude=50.,
            site_a_longitude=14., site_b_longitude=14.,
        ),
    )


class RainfallTests(unittest.TestCase):
    def setUp(self):
        self.cfg = create_config_dict(path="configs/config_pycomlink_example.ini", format=True)
        self.cfg["limits"] = dict(x_min=14., x_max=14.2, y_min=50., y_max=50.2)
        self.cfg["interp"].update(use_mercator=False, interp_res=0.1, idw_chunk_rows=1)

    def test_realtime_waits_for_closed_bucket(self):
        self.cfg["time"]["output_step"] = 30
        first = link([0, 10, 20, 30, 40], [99, 1, 2, 3, 4])
        grids, _, ds, *_, cursor = generate_rainfields([first], self.cfg, [])
        self.assertEqual(len(grids), 1)
        self.assertEqual(cursor, first.time.values[3])
        self.assertAlmostEqual(ds.R.item(), 2)
        second = link(range(0, 61, 10), [99, 1, 2, 3, 4, 5, 6])
        grids, _, ds, *_ = generate_rainfields([second], self.cfg, [], last_time=cursor)
        self.assertEqual(len(grids), 1)
        self.assertAlmostEqual(ds.R_hour_sum.item(), 3.5)

    def test_gap_and_missing_are_distinct_from_dry(self):
        times = [10, 20, 30, 40, 50, 60, 130]
        rates = [[6]*6 + [0], [12]*6 + [0]]
        data = [link(times, rates), link(times, [np.nan]*7, 2)]
        self.cfg["setting"]["dry_as_nan"] = True
        _, sums, ds, *_ = generate_rainfields(data, self.cfg, [], is_historic=True)
        np.testing.assert_allclose(ds.R_hour_sum[0], [np.nan]*5 + [9, 0])
        self.assertTrue(np.isnan(ds.R_hour_sum[1]).all())
        self.assertTrue(np.isnan(sums[-1]).all())
        self.assertAlmostEqual(sums[5][0, 0], 9)

    def test_streaming_matches_full_grids(self):
        data = [link(range(10, 81, 10), range(8))]
        full = generate_rainfields(data, self.cfg, [], is_historic=True)
        batches = []
        generate_rainfields(data, self.cfg, [], is_historic=True, historic_flush_every=3,
                            historic_flush_callback=lambda **kw: batches.append(kw))
        self.assertEqual([len(b["rain_grids"]) for b in batches], [3, 3, 2])
        for i, key in enumerate(("rain_grids", "rain_grids_sum")):
            np.testing.assert_allclose(np.concatenate([b[key] for b in batches]), full[i])
        xr.testing.assert_equal(xr.concat([b["calc_dataset"] for b in batches], dim="time", data_vars="minimal"), full[2])

    def test_json_only_and_influx(self):
        data = [link(range(10, 61, 10), [6]*6)]
        grids, sums, ds, x, y = generate_rainfields(data, self.cfg, [], is_historic=True)
        with tempfile.TemporaryDirectory() as root:
            self.cfg["directories"].update(save_web=False, save_raw=False, outputs_json=root,
                                            outputs_sum_json=root + "/sum")
            self.cfg["hour_sum"]["write_influx_sum"] = True
            db = Mock()
            writer = Writer(db, True, self.cfg, since_time=datetime(2025, 1, 1, 0, 40, tzinfo=timezone.utc))
            writer.push_results(grids, x, y, ds, sums)
            self.assertEqual(len(list(Path(root).rglob("*.json"))), 12)
            self.assertFalse(list(Path(root).rglob("*.png")))
            payload = json.loads((Path(root) / "sum/2025-01-01_0100.json").read_text())
            self.assertEqual(payload["cml_rain_true"], [1])
            self.assertEqual([len(c.args[0]) for c in db.write_points.call_args_list], [2, 1])

    def test_first_writes_all_closed_intervals_then_realtime_uses_cutoff(self):
        from run_cli import TelcorainCLI

        cli = TelcorainCLI.__new__(TelcorainCLI)
        cli.config = self.cfg
        cli.config["setting"]["write_influx_intensities"] = True
        cli.config["hour_sum"]["write_influx_sum"] = False
        cli.config["time"].update(step=5, output_step=10)
        cli.influx_man = Mock()
        cli.logger = Mock()
        cli._print_init_log_info = Mock()
        cli._load_realtime_metadata = Mock(return_value={})
        cli._cleanup_old_files = Mock(return_value=(0, 0))
        now = datetime(2025, 1, 1, 0, 45, tzinfo=timezone.utc)
        cli._get_times = Mock(return_value=(now, now, now.replace(minute=35)))
        samples = link(range(5, 46, 5), range(1, 10))
        grids, sums, ds, x, y, *_ = generate_rainfields([samples], self.cfg, [])
        calc = Mock(last_time=None, rain_grids=grids, rain_grids_sum=sums,
                    calc_data_steps=ds, x_grid=x, y_grid=y)
        write = cli.influx_man.write_points

        def timestamps():
            return [int(point.to_line_protocol().split()[-1])
                    for call in write.call_args_list for point in call.args[0]]

        expected = [int(now.replace(minute=m).timestamp()) for m in (10, 20, 30, 40)]
        with patch("run_cli.Calculation", return_value=calc), \
                patch.object(Writer, "_write_raingrids"), \
                patch.object(Writer, "_write_sum_raingrids"), \
                patch.object(Writer, "INFLUX_BATCH_SIZE", 3):
            cli._run_single_start("7d")
            self.assertEqual(timestamps(), expected)
            self.assertEqual([len(c.args[0]) for c in write.call_args_list], [3, 1])
            write.reset_mock()
            writer = Writer(cli.influx_man, True, self.cfg, realtime_output=True)
            cli._run_iteration(calc, "4h", writer)
            self.assertEqual(timestamps(), expected[-1:])
            write.reset_mock()
            calc.last_time = ds.time.values[1]
            cli._run_iteration(calc, "4h", writer)
            self.assertEqual(timestamps(), expected[2:])

    def test_failed_realtime_iteration_clears_previous_results(self):
        calc = Calculation(Mock(), {}, {}, self.cfg)
        calc.rain_grids = [np.ones((2, 2))]
        calc.calc_data_steps = link([10], [2])
        with patch("telcorain.calculation.load_calc_data_for_source", side_effect=ProcessingException):
            calc.run()
        self.assertIsNone(calc.calc_data_steps)
        self.assertEqual(calc.rain_grids, [])

    def test_no_waa_retains_attenuation_and_missing_values(self):
        self.cfg["waa"]["waa_method"] = "none"
        ds = link(range(10, 121, 10), [0]*12).assign_coords(
            length=2., frequency=23., polarization="V")
        for key in ("tsl", "temperature_rx", "temperature_tx"):
            ds[key] = xr.zeros_like(ds.R)
        ds["rsl"] = (("channel_id", "time"), [[-40.]*10 + [-45., np.nan]])
        result = get_rain_rates([ds], self.cfg, [])[0]
        self.assertGreater(result.R.values[0, 10], 0)
        self.assertTrue(np.isnan(result.R.values[0, 11]))

    def test_independent_startup_and_retention(self):
        from run_cli import TelcorainCLI, retention_delta
        from datetime import timedelta

        cli = TelcorainCLI.__new__(TelcorainCLI)
        cli.config = {"data_source": {"mode": "influx"},
                      "realtime": {"retention_window": "90d", "startup_window": "2d"}}
        cli._run_single_start = Mock()
        cli._run_realtime_loop = Mock()
        cli.run(first=True)
        self.assertEqual(cli._run_single_start.call_args.kwargs["realtime_window"], "2d")
        del cli.config["realtime"]["startup_window"]
        cli.run(first=True)
        self.assertEqual(cli._run_single_start.call_args.kwargs["realtime_window"], "7d")
        self.assertEqual(retention_delta("90d"), timedelta(days=90))
        with self.assertRaises(ValueError):
            retention_delta("0d")

    def test_realtime_output_rollover_and_cleanup(self):
        from run_cli import TelcorainCLI

        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            dirs = self.cfg["directories"]
            dirs.update(output_root=tmp, save_web=True, save_raw=True)
            data = [link(range(10, 61, 10), [6]*6)]
            grids, sums, ds, x, y = generate_rainfields(data, self.cfg, [], is_historic=True)
            ds = ds.assign_coords(time=ds.time - np.timedelta64(30, "m"))
            writer = Writer(Mock(), False, self.cfg, realtime_output=True)
            writer.push_results(grids, x, y, ds, sums)
            for product, suffix in (("outputs_web", "png"), ("outputs_raw", "npy"),
                                    ("outputs_json", "json"), ("outputs_sum", "png"),
                                    ("outputs_sum_json", "json")):
                base = root / dirs[product]
                for day, stamp in (("2024-12/31", "2024-12-31_2350"),
                                   ("2025-01/01", "2025-01-01_0000")):
                    files = list((base / day).glob(f"{stamp}*.{suffix}"))
                    self.assertEqual(len(files), 1, (product, day))
                    if suffix == "json":
                        self.assertEqual(json.loads(files[0].read_text())["utc"], stamp)

            # Replaying a rolling window must find already saved intensity maps.
            with patch("telcorain.writer.rain_to_rgba") as render:
                writer.push_results(grids, x, y, ds, sums)
                render.assert_not_called()

            cli = TelcorainCLI.__new__(TelcorainCLI)
            cli.config = dict(self.cfg, realtime={"retention_window": "1h"})
            removed, kept = cli._cleanup_old_files(datetime(2025, 1, 1, 1, tzinfo=timezone.utc))
            self.assertEqual((removed, kept), (4, 8))
            self.assertEqual(len(list(root.rglob("*.json"))), 12)

    def test_web_warmup_and_czech_mask(self):
        with tempfile.TemporaryDirectory() as root:
            self.cfg["user_info"] = {
                k: str(Path(root) / k) for k in (
                    "output_dir_int", "output_dir_int_json", "output_dir_sum", "output_dir_sum_json"
                )
            }
            self.cfg["time"]["start"] = datetime(2025, 1, 1, 0, 30, tzinfo=timezone.utc)
            self.cfg["rendering"].update(is_crop_enabled=True, geojson_file="czechia.json")
            self.cfg["historic"]["flush_every_timesteps"] = 2
            writer = Writer(Mock(), False, self.cfg, is_web=True)
            data = [link(range(10, 61, 10), [6]*6)]
            calc = Calculation(Mock(), {}, {}, self.cfg, is_historic=True)
            bundle = Mock(calc_data=data, ips=[], links={}, selection={})
            with patch("telcorain.calculation.load_calc_data_for_source", return_value=bundle), \
                    patch("telcorain.calculation.rain_calculation.get_rain_rates", return_value=data):
                writer.write_historic_run(calc)
            self.assertTrue(writer.static_mask.all())
            self.assertEqual(len(list(Path(root).rglob("*.png"))), 8)
            self.assertTrue((Path(root) / "output_dir_int_json/2025-01-01_0030.json").exists())

    def test_config_preserves_utc_instant(self):
        with tempfile.TemporaryDirectory() as root:
            path = Path(root) / "sample.ini"
            path.write_text("[time]\nstart=2025-01-01T01:00:00+01:00\nend=2025-01-01T02:00:00Z")
            cfg = create_config_dict(str(path))
            self.assertEqual(cfg["time"]["start"], datetime(2025, 1, 1, tzinfo=timezone.utc))
            self.assertEqual(cfg["time"]["end"].hour, 2)

    def test_influx_requests_temperatures_and_base_step_warmup(self):
        db = Mock()
        db.query_units.return_value = pd.DataFrame({"agent_host": ["a"]})
        links = {i: Mock(ip_a="a", ip_b="b") for i in [1, 2]}
        self.cfg["temp"]["is_temp_filtered"] = True
        self.cfg["time"]["output_step"] = 30
        _, missing, _, _ = load_data_from_influxdb(db, self.cfg, {1: True, 2: True}, links)
        self.assertEqual(missing, [1, 2])
        self.assertTrue(db.query_units.call_args.kwargs["include_temperature"])
        self.assertEqual(db.query_units.call_args.kwargs["rolling_values"], 16)

    def test_temperature_uses_finite_pairs(self):
        ds = link([10, 20, 30], [[1]*3, [1]*3])
        ds["temperature_tx"] = (ds.R.dims, [[np.nan, 21., 23.]]*2)
        ds["trsl"] = (ds.R.dims, [[41., 42., 46.]]*2)
        cfg = self.cfg["temp"]
        cfg["is_temp_filtered"] = True
        self.assertFalse(apply_temperature_correction(ds, cfg))
        cfg.update(is_temp_filtered=False, is_temp_compensated=True)
        self.assertTrue(apply_temperature_correction(ds, cfg))
        np.testing.assert_allclose(ds.trsl, [[41, 42, 42]]*2)

    def test_cnn_interval_end_alignment(self):
        df = pd.DataFrame({"time": pd.date_range("2025-01-01 00:00:30", periods=120, freq="30s")})
        target = link(range(10, 61, 10), [0]*6).time
        with patch.object(cnn_resample, "_preprocess_keep_time", return_value=df), \
                patch.object(cnn_resample, "cnn_infer_only", return_value=np.array([1., 0.])):
            wet = cnn_resample.compute_wet_mask_10min_from_30s(None, target, model_param_dir="")
        np.testing.assert_array_equal(wet, [1, 1, 1, 0, 0, 0])

    def test_bundled_cnn_runs_on_two_channels(self):
        ds = link(range(80), [[0]*80]*2)
        ds = ds.assign_coords(time=pd.date_range("2025-01-01 00:00:30", periods=80, freq="30s"))
        for key in ("tsl", "temperature_rx", "temperature_tx"):
            ds[key] = xr.zeros_like(ds.R)
        ds["rsl"] = (ds.R.dims, np.random.default_rng(42).normal(-40, 1, (2, 80)))
        wet = cnn_resample.compute_wet_mask_10min_from_30s(
            ds, ds.time[19::20], model_param_dir=self.cfg["wet_dry"]["cnn_model_name"],
            fillna_dry=False,
        )
        self.assertEqual(len(wet), 4)
        self.assertTrue(np.isnan(wet[0]))
        self.assertTrue(np.isfinite(wet[1:]).all())

    def test_hourly_input_does_not_shift_and_replay_is_empty(self):
        self.cfg["time"].update(step=60, output_step=60)
        data = [link([60, 120], [1, 2])]
        _, _, ds, *_, cursor = generate_rainfields(data, self.cfg, [])
        np.testing.assert_array_equal(ds.time, data[0].time)
        np.testing.assert_allclose(ds.R_hour_sum, [[1, 2]])
        grids, sums, ds, *_, end = generate_rainfields(data, self.cfg, [], last_time=cursor)
        self.assertEqual((grids, sums, ds.time.size, end), ([], [], 0, cursor))

    def test_no_complete_output_yet(self):
        self.cfg["time"]["output_step"] = 60
        data = [link([10, 20], [1, 2])]
        grids, sums, ds, *_, cursor = generate_rainfields(data, self.cfg, [])
        self.assertEqual((grids, sums, ds.time.size, cursor), ([], [], 0, None))
