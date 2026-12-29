import unittest
from types import SimpleNamespace
from unittest.mock import Mock, patch

import numpy as np
import pandas as pd
import xarray as xr

from telcorain.cml_filter import CmlQualityFilter, QualityReadError
from telcorain.database.influx_manager import InfluxManager
from telcorain.helpers import create_config_dict


class QualityTests(unittest.TestCase):
    def setUp(self):
        self.config = create_config_dict("configs/config.ini.dist")
        self.start = pd.Timestamp("2026-07-01", tz="UTC")
        self.config["time"].update(start=self.start, end=self.start + pd.Timedelta(days=14))
        self.quality = CmlQualityFilter(self.config)
        self.link = SimpleNamespace(tech="ceragon_ip_20", ip_a="a", ip_b="b")
        self.db = Mock()
        self.hours = pd.date_range(self.start, periods=337, freq="h")[1:]
        self.a = pd.DataFrame(dict(
            _time=self.hours, agent_host="a", _measurement=self.link.tech,
            rx_power=-50. + np.arange(336) % 2, tx_power=0., MSE=-35.,
        ))
        self.b = self.a.assign(agent_host="b")

    def scan(self, realtime=False, selection=None):
        self.db.query_units.return_value = pd.concat([self.a, self.b], ignore_index=True)
        with patch("telcorain.cml_filter._inspection_window",
                   return_value=(self.start, self.config["time"]["end"])):
            result = self.quality.inspect_and_filter(
                influx_man=self.db, links={1: self.link, 2: self.link},
                selection=selection or {1: True, 2: False},
                log_run_id="test", is_historic=not realtime, realtime_timewindow="1d",
            )
        self.assertFalse(result[2])
        return result[1]

    def test_summit_magnitudes(self):
        self.link.tech = "summit_bt"
        for df in (self.a, self.b):
            df["_measurement"] = self.link.tech
            df.rx_power = 61. + np.arange(len(df)) % 2
        self.assertTrue(self.scan())
        self.assertTrue(self.db.query_units.call_args.kwargs["quality_scan"])
        self.assertEqual(self.db.query_units.call_args.kwargs["interval"], 60)

    def test_invalid_floor_and_recovery(self):
        self.b.rx_power = -99.
        self.assertFalse(self.scan(True))
        self.assertEqual(self.quality.last_result.rejected_reasons[1], "low_rx_coverage_ip_b")
        self.b.rx_power = self.a.rx_power
        self.assertTrue(self.scan(True, {1: False, 2: False}))

    def test_unlocked_hour_is_masked_at_both_stages(self):
        self.b.loc[0, "MSE"] = -99.
        self.assertTrue(self.scan())
        dates = pd.date_range(self.start.tz_localize(None), periods=8, freq="10min")
        ds = xr.Dataset(coords={"time": dates, "channel_id": ["a", "b"], "cml_id": 1})
        for name in ("R", "rsl", "tsl"):
            ds[name] = (("channel_id", "time"), np.ones((2, 8)))
        ds["rsl"] *= -50.
        self.quality.mask_periods([ds])
        self.quality.mask_periods([ds], after_calculation=True)
        for name in ("R", "rsl", "tsl"):
            np.testing.assert_array_equal(np.isnan(ds[name][0]), [False]+[True]*6+[False])

    def test_repeated_jumps_and_one_fade(self):
        self.a.loc[3, "rx_power"] = -65.
        self.assertTrue(self.scan())
        self.assertFalse(self.quality.last_result.blocked_bins)
        self.a.loc[:23, "rx_power"] = -50. - np.arange(24) % 2 * 8
        self.assertTrue(self.scan())
        self.assertEqual(len(self.quality.last_result.blocked_bins[1]), 24)
        self.a.loc[:71, "rx_power"] = -50. - np.arange(72) % 2 * 8
        self.assertFalse(self.scan())
        self.assertEqual(self.quality.last_result.rejected_reasons[1], "noisy_rx_ip_a")

    def test_no_step_across_gaps_or_midnight(self):
        self.a.rx_power = -50. - (np.arange(336) // 24) % 2 * 10
        self.a.rx_power += (np.arange(336) % 2) * 0.1
        self.a.loc[np.arange(336) % 24 == 12, "rx_power"] = np.nan
        self.assertTrue(self.scan())

    def test_duplicate_or_multiple_ports_exclude_only_affected_days(self):
        self.a["interface-name"] = "radio1"
        self.a.loc[1, "interface-name"] = "radio2"
        self.a = pd.concat([self.a, self.a.iloc[[25]]])
        self.assertTrue(self.scan())
        self.assertEqual(len(self.quality.last_result.blocked_bins[1]), 48)

    def test_no_joint_hours(self):
        self.a = self.a.iloc[:168]
        self.b = self.b.iloc[168:]
        self.assertFalse(self.scan())
        self.assertEqual(self.quality.last_result.rejected_reasons[1], "low_paired_coverage")

    def test_wrong_model(self):
        self.a["_measurement"] = "summit"
        self.assertFalse(self.scan())

    def test_rejected_channel_cannot_bias_mean(self):
        self.a.rx_power = -80. + np.arange(336) % 2
        self.assertTrue(self.scan())
        ds = xr.Dataset({"R": (("channel_id", "time"), [[9.], [1.]])},
                        coords={"channel_id": ["a", "b"], "cml_id": 1})
        self.quality.mask_periods([ds], after_calculation=True)
        self.assertEqual(ds.R.mean().item(), 1.)

    def test_outage_retains_prior_selection(self):
        self.assertTrue(self.scan(True))
        previous = self.quality.last_result
        self.db.query_units.side_effect = TimeoutError
        with self.assertLogs("telcorain", level="ERROR"):
            self.assertTrue(self.scan(True))
        self.assertIs(self.quality.last_result, previous)
        with self.assertRaises(QualityReadError):
            self.scan()

    def test_flux_projection(self):
        manager = InfluxManager.__new__(InfluxManager)
        manager.qapi = Mock()
        manager.BUCKET_INFLUX_DATA = "test"
        manager.qapi.query_data_frame.return_value = self.a.assign(
            Signal=-44., PrijimanaUroven=-87., VysilaciVykon=0.)
        args = dict(ips=["a"], start=self.start, end=self.hours[-1], interval=60)
        data = manager.query_units(**args, quality_scan=True, include_temperature=False)
        flux = manager.qapi.query_data_frame.call_args.args[0]
        self.assertIn("fn: last", flux)
        self.assertIn('"MSE"', flux)
        self.assertTrue((data.rx_power == -44.).all())
        self.assertIn("_measurement", data)
        normal = manager.query_units(**args)
        self.assertIn("fn: mean", manager.qapi.query_data_frame.call_args.args[0])
        self.assertNotIn("MSE", normal)

    def test_new_invalid_samples_are_not_restored_by_interpolation(self):
        self.assertTrue(self.scan())
        ds = xr.Dataset(
            {"rsl": (("channel_id", "time"), [[-50., -99., -50.], [-50., 0., -50.]])},
            coords={"cml_id": 1, "time": pd.date_range("2026-07-16", periods=3, freq="10min")},
        )
        ds["tsl"] = xr.zeros_like(ds.rsl)
        self.quality.mask_periods([ds])
        ds["R"] = xr.ones_like(ds.rsl)
        self.quality.mask_periods([ds], after_calculation=True)
        self.assertTrue(ds.R[:, 1].isnull().all())
        self.assertTrue(ds.R[:, 2].notnull().all())

    def test_short_request_uses_base_step(self):
        self.config["time"]["end"] = self.start + pd.Timedelta(hours=1)
        for df in (self.a, self.b):
            df["_time"] = pd.date_range(self.start, periods=337, freq="10min")[1:]
        self.assertTrue(self.scan())
        self.assertEqual(self.db.query_units.call_args.kwargs["interval"], 10)

    def test_flat_and_persistently_wide_rx(self):
        self.a.rx_power = -50.
        self.assertFalse(self.scan())
        self.assertEqual(self.quality.last_result.rejected_reasons[1], "flat_rx_ip_a")
        self.a.rx_power = -50. - (np.arange(336) % 24) / 2
        self.assertFalse(self.scan())
        self.assertEqual(self.quality.last_result.rejected_reasons[1], "wide_rx_ip_a")
