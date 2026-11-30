"""Egység- és integrációs tesztek a src/preprocessing.py modulhoz.

Futtatás:
    py -m unittest discover -s tests -v
"""

from __future__ import annotations

import unittest
from pathlib import Path

import pandas as pd

from src.database import TABLE_SPECS, EnergyDatabase
from src.preprocessing import (
    ProcessedTable,
    add_estimated_cost,
    add_rolling_features,
    add_time_features,
    clean_timeseries,
    get_daily_peaks,
    get_top_peaks,
    prepare_table,
    records_to_dataframe,
    trim_leading_zeros,
)


class TestRecordsToDataframe(unittest.TestCase):
    def test_valid_records_and_column_filtering(self) -> None:
        records = [
            {"timestamp": "2026-11-15T00:00:00", "energy_kwh": 0.5, "extra": "x"},
            {"timestamp": "2026-11-15T01:00:00", "energy_kwh": 1.25, "extra": "y"},
        ]
        df = records_to_dataframe(records, "energy_kwh")

        self.assertEqual(list(df.columns), ["timestamp", "energy_kwh"])
        self.assertEqual(len(df), 2)
        self.assertTrue(pd.api.types.is_datetime64_any_dtype(df["timestamp"]))
        self.assertTrue(pd.api.types.is_numeric_dtype(df["energy_kwh"]))
        self.assertAlmostEqual(float(df["energy_kwh"].iloc[1]), 1.25)

    def test_empty_records_preserves_schema(self) -> None:
        df = records_to_dataframe([], "power_w")

        self.assertTrue(df.empty)
        self.assertEqual(list(df.columns), ["timestamp", "power_w"])
        self.assertTrue(pd.api.types.is_datetime64_any_dtype(df["timestamp"]))

    def test_missing_column_raises_value_error(self) -> None:
        records = [{"timestamp": "2026-11-15T00:00:00", "power_w": 150}]
        with self.assertRaises(ValueError):
            records_to_dataframe(records, "energy_kwh")

    def test_invalid_values_raise_value_error(self) -> None:
        bad_ts = [{"timestamp": "nem-datum", "energy_kwh": 1.0}]
        bad_val = [{"timestamp": "2026-11-15T00:00:00", "energy_kwh": "abc"}]

        with self.assertRaises(ValueError):
            records_to_dataframe(bad_ts, "energy_kwh")
        with self.assertRaises(ValueError):
            records_to_dataframe(bad_val, "energy_kwh")


class TestCleanTimeseries(unittest.TestCase):
    def test_sorts_deduplicates_and_interpolates_with_freq(self) -> None:
        raw = pd.DataFrame(
            {
                "timestamp": [
                    "2026-11-15T03:00:00",
                    "2026-11-15T00:00:00",
                    "2026-11-15T00:00:00",
                    "2026-11-15T02:00:00",
                ],
                "energy_kwh": [4.0, 1.0, 1.0, None],
            }
        )
        original = raw.copy()

        cleaned = clean_timeseries(
            raw, value_column="energy_kwh", freq="1h", duplicate_keep="last"
        )

        # Bemenet nem változhat
        pd.testing.assert_frame_equal(raw, original)
        self.assertEqual(len(cleaned), 4)
        self.assertEqual(
            list(cleaned["timestamp"]),
            list(pd.date_range("2026-11-15 00:00:00", periods=4, freq="1h")),
        )
        # 00:00=1.0, 03:00=4.0 -> 01:00=2.0, 02:00=3.0
        expected_vals = [1.0, 2.0, 3.0, 4.0]
        for actual, expected in zip(cleaned["energy_kwh"], expected_vals):
            self.assertAlmostEqual(float(actual), expected)

    def test_duplicate_keep_first_vs_last(self) -> None:
        df = pd.DataFrame(
            {
                "timestamp": ["2026-11-15T00:00:00", "2026-11-15T00:00:00"],
                "power_w": [100, 250],
            }
        )
        first_df = clean_timeseries(df, "power_w", duplicate_keep="first")
        last_df = clean_timeseries(df, "power_w", duplicate_keep="last")

        self.assertEqual(int(first_df["power_w"].iloc[0]), 100)
        self.assertEqual(int(last_df["power_w"].iloc[0]), 250)

    def test_leading_nan_is_backfilled(self) -> None:
        df = pd.DataFrame(
            {
                "timestamp": ["2026-11-15T00:00:00", "2026-11-15T01:00:00"],
                "energy_kwh": [None, 2.5],
            }
        )
        cleaned = clean_timeseries(df, "energy_kwh")
        self.assertAlmostEqual(float(cleaned["energy_kwh"].iloc[0]), 2.5)

    def test_empty_dataframe_and_invalid_args(self) -> None:
        empty = records_to_dataframe([], "energy_kwh")
        cleaned = clean_timeseries(empty, "energy_kwh")
        self.assertTrue(cleaned.empty)

        with self.assertRaises(ValueError):
            clean_timeseries(empty, "energy_kwh", duplicate_keep="middle")  # type: ignore[arg-type]


class TestTrimLeadingZeros(unittest.TestCase):
    def test_trims_only_leading_zeros_keeps_middle_zeros(self) -> None:
        df = pd.DataFrame(
            {
                "timestamp": pd.date_range("2026-01-01", periods=5, freq="MS"),
                "energy_kwh": [0.0, 0.0, 12.5, 0.0, 8.0],
            }
        )
        trimmed = trim_leading_zeros(df, "energy_kwh")

        self.assertEqual(list(trimmed["energy_kwh"]), [12.5, 0.0, 8.0])
        self.assertEqual(trimmed["timestamp"].iloc[0], pd.Timestamp("2026-03-01"))

    def test_all_zeros_and_empty_return_empty(self) -> None:
        all_zero = pd.DataFrame(
            {
                "timestamp": pd.date_range("2026-01-01", periods=3, freq="MS"),
                "energy_kwh": [0.0, 0.0, 0.0],
            }
        )
        empty = records_to_dataframe([], "energy_kwh")

        self.assertTrue(trim_leading_zeros(all_zero).empty)
        self.assertTrue(trim_leading_zeros(empty).empty)


class TestAddTimeFeatures(unittest.TestCase):
    def test_intraday_features_and_all_24_hours_napszak(self) -> None:
        # 2026-11-21 szombat (day_of_week=5, is_weekend=True)
        df = pd.DataFrame(
            {"timestamp": pd.date_range("2026-11-21 00:00:00", periods=24, freq="1h")}
        )
        enriched = add_time_features(df, include_intraday=True)

        self.assertTrue((enriched["day_of_week"] == 5).all())
        self.assertTrue(enriched["is_weekend"].all())

        expected_by_hour = {
            **{h: "éjszaka" for h in (*range(0, 6), 22, 23)},
            **{h: "reggel" for h in range(6, 10)},
            **{h: "nappal" for h in range(10, 18)},
            **{h: "este" for h in range(18, 22)},
        }
        for hour, expected_part in expected_by_hour.items():
            actual = enriched.loc[enriched["hour"] == hour, "napszak"].iloc[0]
            self.assertEqual(actual, expected_part, f"Hibás napszak a {hour}. órában")

    def test_non_intraday_omits_hour_and_napszak(self) -> None:
        # 2026-11-16 hétfő (day_of_week=0, is_weekend=False)
        df = pd.DataFrame({"timestamp": [pd.Timestamp("2026-11-16 00:00:00")]})
        enriched = add_time_features(df, include_intraday=False)

        self.assertEqual(int(enriched["day_of_week"].iloc[0]), 0)
        self.assertFalse(bool(enriched["is_weekend"].iloc[0]))
        self.assertNotIn("hour", enriched.columns)
        self.assertNotIn("napszak", enriched.columns)


class TestAddRollingFeatures(unittest.TestCase):
    def test_time_and_int_windows_with_and_without_shift(self) -> None:
        df = pd.DataFrame(
            {
                "timestamp": pd.date_range("2026-11-15 00:00:00", periods=4, freq="1h"),
                "energy_kwh": [1.0, 2.0, 3.0, 100.0],
            }
        )
        no_shift = add_rolling_features(df, "energy_kwh", windows=["3h", 2], shift=0)
        shifted = add_rolling_features(df, "energy_kwh", windows=["3h", 2], shift=1)

        # shift=0: a 3. sor (100.0) benne van a 3 órás átlagban -> (2 + 3 + 100) / 3
        self.assertAlmostEqual(
            float(no_shift["rolling_mean_3h"].iloc[3]), (2.0 + 3.0 + 100.0) / 3
        )
        self.assertAlmostEqual(
            float(no_shift["rolling_mean_2"].iloc[3]), (3.0 + 100.0) / 2
        )

        # shift=1: nincs adatszivárgás -> a 3. sor csak a korábbi sorokból számol
        self.assertTrue(pd.isna(shifted["rolling_mean_3h"].iloc[0]))
        self.assertAlmostEqual(
            float(shifted["rolling_mean_3h"].iloc[3]), (1.0 + 2.0 + 3.0) / 3
        )
        self.assertAlmostEqual(
            float(shifted["rolling_mean_2"].iloc[3]), (2.0 + 3.0) / 2
        )

    def test_invalid_shift_or_window_raises_value_error(self) -> None:
        df = pd.DataFrame(
            {
                "timestamp": pd.date_range("2026-11-15 00:00:00", periods=2, freq="1h"),
                "energy_kwh": [1.0, 2.0],
            }
        )
        with self.assertRaises(ValueError):
            add_rolling_features(df, "energy_kwh", windows=[2], shift=-1)
        with self.assertRaises(ValueError):
            add_rolling_features(df, "energy_kwh", windows=[0])
        with self.assertRaises(ValueError):
            add_rolling_features(df, "energy_kwh", windows=[True])


class TestAddEstimatedCost(unittest.TestCase):
    def test_cost_calculation(self) -> None:
        df = pd.DataFrame({"energy_kwh": [0.0, 2.5, 10.0]})
        result = add_estimated_cost(df, unit_price_ft_per_kwh=36.0)

        self.assertEqual(list(result["estimated_cost_ft"]), [0.0, 90.0, 360.0])

    def test_negative_price_or_missing_energy_column_raises(self) -> None:
        energy_df = pd.DataFrame({"energy_kwh": [1.0]})
        power_df = pd.DataFrame({"power_w": [200]})

        with self.assertRaises(ValueError):
            add_estimated_cost(energy_df, unit_price_ft_per_kwh=-10.0)
        with self.assertRaises(ValueError):
            add_estimated_cost(power_df, unit_price_ft_per_kwh=36.0)


class TestPeakFunctions(unittest.TestCase):
    def test_get_top_peaks_descending_and_tie_break(self) -> None:
        df = pd.DataFrame(
            {
                "timestamp": pd.date_range("2026-11-15 00:00:00", periods=4, freq="1h"),
                "power_w": [100, 300, 200, 300],
            }
        )
        top2 = get_top_peaks(df, "power_w", top_n=2)

        self.assertEqual(list(top2["power_w"]), [300, 300])
        # Holtversenynél a korábbi időpont kerül előre
        self.assertEqual(top2["timestamp"].iloc[0], pd.Timestamp("2026-11-15 01:00:00"))
        self.assertEqual(top2["timestamp"].iloc[1], pd.Timestamp("2026-11-15 03:00:00"))

    def test_get_top_peaks_invalid_n_raises(self) -> None:
        df = records_to_dataframe([], "power_w")
        with self.assertRaises(ValueError):
            get_top_peaks(df, "power_w", top_n=0)

    def test_get_daily_peaks_finds_max_and_timestamp_per_day(self) -> None:
        df = pd.DataFrame(
            {
                "timestamp": [
                    "2026-11-15T08:00:00",
                    "2026-11-15T19:00:00",
                    "2026-11-16T06:00:00",
                    "2026-11-16T14:00:00",
                ],
                "power_w": [150, 420, 310, 200],
            }
        )
        daily = get_daily_peaks(df, "power_w")

        self.assertEqual(list(daily.columns), ["date", "peak_timestamp", "power_w"])
        self.assertEqual(len(daily), 2)
        self.assertEqual(int(daily["power_w"].iloc[0]), 420)
        self.assertEqual(
            daily["peak_timestamp"].iloc[0], pd.Timestamp("2026-11-15 19:00:00")
        )
        self.assertEqual(int(daily["power_w"].iloc[1]), 310)
        self.assertEqual(
            daily["peak_timestamp"].iloc[1], pd.Timestamp("2026-11-16 06:00:00")
        )

    def test_get_daily_peaks_empty_dataframe(self) -> None:
        empty = records_to_dataframe([], "power_w")
        daily = get_daily_peaks(empty, "power_w")

        self.assertTrue(daily.empty)
        self.assertEqual(list(daily.columns), ["date", "peak_timestamp", "power_w"])


class TestPrepareTable(unittest.TestCase):
    def test_unknown_table_raises_value_error(self) -> None:
        empty = records_to_dataframe([], "energy_kwh")
        with self.assertRaises(ValueError):
            prepare_table(empty, "nem_letezo_tabla")

    def test_empty_dataframe_pipeline(self) -> None:
        empty = records_to_dataframe([], "energy_kwh")
        result = prepare_table(empty, "energy_hourly", unit_price_ft_per_kwh=36.0)

        self.assertIsInstance(result, ProcessedTable)
        self.assertTrue(result.df.empty)
        self.assertTrue(result.top_peaks.empty)
        self.assertIsNotNone(result.daily_peaks)
        assert result.daily_peaks is not None
        self.assertTrue(result.daily_peaks.empty)

    def test_integration_with_real_energy_db(self) -> None:
        db_path = Path("data/energy.db")
        if not db_path.exists():
            self.skipTest("A data/energy.db adatbázis nem található.")

        db = EnergyDatabase(db_path)
        for table_name, spec in TABLE_SPECS.items():
            raw_df = records_to_dataframe(db.query_range(table_name), spec.value_column)
            snapshot = raw_df.copy()

            result = prepare_table(
                raw_df, table_name=table_name, unit_price_ft_per_kwh=36.0
            )

            # Az eredeti DataFrame nem módosulhat
            pd.testing.assert_frame_equal(raw_df, snapshot)
            self.assertEqual(result.table_name, table_name)
            self.assertEqual(result.value_column, spec.value_column)
            self.assertFalse(result.df.empty)
            self.assertFalse(result.top_peaks.empty)

            if table_name == "energy_monthly":
                self.assertTrue((result.df["energy_kwh"] > 0).all())
                self.assertNotIn("hour", result.df.columns)
                self.assertIn("estimated_cost_ft", result.df.columns)
                self.assertIsNone(result.daily_peaks)
            elif table_name == "energy_daily":
                self.assertIn("rolling_mean_7D", result.df.columns)
                self.assertIn("estimated_cost_ft", result.df.columns)
                self.assertNotIn("hour", result.df.columns)
                self.assertIsNone(result.daily_peaks)
            elif table_name == "energy_hourly":
                self.assertIn("hour", result.df.columns)
                self.assertIn("napszak", result.df.columns)
                self.assertIn("rolling_mean_3h", result.df.columns)
                self.assertIn("estimated_cost_ft", result.df.columns)
                self.assertIsNotNone(result.daily_peaks)
            else:  # power_5min, power_hourly
                self.assertIn("hour", result.df.columns)
                self.assertIn("napszak", result.df.columns)
                self.assertNotIn("estimated_cost_ft", result.df.columns)
                self.assertIsNotNone(result.daily_peaks)


if __name__ == "__main__":
    unittest.main()
