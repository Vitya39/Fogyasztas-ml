"""Egység- és integrációs tesztek a src/ml_models.py modulhoz.

Futtatás olvasható magyar riporttal:
    py tests/test_ml_models.py

Futtatás az összes teszttel (unittest):
    py -m unittest discover -s tests -v
"""

from __future__ import annotations

import sys
import traceback
import unittest
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

import numpy as np
import pandas as pd

from src.database import TABLE_SPECS, EnergyDatabase
from src.ml_models import (
    AnomalyResult,
    ClusteringResult,
    ForecastMetrics,
    ForecastResult,
    MIN_ANOMALY_ROWS,
    add_lag_features,
    cluster_consumption,
    detect_anomalies,
    evaluate_forecast,
    train_and_forecast,
)
from src.preprocessing import add_estimated_cost, prepare_table, records_to_dataframe


class TestClusterConsumption(unittest.TestCase):
    def test_synthetic_clustering_orders_clusters_and_preserves_input(self) -> None:
        """A K-Means klasztereket átlag szerint rendezi, számolja a Silhouette-t, és nem módosítja a bemenetet."""
        values = [1.0, 1.1, 0.9, 1.05, 0.95, 2.5, 2.6, 2.4, 2.55, 2.45, 4.5, 4.6, 4.4, 4.55, 4.45]
        df = pd.DataFrame(
            {
                "timestamp": pd.date_range("2026-10-01", periods=len(values), freq="1D"),
                "energy_kwh": values,
                "is_weekend": [i % 7 >= 5 for i in range(len(values))],
                "rolling_mean_7D": values,
            }
        )
        snapshot = df.copy()

        result = cluster_consumption(df, "energy_daily", n_clusters=3)

        self.assertIsInstance(result, ClusteringResult)
        pd.testing.assert_frame_equal(df, snapshot)
        self.assertEqual(result.n_clusters, 3)
        self.assertGreaterEqual(result.silhouette_score, -1.0)
        self.assertLessEqual(result.silhouette_score, 1.0)
        self.assertEqual(
            list(result.cluster_summary.columns),
            ["cluster", "cluster_label", "count", "mean", "min", "max"],
        )
        means = result.cluster_summary["mean"].tolist()
        self.assertEqual(means, sorted(means))
        self.assertEqual(
            list(result.cluster_summary["cluster_label"]),
            ["alacsony", "átlagos", "magas"],
        )
        self.assertIn("cluster", result.df.columns)
        self.assertIn("cluster_label", result.df.columns)

    def test_custom_cluster_counts_labels_and_fallback(self) -> None:
        """Egyedi klaszterszámoknál (2 és 5) a megfelelő vagy tartalék címkéket adja."""
        df = pd.DataFrame(
            {
                "timestamp": pd.date_range("2026-10-01", periods=10, freq="1D"),
                "energy_kwh": [0.5, 0.7, 1.2, 1.5, 2.1, 2.4, 3.0, 3.3, 4.1, 4.5],
            }
        )

        res2 = cluster_consumption(df, "energy_daily", n_clusters=2)
        self.assertEqual(list(res2.cluster_summary["cluster_label"]), ["alacsony", "magas"])

        res5 = cluster_consumption(df, "energy_daily", n_clusters=5)
        self.assertEqual(
            list(res5.cluster_summary["cluster_label"]),
            [f"klaszter_{i}" for i in range(1, 6)],
        )

    def test_iqr_outlier_is_marked_separately_and_does_not_skew_clusters(self) -> None:
        """A kiugró értéket külön 'kiugró' (cluster=-1) címkével jelöli, és nem torzítja a klasztereket."""
        values = [1.0, 1.05, 0.95, 1.1, 2.0, 2.05, 1.95, 2.1, 3.0, 3.05, 2.95, 3.1, 12.0]
        df = pd.DataFrame(
            {
                "timestamp": pd.date_range("2026-10-01", periods=len(values), freq="1D"),
                "energy_kwh": values,
            }
        )

        res = cluster_consumption(df, "energy_daily", n_clusters=3, mark_outliers=True)
        self.assertEqual(res.feature_columns, ("energy_kwh",))
        outlier_rows = res.df.loc[res.df["cluster"] == -1]
        self.assertEqual(len(outlier_rows), 1)
        self.assertAlmostEqual(float(outlier_rows["energy_kwh"].iloc[0]), 12.0)
        self.assertEqual(outlier_rows["cluster_label"].iloc[0], "kiugró")
        self.assertEqual(
            list(res.cluster_summary["cluster_label"]),
            ["alacsony", "átlagos", "magas", "kiugró"],
        )

        res_no_outlier = cluster_consumption(
            df, "energy_daily", n_clusters=3, mark_outliers=False
        )
        self.assertNotIn(-1, set(res_no_outlier.df["cluster"]))

    def test_clustering_validation_errors(self) -> None:
        """Konstans adat, kevés sor, hibás klaszterszám és szöveges oszlop esetén ValueError-t dob."""
        const_df = pd.DataFrame(
            {
                "timestamp": pd.date_range("2026-11-01", periods=10, freq="1D"),
                "energy_kwh": [2.5] * 10,
            }
        )
        small_df = pd.DataFrame(
            {
                "timestamp": pd.date_range("2026-11-01", periods=3, freq="1D"),
                "energy_kwh": [1.0, 2.0, 3.0],
            }
        )
        napszak_df = pd.DataFrame(
            {
                "timestamp": pd.date_range("2026-11-01", periods=6, freq="1h"),
                "energy_kwh": [0.1, 0.2, 0.3, 0.4, 0.5, 0.6],
                "napszak": ["éjszaka", "reggel", "nappal", "nappal", "este", "éjszaka"],
            }
        )

        with self.assertRaises(ValueError):
            cluster_consumption(const_df, "energy_daily", n_clusters=3)
        with self.assertRaises(ValueError):
            cluster_consumption(small_df, "energy_daily", n_clusters=3)
        with self.assertRaises(ValueError):
            cluster_consumption(small_df, "energy_daily", n_clusters=1)
        with self.assertRaises(ValueError):
            cluster_consumption(small_df, "energy_daily", n_clusters=True)  # type: ignore[arg-type]
        with self.assertRaises(ValueError):
            cluster_consumption(napszak_df, "energy_hourly", feature_columns=["napszak"])
        with self.assertRaises(ValueError):
            cluster_consumption(small_df, "ismeretlen_tabla")


class TestDetectAnomalies(unittest.TestCase):
    def test_detects_clear_outlier_and_preserves_input(self) -> None:
        """Az Isolation Forest megtalálja a kiugró értéket, típusosan jelöli, és nem módosítja a bemenetet."""
        timestamps = pd.date_range("2026-11-15 00:00:00", periods=24, freq="1h")
        values = [0.12 if i != 3 else 3.50 for i in range(24)]
        df = pd.DataFrame(
            {
                "timestamp": timestamps,
                "energy_kwh": values,
                "hour": timestamps.hour,
                "is_weekend": [True] * 24,
            }
        )
        snapshot = df.copy()

        result = detect_anomalies(df, "energy_hourly", contamination=0.05)

        self.assertIsInstance(result, AnomalyResult)
        pd.testing.assert_frame_equal(df, snapshot)
        self.assertTrue(pd.api.types.is_bool_dtype(result.df["is_anomaly"]))
        self.assertTrue(pd.api.types.is_float_dtype(result.df["anomaly_score"]))
        self.assertGreaterEqual(result.anomaly_count, 1)
        outlier_row = result.df.loc[result.df["energy_kwh"] == 3.50]
        self.assertTrue(bool(outlier_row["is_anomaly"].iloc[0]))

    def test_anomaly_validation_errors(self) -> None:
        """Hibás contamination, túl kevés sor és nem numerikus jellemző esetén ValueError-t dob."""
        df = pd.DataFrame(
            {
                "timestamp": pd.date_range("2026-11-15 00:00:00", periods=10, freq="1h"),
                "energy_kwh": [0.1 * i for i in range(1, 11)],
                "napszak": ["reggel"] * 10,
            }
        )
        too_small = df.iloc[: MIN_ANOMALY_ROWS - 1].copy()

        with self.assertRaises(ValueError):
            detect_anomalies(df, "energy_hourly", contamination=0.0)
        with self.assertRaises(ValueError):
            detect_anomalies(df, "energy_hourly", contamination=0.6)
        with self.assertRaises(ValueError):
            detect_anomalies(df, "energy_hourly", contamination=True)  # type: ignore[arg-type]
        with self.assertRaises(ValueError):
            detect_anomalies(too_small, "energy_hourly")
        with self.assertRaises(ValueError):
            detect_anomalies(df, "energy_hourly", feature_columns=["napszak"])
        with self.assertRaises(ValueError):
            detect_anomalies(df, "ismeretlen_tabla")


class TestAddLagFeatures(unittest.TestCase):
    def test_sorts_chronologically_and_creates_lags(self) -> None:
        """Időrendbe rendezés után pontos lag oszlopokat készít a bemenet módosítása nélkül."""
        df = pd.DataFrame(
            {
                "timestamp": ["2026-11-03", "2026-11-01", "2026-11-02"],
                "energy_kwh": [30.0, 10.0, 20.0],
            }
        )
        snapshot = df.copy()

        lagged = add_lag_features(df, "energy_kwh", lags=[1, 2])

        pd.testing.assert_frame_equal(df, snapshot)
        self.assertTrue(pd.isna(lagged["lag_1"].iloc[0]))
        self.assertAlmostEqual(float(lagged["lag_1"].iloc[1]), 10.0)
        self.assertAlmostEqual(float(lagged["lag_1"].iloc[2]), 20.0)
        self.assertAlmostEqual(float(lagged["lag_2"].iloc[2]), 10.0)

    def test_lag_validation_errors(self) -> None:
        """Üres, nulla, negatív vagy logikai lag értékeknél, illetve hiányzó oszlopnál ValueError-t dob."""
        df = pd.DataFrame(
            {
                "timestamp": pd.date_range("2026-11-01", periods=3, freq="1D"),
                "energy_kwh": [1.0, 2.0, 3.0],
            }
        )
        with self.assertRaises(ValueError):
            add_lag_features(df, "energy_kwh", lags=[])
        with self.assertRaises(ValueError):
            add_lag_features(df, "energy_kwh", lags=[0])
        with self.assertRaises(ValueError):
            add_lag_features(df, "energy_kwh", lags=[-2])
        with self.assertRaises(ValueError):
            add_lag_features(df, "energy_kwh", lags=[True])
        with self.assertRaises(ValueError):
            add_lag_features(df, "power_w", lags=[1])


class TestEvaluateForecast(unittest.TestCase):
    def test_calculates_exact_mae_and_rmse(self) -> None:
        """Pontosan számítja az előrejelzési MAE és RMSE hibametrikákat."""
        metrics = evaluate_forecast([1.0, 2.0, 3.0], [1.0, 3.0, 3.0])

        self.assertIsInstance(metrics, ForecastMetrics)
        self.assertAlmostEqual(metrics.mae, 1.0 / 3.0)
        self.assertAlmostEqual(metrics.rmse, float(np.sqrt(1.0 / 3.0)))

    def test_evaluate_validation_errors(self) -> None:
        """Üres bemenet, eltérő hossz vagy NaN értékek esetén ValueError-t dob."""
        with self.assertRaises(ValueError):
            evaluate_forecast([], [])
        with self.assertRaises(ValueError):
            evaluate_forecast([1.0, 2.0], [1.0])
        with self.assertRaises(ValueError):
            evaluate_forecast([1.0, float("nan")], [1.0, 2.0])


class TestTrainAndForecast(unittest.TestCase):
    def test_random_forest_and_gradient_boosting_forecast(self) -> None:
        """Időrendi split, metrikák és nemnegatív jövőbeli előrejelzés működik mindkét modellel."""
        daily_ts = pd.date_range("2026-10-01", periods=30, freq="1D")
        daily_df = pd.DataFrame(
            {
                "timestamp": daily_ts,
                "energy_kwh": [2.0 + 0.5 * (i % 7 >= 5) + 0.05 * (i % 5) for i in range(30)],
            }
        )
        daily_snap = daily_df.copy()

        for model_type in ("random_forest", "gradient_boosting"):
            res = train_and_forecast(
                daily_df,
                table_name="energy_daily",
                horizon=7,
                model_type=model_type,
            )
            self.assertIsInstance(res, ForecastResult)
            pd.testing.assert_frame_equal(daily_df, daily_snap)
            self.assertGreaterEqual(res.metrics.mae, 0.0)
            self.assertGreaterEqual(res.metrics.rmse, res.metrics.mae - 1e-12)
            self.assertEqual(len(res.future_forecast), 7)
            self.assertTrue(res.future_forecast["timestamp"].is_monotonic_increasing)
            self.assertGreater(res.future_forecast["timestamp"].iloc[0], daily_df["timestamp"].max())
            self.assertTrue((res.test_predictions["predicted"] >= 0.0).all())
            self.assertTrue((res.future_forecast["predicted_energy_kwh"] >= 0.0).all())

        hourly_ts = pd.date_range("2026-11-15 00:00:00", periods=60, freq="1h")
        hourly_df = pd.DataFrame(
            {
                "timestamp": hourly_ts,
                "energy_kwh": [0.05 + 0.2 * (8 <= ts.hour <= 22) for ts in hourly_ts],
            }
        )
        hourly_res = train_and_forecast(
            hourly_df, table_name="energy_hourly", horizon=24, model_type="random_forest"
        )
        self.assertEqual(len(hourly_res.future_forecast), 24)
        self.assertIn("hour", hourly_res.feature_columns)

    def test_forecast_validation_errors(self) -> None:
        """Túl kevés adat, üres DataFrame és érvénytelen paraméterek esetén ValueError-t dob."""
        valid_df = pd.DataFrame(
            {
                "timestamp": pd.date_range("2026-10-01", periods=30, freq="1D"),
                "energy_kwh": [2.0 + 0.1 * i for i in range(30)],
            }
        )
        too_few_df = valid_df.iloc[:12].copy()
        empty_df = records_to_dataframe([], "energy_kwh")

        with self.assertRaises(ValueError):
            train_and_forecast(too_few_df, "energy_daily")
        with self.assertRaises(ValueError):
            train_and_forecast(empty_df, "energy_daily")
        with self.assertRaises(ValueError):
            train_and_forecast(valid_df, "energy_daily", horizon=0)
        with self.assertRaises(ValueError):
            train_and_forecast(valid_df, "energy_daily", horizon=True)  # type: ignore[arg-type]
        with self.assertRaises(ValueError):
            train_and_forecast(valid_df, "energy_daily", test_size=0.0)
        with self.assertRaises(ValueError):
            train_and_forecast(valid_df, "energy_daily", test_size=0.8)
        with self.assertRaises(ValueError):
            train_and_forecast(valid_df, "energy_daily", model_type="linear")  # type: ignore[arg-type]
        with self.assertRaises(ValueError):
            train_and_forecast(valid_df, "ismeretlen_tabla")


class TestIntegrationWithRealEnergyDb(unittest.TestCase):
    def test_end_to_end_real_database_pipelines(self) -> None:
        """Valós energy.db táblákon lefuttatja a klaszterezést, anomáliadetektálást és előrejelzést."""
        db_path = PROJECT_ROOT / "data" / "energy.db"
        if not db_path.exists():
            self.skipTest("A data/energy.db adatbázis nem található.")

        db = EnergyDatabase(db_path)
        prepared = {
            name: prepare_table(
                records_to_dataframe(db.query_range(name), spec.value_column),
                table_name=name,
                unit_price_ft_per_kwh=36.0,
                rolling_shift=1,
            )
            for name, spec in TABLE_SPECS.items()
        }

        for tbl in ("energy_daily", "energy_hourly"):
            df_in = prepared[tbl].df
            snapshot = df_in.copy()
            c_res = cluster_consumption(df_in, tbl, n_clusters=3)
            pd.testing.assert_frame_equal(df_in, snapshot)
            self.assertGreaterEqual(c_res.silhouette_score, -1.0)
            self.assertLessEqual(c_res.silhouette_score, 1.0)

        for tbl in ("power_5min", "energy_hourly"):
            df_in = prepared[tbl].df
            snapshot = df_in.copy()
            a_res = detect_anomalies(df_in, tbl, contamination=0.05)
            pd.testing.assert_frame_equal(df_in, snapshot)
            self.assertGreater(a_res.anomaly_count, 0)

        f_daily_rf = train_and_forecast(
            prepared["energy_daily"].df, "energy_daily", horizon=7, model_type="random_forest"
        )
        f_daily_gb = train_and_forecast(
            prepared["energy_daily"].df, "energy_daily", horizon=7, model_type="gradient_boosting"
        )
        f_hourly_rf = train_and_forecast(
            prepared["energy_hourly"].df, "energy_hourly", horizon=24, model_type="random_forest"
        )
        self.assertEqual(len(f_daily_rf.future_forecast), 7)
        self.assertEqual(len(f_daily_gb.future_forecast), 7)
        self.assertEqual(len(f_hourly_rf.future_forecast), 24)

        with self.assertRaises(ValueError):
            train_and_forecast(prepared["energy_monthly"].df, "energy_monthly")


class _ReadableTestResult(unittest.TestResult):
    """Magyar nyelvű, soronként olvasható teszteredményeket kiíró TestResult."""

    def _label(self, test: unittest.TestCase) -> str:
        desc = test.shortDescription()
        return desc if desc else test.id()

    def addSuccess(self, test: unittest.TestCase) -> None:
        super().addSuccess(test)
        print(f"  [SIKERES] {self._label(test)}")

    def addFailure(self, test: unittest.TestCase, err: object) -> None:
        super().addFailure(test, err)  # type: ignore[arg-type]
        print(f"  [HIBA]    {self._label(test)}")

    def addError(self, test: unittest.TestCase, err: object) -> None:
        super().addError(test, err)  # type: ignore[arg-type]
        print(f"  [HIBA]    {self._label(test)}")

    def addSkip(self, test: unittest.TestCase, reason: str) -> None:
        super().addSkip(test, reason)
        print(f"  [KIHAGYVA] {self._label(test)} ({reason})")


def _print_live_ml_summary() -> None:
    """Részletes, emberileg olvasható összefoglalót ír ki a valós adatbázis ML eredményeiről."""
    db_path = PROJECT_ROOT / "data" / "energy.db"
    if not db_path.exists():
        print("\nMegjegyzés: A data/energy.db nem található, a valós ML riport kihagyva.")
        return

    db = EnergyDatabase(db_path)
    unit_price = 36.0
    prepared = {}

    print("\n=== Adatbázis állapota (data/energy.db) ===")
    for table_name, spec in TABLE_SPECS.items():
        raw_df = records_to_dataframe(db.query_range(table_name), spec.value_column)
        proc = prepare_table(
            raw_df,
            table_name=table_name,
            unit_price_ft_per_kwh=unit_price,
            rolling_shift=1,
        )
        prepared[table_name] = proc
        ts_min = proc.df["timestamp"].min().strftime("%Y-%m-%d %H:%M")
        ts_max = proc.df["timestamp"].max().strftime("%Y-%m-%d %H:%M")
        print(
            f"  - {table_name:<14}: {len(raw_df):>4} nyers sor -> {len(proc.df):>4} előkészített sor "
            f"({ts_min} .. {ts_max})"
        )

    print("\n=== 1. K-Means klaszterezés ===")
    for table_name in ("energy_daily", "energy_hourly"):
        c_res = cluster_consumption(prepared[table_name].df, table_name, n_clusters=3)
        print(
            f"\n[{table_name}] Silhouette score: {c_res.silhouette_score:.4f} | "
            f"Jellemzők: {', '.join(c_res.feature_columns)}"
        )
        print(c_res.cluster_summary.to_string(index=False))

    print("\n=== 2. Isolation Forest anomáliadetektálás (contamination=0.05) ===")
    for table_name in ("power_5min", "energy_hourly"):
        a_res = detect_anomalies(prepared[table_name].df, table_name, contamination=0.05)
        val_col = TABLE_SPECS[table_name].value_column
        print(
            f"\n[{table_name}] Talált anomáliák: {a_res.anomaly_count} / {len(a_res.df)} sor | "
            f"Jellemzők: {', '.join(a_res.feature_columns)}"
        )
        top_anomalies = (
            a_res.df.loc[a_res.df["is_anomaly"], ["timestamp", val_col, "anomaly_score"]]
            .sort_values("anomaly_score", ascending=True)
            .head(3)
        )
        print("  Top 3 legkiugróbb pont:")
        print(top_anomalies.to_string(index=False))

    print("\n=== 3. Idősoros előrejelzés és hibametrikák ===")
    f_daily_rf = train_and_forecast(
        prepared["energy_daily"].df, "energy_daily", horizon=7, model_type="random_forest"
    )
    f_daily_gb = train_and_forecast(
        prepared["energy_daily"].df, "energy_daily", horizon=7, model_type="gradient_boosting"
    )
    f_hourly_rf = train_and_forecast(
        prepared["energy_hourly"].df, "energy_hourly", horizon=24, model_type="random_forest"
    )

    for label, res in [
        ("energy_daily (7 nap)  | RandomForest    ", f_daily_rf),
        ("energy_daily (7 nap)  | GradientBoosting", f_daily_gb),
        ("energy_hourly (24 óra)| RandomForest    ", f_hourly_rf),
    ]:
        print(
            f"  - {label}: MAE = {res.metrics.mae:.4f}, RMSE = {res.metrics.rmse:.4f} "
            f"(teszt sorok: {len(res.test_predictions)})"
        )

    forecast_with_cost = add_estimated_cost(
        f_daily_rf.future_forecast,
        unit_price_ft_per_kwh=unit_price,
        energy_column="predicted_energy_kwh",
        cost_column="becsult_koltseg_ft",
    )
    print(f"\nKövetkező 7 nap előrejelzése (RandomForest, egységár: {unit_price:.0f} Ft/kWh):")
    print(forecast_with_cost.to_string(index=False))


def run_readable_report() -> None:
    """Lefuttatja a teszteket olvasható magyar formában, majd kiírja az ML riportot."""
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")  # type: ignore[union-attr]

    print("=== src/ml_models.py egység- és integrációs tesztek ===")
    suite = unittest.defaultTestLoader.loadTestsFromModule(sys.modules[__name__])
    result = _ReadableTestResult()
    suite.run(result)

    for test, tb in [*result.failures, *result.errors]:
        print(f"\n--- Hiba részletei: {test.id()} ---")
        print(tb if isinstance(tb, str) else "".join(traceback.format_exception(*tb)))

    passed = result.testsRun - len(result.failures) - len(result.errors) - len(result.skipped)
    skip_note = f" ({len(result.skipped)} kihagyva)" if result.skipped else ""
    print(f"\nÖsszesen {passed}/{result.testsRun} teszt sikeres{skip_note}.")

    _print_live_ml_summary()
    sys.exit(0 if result.wasSuccessful() else 1)


if __name__ == "__main__":
    run_readable_report()
