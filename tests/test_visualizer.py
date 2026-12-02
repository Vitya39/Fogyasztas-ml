"""Egység- és integrációs tesztek a src/visualizer.py modulhoz.

Futtatás:
    py -m unittest discover -s tests -v
"""

from __future__ import annotations

import ast
import sys
import unittest
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

import pandas as pd
import plotly.graph_objects as go

from src.database import TABLE_SPECS, EnergyDatabase
from src.ml_models import cluster_consumption, detect_anomalies, train_and_forecast
from src.preprocessing import prepare_table, records_to_dataframe
from src.visualizer import (
    DAY_NAMES_HU,
    EMPTY_DATA_MESSAGE,
    plot_anomalies_and_peaks,
    plot_clusters,
    plot_cost_overview,
    plot_forecast,
    plot_hourly_weekday_heatmap,
    plot_part_of_day_summary,
    plot_timeseries,
)


class TestVisualizerNoStreamlitDependency(unittest.TestCase):
    def test_visualizer_contains_no_streamlit_imports(self) -> None:
        """A visualizer.py modul nem importálhat Streamlitet."""
        source = (PROJECT_ROOT / "src" / "visualizer.py").read_text(encoding="utf-8")
        tree = ast.parse(source)
        imported_modules: set[str] = set()
        for node in ast.walk(tree):
            if isinstance(node, ast.Import):
                imported_modules.update(alias.name.split(".")[0] for alias in node.names)
            elif isinstance(node, ast.ImportFrom) and node.module:
                imported_modules.add(node.module.split(".")[0])

        self.assertNotIn("streamlit", imported_modules)


class TestPlotTimeseries(unittest.TestCase):
    def test_line_and_rolling_overlay_preserves_input(self) -> None:
        """Idősoros vonaldiagram kirajzolja az alapgörbét és a mozgóátlagot mutáció nélkül."""
        df = pd.DataFrame(
            {
                "timestamp": pd.date_range("2026-11-15", periods=5, freq="1D"),
                "energy_kwh": [2.0, 2.5, 3.0, 2.2, 2.8],
                "rolling_mean_7D": [2.0, 2.25, 2.5, 2.425, 2.5],
            }
        )
        snapshot = df.copy()

        fig = plot_timeseries(df, "energy_kwh", table_name="energy_daily")

        pd.testing.assert_frame_equal(df, snapshot)
        self.assertIsInstance(fig, go.Figure)
        self.assertEqual(len(fig.data), 2)
        self.assertIsInstance(fig.data[0], go.Scatter)

    def test_monthly_uses_bar_chart_by_default(self) -> None:
        """A havi fogyasztás alapértelmezetten oszlopdiagramként jelenik meg."""
        df = pd.DataFrame(
            {
                "timestamp": pd.date_range("2026-08-01", periods=3, freq="MS"),
                "energy_kwh": [78.9, 76.5, 64.3],
            }
        )
        fig = plot_timeseries(df, "energy_kwh", table_name="energy_monthly")

        self.assertIsInstance(fig.data[0], go.Bar)

    def test_empty_dataframe_shows_friendly_message(self) -> None:
        """Üres DataFrame esetén 'Nincs megjeleníthető adat' üzenetet mutat."""
        empty = records_to_dataframe([], "energy_kwh")
        fig = plot_timeseries(empty, "energy_kwh", table_name="energy_daily")

        self.assertIsInstance(fig, go.Figure)
        self.assertEqual(len(fig.data), 0)
        self.assertEqual(fig.layout.annotations[0].text, EMPTY_DATA_MESSAGE)

    def test_invalid_chart_type_raises_value_error(self) -> None:
        """Érvénytelen chart_type esetén ValueError-t dob."""
        empty = records_to_dataframe([], "energy_kwh")
        with self.assertRaises(ValueError):
            plot_timeseries(empty, "energy_kwh", chart_type="pie")  # type: ignore[arg-type]


class TestPlotHeatmap(unittest.TestCase):
    def test_heatmap_axes_are_24_hours_by_7_weekdays(self) -> None:
        """A hőtérkép X tengelye 24 óra, Y tengelye a hét 7 napja."""
        ts = pd.date_range("2026-11-16 00:00:00", periods=48, freq="1h")
        df = pd.DataFrame({"timestamp": ts, "energy_kwh": [0.15] * len(ts)})

        fig = plot_hourly_weekday_heatmap(df, "energy_kwh")

        self.assertIsInstance(fig, go.Figure)
        self.assertEqual(len(fig.data), 1)
        heatmap = fig.data[0]
        self.assertIsInstance(heatmap, go.Heatmap)
        self.assertEqual(len(heatmap.x), 24)
        self.assertEqual(tuple(heatmap.y), DAY_NAMES_HU)

    def test_empty_heatmap_shows_friendly_message(self) -> None:
        """Üres DataFrame esetén a hőtérkép barátságos üzenetet jelenít meg."""
        empty = records_to_dataframe([], "energy_kwh")
        fig = plot_hourly_weekday_heatmap(empty, "energy_kwh")

        self.assertEqual(len(fig.data), 0)
        self.assertEqual(fig.layout.annotations[0].text, EMPTY_DATA_MESSAGE)


class TestPlotAnomaliesClustersAndForecast(unittest.TestCase):
    def test_anomalies_and_peaks_adds_all_three_traces(self) -> None:
        """Az idősor, az anomáliák és a top csúcsterhelések külön trace-ként jelennek meg."""
        ts = pd.date_range("2026-11-15 00:00:00", periods=24, freq="1h")
        values = [0.12 if i != 3 else 3.50 for i in range(24)]
        df = pd.DataFrame(
            {
                "timestamp": ts,
                "energy_kwh": values,
                "hour": ts.hour,
                "is_weekend": [True] * 24,
            }
        )
        anom_res = detect_anomalies(df, "energy_hourly", contamination=0.05)
        top_peaks = df.nlargest(2, "energy_kwh")

        fig = plot_anomalies_and_peaks(
            df, "energy_kwh", anomaly_result=anom_res, top_peaks=top_peaks
        )

        self.assertIsInstance(fig, go.Figure)
        self.assertEqual(len(fig.data), 3)

    def test_clusters_plot_creates_trace_per_cluster(self) -> None:
        """A klaszterezési ábra minden klaszterhez (és a kiugró pontokhoz is) külön színű trace-t ad."""
        values = [1.0, 1.05, 0.95, 1.1, 2.0, 2.05, 1.95, 2.1, 3.0, 3.05, 2.95, 3.1, 12.0]
        df = pd.DataFrame(
            {
                "timestamp": pd.date_range("2026-10-01", periods=len(values), freq="1D"),
                "energy_kwh": values,
            }
        )
        c_res = cluster_consumption(df, "energy_daily", n_clusters=3)
        fig = plot_clusters(c_res)

        self.assertIsInstance(fig, go.Figure)
        self.assertEqual(len(fig.data), 4)
        self.assertIn("Silhouette", fig.layout.title.text)
        self.assertIn("kiugró", fig.data[-1].name)
        self.assertEqual(fig.data[-1].marker.color, "#7209b7")
        self.assertEqual(fig.data[-1].marker.symbol, "diamond")

    def test_forecast_plot_combines_history_test_and_future(self) -> None:
        """Az előrejelzés grafikon együtt mutatja a valós, teszt és jövőbeli sorozatot."""
        df = pd.DataFrame(
            {
                "timestamp": pd.date_range("2026-10-01", periods=30, freq="1D"),
                "energy_kwh": [2.0 + 0.5 * (i % 7 >= 5) for i in range(30)],
            }
        )
        f_res = train_and_forecast(df, "energy_daily", horizon=7)
        fig = plot_forecast(f_res, history_df=df, history_tail=20)

        self.assertIsInstance(fig, go.Figure)
        self.assertEqual(len(fig.data), 3)
        self.assertIn("MAE", fig.layout.title.text)
        self.assertIn("RMSE", fig.layout.title.text)


class TestAuxiliaryPlotsAndIntegration(unittest.TestCase):
    def test_part_of_day_and_cost_plots(self) -> None:
        """A napszakos és költség oszlopdiagramok helyesen működnek és üres bemenetet is kezelnek."""
        df = pd.DataFrame(
            {
                "timestamp": pd.date_range("2026-11-15 00:00:00", periods=4, freq="6h"),
                "napszak": ["éjszaka", "reggel", "nappal", "este"],
                "energy_kwh": [0.05, 0.12, 0.20, 0.28],
                "estimated_cost_ft": [1.8, 4.32, 7.2, 10.08],
            }
        )
        pod_fig = plot_part_of_day_summary(df, "energy_kwh")
        cost_fig = plot_cost_overview(df)
        empty_cost_fig = plot_cost_overview(df.iloc[0:0])

        self.assertIsInstance(pod_fig.data[0], go.Bar)
        self.assertIsInstance(cost_fig.data[0], go.Bar)
        self.assertEqual(empty_cost_fig.layout.annotations[0].text, EMPTY_DATA_MESSAGE)

    def test_integration_with_real_energy_db(self) -> None:
        """Valós energy.db adatokból minden fő Plotly grafikon hiba nélkül elkészül."""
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

        figs = [
            plot_timeseries(prepared["power_5min"].df, "power_w", table_name="power_5min"),
            plot_timeseries(prepared["energy_daily"].df, "energy_kwh", table_name="energy_daily"),
            plot_timeseries(prepared["energy_monthly"].df, "energy_kwh", table_name="energy_monthly"),
            plot_hourly_weekday_heatmap(prepared["energy_hourly"].df, "energy_kwh"),
            plot_part_of_day_summary(prepared["energy_hourly"].df, "energy_kwh"),
            plot_cost_overview(prepared["energy_daily"].df),
            plot_clusters(cluster_consumption(prepared["energy_daily"].df, "energy_daily")),
            plot_anomalies_and_peaks(
                prepared["energy_hourly"].df,
                "energy_kwh",
                anomaly_result=detect_anomalies(prepared["energy_hourly"].df, "energy_hourly"),
                top_peaks=prepared["energy_hourly"].top_peaks,
            ),
            plot_forecast(
                train_and_forecast(prepared["energy_daily"].df, "energy_daily", horizon=7),
                history_df=prepared["energy_daily"].df,
            ),
        ]

        for fig in figs:
            self.assertIsInstance(fig, go.Figure)
            self.assertGreater(len(fig.data), 0)


if __name__ == "__main__":
    unittest.main()
