"""Egységtesztek az adatbeolvasás, SQLite adatbázis, előfeldolgozás és ML modulokhoz."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
import pytest


from src.data_loader import ExcelLoader, _cast_int_power, load_raw_exports
from src.database import EnergyDatabase
from src.ml_models import cluster_consumption, detect_anomalies, train_and_forecast
from src.preprocessing import prepare_table, trim_leading_zeros


def test_excel_loader_dynamic_first_column_name() -> None:
    """Ellenőrzi, hogy az ExcelLoader pozíció alapján olvassa be az első oszlopot,
    függetlenül annak dinamikus időintervallum nevétől."""
    loader = ExcelLoader()
    raw_df = pd.DataFrame(
        {
            "2026/11/20 20:00:00 - 2026/11/21 20:03:01": [
                "2026/11/20 20:00:00",
                "2026/11/20 20:05:00",
                "hibas_datum",
            ],
            "Power(W)": [169.4, 263.6, 100],
        }
    )

    records = loader.normalize_sheet(
        df=raw_df, value_column="power_w", caster=_cast_int_power
    )
    assert len(records) == 2
    assert records[0] == ("2026-11-20T20:00:00", 169)
    assert records[1] == ("2026-11-20T20:05:00", 264)


def test_database_upsert_prevents_duplicates(tmp_path: Path) -> None:
    """Ellenőrzi, hogy ugyanazon rekordok kétszeri beszúrása nem okoz duplikációt."""
    db_file = tmp_path / "test_energy.db"
    db = EnergyDatabase(db_file)
    db.initialize()

    batch_1 = [
        ("2026-11-20T20:00:00", 150),
        ("2026-11-20T20:05:00", 200),
    ]
    batch_2_overlapping = [
        ("2026-11-20T20:05:00", 210),
        ("2026-11-20T20:10:00", 180),
    ]

    db.upsert_records("power_5min", batch_1)
    db.upsert_records("power_5min", batch_2_overlapping)

    rows = db.query_range("power_5min")
    assert len(rows) == 3
    assert rows[1] == {"timestamp": "2026-11-20T20:05:00", "power_w": 210}


def test_trim_leading_zeros_keeps_later_zeros() -> None:
    """Ellenőrzi, hogy csak a sorozat elején lévő használat előtti 0.0 értékek tűnnek el."""
    df = pd.DataFrame(
        {
            "timestamp": pd.date_range("2026-01-01", periods=5, freq="MS"),
            "energy_kwh": [0.0, 0.0, 45.2, 0.0, 60.1],
        }
    )
    trimmed = trim_leading_zeros(df, value_column="energy_kwh")
    assert len(trimmed) == 3
    assert trimmed["energy_kwh"].tolist() == [45.2, 0.0, 60.1]


def test_ml_pipeline_end_to_end() -> None:
    """Ellenőrzi a klaszterezés, anomáliadetektálás és előrejelzés alapvető működését."""
    rng = np.random.default_rng(42)
    dates = pd.date_range("2026-09-01", periods=40, freq="1D")
    values = rng.normal(loc=3.2, scale=0.6, size=40).clip(min=0.5)
    values[15] = 12.5

    raw_df = pd.DataFrame({"timestamp": dates, "energy_kwh": values})
    proc = prepare_table(raw_df, table_name="energy_daily", unit_price_ft_per_kwh=36.0)

    assert "estimated_cost_ft" in proc.df.columns
    assert "rolling_mean_7D" in proc.df.columns

    clust = cluster_consumption(proc.df, table_name="energy_daily", n_clusters=3)
    assert clust.n_clusters == 3
    assert -1.0 <= clust.silhouette_score <= 1.0

    anom = detect_anomalies(proc.df, table_name="energy_daily", contamination=0.05)
    assert anom.anomaly_count >= 1
    assert bool(anom.df.loc[15, "is_anomaly"]) is True

    fc = train_and_forecast(
        proc.df, table_name="energy_daily", horizon=5, model_type="random_forest"
    )
    assert len(fc.future_forecast) == 5
    assert fc.metrics.mae >= 0.0
    assert fc.metrics.rmse >= 0.0


@pytest.mark.skipif(
    not (
        Path("data/raw/Power.xls").exists()
        and Path("data/raw/Energy Usage.xls").exists()
    ),
    reason="A data/raw/ minta .xls fájlok nem érhetők el.",
)
def test_real_raw_exports_integration(tmp_path: Path) -> None:
    """Integrációs teszt a valós data/raw/ exportfájlokkal."""
    sheets = load_raw_exports("data/raw")
    assert set(sheets.keys()) == {
        "power_5min",
        "power_hourly",
        "energy_hourly",
        "energy_daily",
        "energy_monthly",
    }
    db = EnergyDatabase(tmp_path / "integration.db")
    db.initialize()
    counts = db.upsert_loaded_sheets(sheets)
    assert all(count > 0 for count in counts.values())