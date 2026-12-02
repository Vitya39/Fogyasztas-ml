"""Teljes végponttól végpontig (end-to-end) demó és ellenőrző szkript.

Végigfuttatja az egész pipeline-t a valós adatokon:
  1. SQLite adatbázis lekérdezés (és opcionális .xls újratöltés)
  2. Előfeldolgozás, feature engineering, költségszámítás, csúcsterhelések
  3. Gépi tanulás (K-Means, Isolation Forest, RandomForest/GradientBoosting)
  4. Interaktív Plotly dashboard generálása egyetlen HTML fájlba + megnyitás böngészőben

Futtatás:
    py tests/demo_full_pipeline.py
    py tests/demo_full_pipeline.py --unit-price 70 --clusters 3 --contamination 0.05
    py tests/demo_full_pipeline.py --no-browser
"""

from __future__ import annotations

import argparse
import sys
import tempfile
import webbrowser
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from plotly.graph_objects import Figure

from src.data_loader import load_raw_exports
from src.database import TABLE_SPECS, EnergyDatabase
from src.ml_models import cluster_consumption, detect_anomalies, train_and_forecast
from src.preprocessing import (
    ProcessedTable,
    add_estimated_cost,
    prepare_table,
    records_to_dataframe,
)
from src.visualizer import (
    plot_anomalies_and_peaks,
    plot_clusters,
    plot_cost_overview,
    plot_forecast,
    plot_hourly_weekday_heatmap,
    plot_part_of_day_summary,
    plot_timeseries,
)


def _reload_database_from_raw(db: EnergyDatabase, raw_dir: Path) -> None:
    """Időrendben betölti a data/raw almappáiból az összes .xls exportpárt."""
    db.initialize()
    subfolders = sorted(path for path in raw_dir.iterdir() if path.is_dir())
    if subfolders:
        print("=== Nyers .xls exportok betöltése almappákból (időrendben) ===")
        for folder in subfolders:
            counts = db.upsert_loaded_sheets(load_raw_exports(folder))
            print(f"  - {folder.name}: {counts}")
    else:
        counts = db.upsert_loaded_sheets(load_raw_exports(raw_dir))
        print(f"=== Nyers .xls exportok betöltve: {counts} ===")


def _build_html_dashboard(
    sections: list[tuple[str, Figure]],
    summary_cards: list[tuple[str, str]],
) -> str:
    """Összefűzi a Plotly grafikonokat egyetlen letisztult, interaktív HTML oldalba."""
    cards_html = "\n".join(
        f"""
        <div class="card">
            <div class="card-label">{label}</div>
            <div class="card-value">{value}</div>
        </div>
        """
        for label, value in summary_cards
    )

    chart_blocks: list[str] = []
    for idx, (heading, fig) in enumerate(sections):
        fig_html = fig.to_html(
            full_html=False,
            include_plotlyjs="cdn" if idx == 0 else False,
        )
        chart_blocks.append(
            f"""
            <section class="chart-box">
                <h2>{heading}</h2>
                {fig_html}
            </section>
            """
        )

    charts_html = "\n".join(chart_blocks)
    return f"""<!DOCTYPE html>
<html lang="hu">
<head>
    <meta charset="utf-8">
    <meta name="viewport" content="width=device-width, initial-scale=1">
    <title>Fogyasztás-ML — Teljes pipeline előnézet</title>
    <style>
        body {{
            font-family: -apple-system, BlinkMacSystemFont, "Segoe UI", Roboto, sans-serif;
            background: #f4f6f9;
            color: #1d3557;
            margin: 0;
            padding: 24px;
        }}
        .container {{
            max-width: 1280px;
            margin: 0 auto;
        }}
        h1 {{
            margin: 0 0 8px 0;
        }}
        .subtitle {{
            color: #556;
            margin-bottom: 24px;
        }}
        .cards {{
            display: grid;
            grid-template-columns: repeat(auto-fit, minmax(220px, 1fr));
            gap: 16px;
            margin-bottom: 28px;
        }}
        .card {{
            background: #ffffff;
            border-radius: 10px;
            padding: 16px 20px;
            box-shadow: 0 2px 6px rgba(0, 0, 0, 0.06);
        }}
        .card-label {{
            font-size: 0.85rem;
            color: #667;
            margin-bottom: 6px;
        }}
        .card-value {{
            font-size: 1.3rem;
            font-weight: 700;
        }}
        .chart-box {{
            background: #ffffff;
            border-radius: 10px;
            padding: 16px 20px;
            margin-bottom: 24px;
            box-shadow: 0 2px 6px rgba(0, 0, 0, 0.06);
        }}
        .chart-box h2 {{
            margin: 0 0 12px 0;
            font-size: 1.1rem;
            color: #264653;
        }}
    </style>
</head>
<body>
    <div class="container">
        <h1>Fogyasztás-ML — Teljes rendszer előnézet</h1>
        <p class="subtitle">
            Adatbázis ➔ Előfeldolgozás ➔ Gépi tanulás ➔ Interaktív Plotly vizualizációk
        </p>
        <div class="cards">
            {cards_html}
        </div>
        {charts_html}
    </div>
</body>
</html>
"""


def run_demo(
    unit_price: float = 36.0,
    n_clusters: int = 3,
    contamination: float = 0.05,
    reload_raw: bool = False,
    open_browser: bool = True,
    output_path: Path | None = None,
) -> Path:
    """Lefuttatja a teljes alkalmazási pipeline-t és elkészíti az interaktív riportot."""
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")  # type: ignore[union-attr]

    db_path = PROJECT_ROOT / "data" / "energy.db"
    raw_dir = PROJECT_ROOT / "data" / "raw"
    db = EnergyDatabase(db_path)

    if reload_raw or not db_path.exists():
        _reload_database_from_raw(db, raw_dir)

    print("\n=== 1. Adatbázis és előfeldolgozás ===")
    prepared: dict[str, ProcessedTable] = {}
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
            f"  - {table_name:<14}: {len(proc.df):>4} sor ({ts_min} .. {ts_max})"
        )

    monthly_df = prepared["energy_monthly"].df
    print(f"\nHavi fogyasztás és becsült költség ({unit_price:.0f} Ft/kWh):")
    print(
        monthly_df[["timestamp", "energy_kwh", "estimated_cost_ft"]].to_string(
            index=False
        )
    )

    print("\nTop 3 csúcsterhelés (power_5min):")
    print(
        prepared["power_5min"]
        .top_peaks[["timestamp", "power_w"]]
        .head(3)
        .to_string(index=False)
    )

    print("\n=== 2. Gépi tanulás ===")
    daily_df = prepared["energy_daily"].df
    hourly_df = prepared["energy_hourly"].df
    power_5min_df = prepared["power_5min"].df

    cluster_daily = cluster_consumption(daily_df, "energy_daily", n_clusters=n_clusters)
    print(
        f"\n[K-Means | energy_daily] Silhouette score: {cluster_daily.silhouette_score:.4f}"
    )
    print(cluster_daily.cluster_summary.to_string(index=False))

    anom_5min = detect_anomalies(
        power_5min_df, "power_5min", contamination=contamination
    )
    anom_hourly = detect_anomalies(
        hourly_df, "energy_hourly", contamination=contamination
    )
    print(
        f"\n[Isolation Forest] power_5min anomáliák: {anom_5min.anomaly_count} db | "
        f"energy_hourly anomáliák: {anom_hourly.anomaly_count} db"
    )

    fc_daily_rf = train_and_forecast(
        daily_df, "energy_daily", horizon=7, model_type="random_forest"
    )
    fc_daily_gb = train_and_forecast(
        daily_df, "energy_daily", horizon=7, model_type="gradient_boosting"
    )
    fc_hourly_rf = train_and_forecast(
        hourly_df, "energy_hourly", horizon=24, model_type="random_forest"
    )

    print(
        f"\n[Előrejelzés] Napi 7 nap (RF): MAE={fc_daily_rf.metrics.mae:.3f}, "
        f"RMSE={fc_daily_rf.metrics.rmse:.3f} kWh"
    )
    print(
        f"[Előrejelzés] Napi 7 nap (GB): MAE={fc_daily_gb.metrics.mae:.3f}, "
        f"RMSE={fc_daily_gb.metrics.rmse:.3f} kWh"
    )
    print(
        f"[Előrejelzés] Órás 24 óra (RF): MAE={fc_hourly_rf.metrics.mae:.4f}, "
        f"RMSE={fc_hourly_rf.metrics.rmse:.4f} kWh"
    )

    fc_with_cost = add_estimated_cost(
        fc_daily_rf.future_forecast,
        unit_price_ft_per_kwh=unit_price,
        energy_column="predicted_energy_kwh",
        cost_column="becsult_koltseg_ft",
    )
    total_7d_kwh = float(fc_with_cost["predicted_energy_kwh"].sum())
    total_7d_ft = float(fc_with_cost["becsult_koltseg_ft"].sum())
    print(
        f"\nVárható következő 7 nap összesen: {total_7d_kwh:.2f} kWh "
        f"(~{total_7d_ft:.0f} Ft)"
    )

    print("\n=== 3. Interaktív Plotly dashboard generálása ===")
    summary_cards = [
        ("Napi adatok", f"{len(daily_df)} nap"),
        ("Órás adatok", f"{len(hourly_df)} óra"),
        ("Klaszter Silhouette", f"{cluster_daily.silhouette_score:.2f}"),
        ("Órás anomáliák", f"{anom_hourly.anomaly_count} db"),
        ("7 napos előrejelzés", f"{total_7d_kwh:.2f} kWh (~{total_7d_ft:.0f} Ft)"),
    ]

    sections: list[tuple[str, Figure]] = [
        (
            "1. Napi fogyasztás és 7 napos mozgóátlag",
            plot_timeseries(daily_df, "energy_kwh", table_name="energy_daily"),
        ),
        (
            "2. 5 perces teljesítmény és mozgóátlag",
            plot_timeseries(power_5min_df, "power_w", table_name="power_5min"),
        ),
        (
            "3. Havi fogyasztás és becsült költség",
            plot_cost_overview(
                monthly_df, title=f"Havi becsült villanyszámla ({unit_price:.0f} Ft/kWh)"
            ),
        ),
        (
            "4. Hőtérkép: nap órái × hét napjai (energy_hourly)",
            plot_hourly_weekday_heatmap(hourly_df, "energy_kwh"),
        ),
        (
            "5. Átlagos órás fogyasztás napszakonként",
            plot_part_of_day_summary(hourly_df, "energy_kwh", agg="mean"),
        ),
        (
            "6. Anomáliák és Top csúcsterhelések (energy_hourly)",
            plot_anomalies_and_peaks(
                hourly_df,
                "energy_kwh",
                anomaly_result=anom_hourly,
                top_peaks=prepared["energy_hourly"].top_peaks,
            ),
        ),
        (
            "7. Anomáliák és Top csúcsterhelések (power_5min)",
            plot_anomalies_and_peaks(
                power_5min_df,
                "power_w",
                anomaly_result=anom_5min,
                top_peaks=prepared["power_5min"].top_peaks,
            ),
        ),
        (
            "8. Napi fogyasztási profilok klaszterezése (K-Means)",
            plot_clusters(cluster_daily),
        ),
        (
            "9. Következő 7 nap előrejelzése (RandomForest)",
            plot_forecast(fc_daily_rf, history_df=daily_df, history_tail=35),
        ),
        (
            "10. Következő 24 óra előrejelzése (RandomForest)",
            plot_forecast(fc_hourly_rf, history_df=hourly_df, history_tail=72),
        ),
    ]

    html_content = _build_html_dashboard(sections, summary_cards)
    target_path = (
        output_path
        if output_path is not None
        else Path(tempfile.gettempdir()) / "fogyasztas_ml_demo.html"
    )
    target_path.parent.mkdir(parents=True, exist_ok=True)
    target_path.write_text(html_content, encoding="utf-8")

    print(f"Interaktív dashboard elkészült: {target_path.resolve()}")
    if open_browser:
        webbrowser.open(target_path.resolve().as_uri())

    return target_path


def _parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="A Fogyasztás-ML teljes pipeline végponttól végpontig demója."
    )
    parser.add_argument(
        "--unit-price",
        type=float,
        default=36.0,
        help="Egységár Ft/kWh (alapértelmezett: 36.0).",
    )
    parser.add_argument(
        "--clusters",
        type=int,
        default=3,
        help="K-Means klaszterek száma (alapértelmezett: 3).",
    )
    parser.add_argument(
        "--contamination",
        type=float,
        default=0.05,
        help="Isolation Forest contamination arány (alapértelmezett: 0.05).",
    )
    parser.add_argument(
        "--reload",
        action="store_true",
        help="Újra betölti a data/raw almappákból az .xls exportokat az adatbázisba.",
    )
    parser.add_argument(
        "--no-browser",
        action="store_true",
        help="Ne nyissa meg automatikusan a böngészőt a HTML riporttal.",
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=None,
        help="Egyedi kimeneti HTML fájl elérési útja.",
    )
    return parser.parse_args()


if __name__ == "__main__":
    args = _parse_args()
    run_demo(
        unit_price=args.unit_price,
        n_clusters=args.clusters,
        contamination=args.contamination,
        reload_raw=args.reload,
        open_browser=not args.no_browser,
        output_path=args.output,
    )
