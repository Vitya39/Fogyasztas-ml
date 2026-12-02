"""Előnézeti példaszkript a tervezett grafikonokhoz a valós energy.db adatokon.

Futtatás:
    py tests/visualizer_examples.py
"""

from __future__ import annotations

import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

import matplotlib.pyplot as plt
import seaborn as sns
from matplotlib.figure import Figure

from src.database import EnergyDatabase
from src.ml_models import cluster_consumption, detect_anomalies, train_and_forecast
from src.preprocessing import prepare_table, records_to_dataframe


def preview_charts(show: bool = True) -> Figure:
    """Kirajzol 4 mintagrafikont (hőtérkép, klaszterek, anomáliák, 7 napos előrejelzés)."""
    sns.set_theme(style="whitegrid")
    db = EnergyDatabase(PROJECT_ROOT / "data" / "energy.db")

    daily_df = prepare_table(
        records_to_dataframe(db.query_range("energy_daily"), "energy_kwh"),
        table_name="energy_daily",
        unit_price_ft_per_kwh=36.0,
        rolling_shift=1,
    ).df
    hourly_df = prepare_table(
        records_to_dataframe(db.query_range("energy_hourly"), "energy_kwh"),
        table_name="energy_hourly",
        unit_price_ft_per_kwh=36.0,
        rolling_shift=1,
    ).df

    cluster_res = cluster_consumption(daily_df, "energy_daily", n_clusters=3)
    anomaly_res = detect_anomalies(hourly_df, "energy_hourly", contamination=0.05)
    forecast_res = train_and_forecast(
        daily_df, "energy_daily", horizon=7, model_type="random_forest"
    )

    fig, axes = plt.subplots(2, 2, figsize=(16, 10))

    # 1. Órás hőtérkép (nap × óra)
    heat_df = hourly_df.assign(date=hourly_df["timestamp"].dt.strftime("%m-%d"))
    pivot = heat_df.pivot_table(
        index="date", columns="hour", values="energy_kwh", aggfunc="mean"
    )
    sns.heatmap(pivot, cmap="YlOrRd", ax=axes[0, 0], cbar_kws={"label": "kWh"})
    axes[0, 0].set_title("Órás fogyasztási hőtérkép (energy_hourly)")
    axes[0, 0].set_xlabel("Óra")
    axes[0, 0].set_ylabel("Dátum")

    # 2. K-Means klaszterezés (energy_daily)
    palette = {"alacsony": "#2a9d8f", "átlagos": "#e9c46a", "magas": "#e76f51"}
    sns.scatterplot(
        data=cluster_res.df,
        x="timestamp",
        y="energy_kwh",
        hue="cluster_label",
        palette=palette,
        s=65,
        ax=axes[0, 1],
    )
    axes[0, 1].set_title(
        f"Napi fogyasztási klaszterek (Silhouette: {cluster_res.silhouette_score:.2f})"
    )
    axes[0, 1].set_ylabel("Fogyasztás (kWh)")
    axes[0, 1].tick_params(axis="x", rotation=30)

    # 3. Isolation Forest anomáliák (energy_hourly)
    ax_anom = axes[1, 0]
    ax_anom.plot(
        anomaly_res.df["timestamp"],
        anomaly_res.df["energy_kwh"],
        color="#457b9d",
        linewidth=1.2,
        label="Fogyasztás",
    )
    anoms = anomaly_res.df[anomaly_res.df["is_anomaly"]]
    ax_anom.scatter(
        anoms["timestamp"],
        anoms["energy_kwh"],
        color="#d62828",
        s=45,
        zorder=5,
        label=f"Anomália ({anomaly_res.anomaly_count} db)",
    )
    ax_anom.set_title("Órás anomáliadetektálás (Isolation Forest)")
    ax_anom.set_ylabel("Fogyasztás (kWh)")
    ax_anom.legend()
    ax_anom.tick_params(axis="x", rotation=30)

    # 4. 7 napos előrejelzés (energy_daily)
    ax_fc = axes[1, 1]
    recent = daily_df.tail(30)
    ax_fc.plot(recent["timestamp"], recent["energy_kwh"], label="Valós (utolsó 30 nap)")
    ax_fc.plot(
        forecast_res.test_predictions["timestamp"],
        forecast_res.test_predictions["predicted"],
        linestyle="--",
        label="Teszt predikció",
    )
    ax_fc.plot(
        forecast_res.future_forecast["timestamp"],
        forecast_res.future_forecast["predicted_energy_kwh"],
        marker="o",
        label="7 napos előrejelzés",
    )
    ax_fc.set_title(
        f"Napi előrejelzés (MAE: {forecast_res.metrics.mae:.2f}, "
        f"RMSE: {forecast_res.metrics.rmse:.2f} kWh)"
    )
    ax_fc.set_ylabel("Fogyasztás (kWh)")
    ax_fc.legend()
    ax_fc.tick_params(axis="x", rotation=30)

    fig.tight_layout()
    if show:
        plt.show()
    return fig


if __name__ == "__main__":
    preview_charts(show=True)
