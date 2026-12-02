"""Interaktív Plotly vizualizációk az okoskonnektor fogyasztási, teljesítmény-
és gépi tanulási eredményeihez.

A modul tiszta `plotly.graph_objects.Figure` objektumokat ad vissza, és nem
tartalmaz Streamlit-hívásokat, így közvetlenül beágyazható az `app.py` felületbe
(pl. `st.plotly_chart(fig)`), illetve önállóan is tesztelhető.
"""

from __future__ import annotations

from collections.abc import Sequence
from typing import Literal

import pandas as pd
import plotly.graph_objects as go

from src.database import TABLE_SPECS
from src.ml_models import AnomalyResult, ClusteringResult, ForecastResult

DEFAULT_TEMPLATE = "plotly_white"
EMPTY_DATA_MESSAGE = "Nincs megjeleníthető adat"

DAY_NAMES_HU: tuple[str, ...] = (
    "Hétfő",
    "Kedd",
    "Szerda",
    "Csütörtök",
    "Péntek",
    "Szombat",
    "Vasárnap",
)

PART_OF_DAY_ORDER: tuple[str, ...] = ("éjszaka", "reggel", "nappal", "este")

UNIT_LABELS: dict[str, str] = {
    "power_w": "Teljesítmény (W)",
    "energy_kwh": "Fogyasztás (kWh)",
    "estimated_cost_ft": "Becsült költség (Ft)",
}

TABLE_TITLES: dict[str, str] = {
    "power_5min": "5 perces teljesítmény alakulása",
    "power_hourly": "Órás teljesítmény alakulása",
    "energy_hourly": "Órás energiafogyasztás alakulása",
    "energy_daily": "Napi energiafogyasztás alakulása",
    "energy_monthly": "Havi energiafogyasztás alakulása",
}

CLUSTER_COLORS: dict[str, str] = {
    "nagyon alacsony": "#264653",
    "alacsony": "#2a9d8f",
    "átlagos": "#e9c46a",
    "magas": "#e76f51",
    "nagyon magas": "#d62828",
    "kiugró": "#7209b7",
}

_FALLBACK_COLORS: tuple[str, ...] = (
    "#2a9d8f",
    "#457b9d",
    "#e9c46a",
    "#f4a261",
    "#e76f51",
    "#8d99ae",
)


def _validate_columns(df: pd.DataFrame, required: Sequence[str]) -> None:
    """Ellenőrzi, hogy a kötelező oszlopok léteznek-e a DataFrame-ben."""
    missing = [col for col in required if col not in df.columns]
    if missing:
        raise ValueError(
            f"Hiányzó kötelező oszlop(ok) a DataFrame-ben: {', '.join(missing)}"
        )


def _unit_label(column_name: str) -> str:
    """Visszaadja az oszlophoz tartozó olvasható magyar tengelyfeliratot."""
    return UNIT_LABELS.get(column_name, column_name)


def _empty_figure(title: str, message: str = EMPTY_DATA_MESSAGE) -> go.Figure:
    """Üres, felhasználóbarát ábrát ad vissza, ha nincs megjeleníthető adat."""
    fig = go.Figure()
    fig.add_annotation(
        text=message,
        xref="paper",
        yref="paper",
        x=0.5,
        y=0.5,
        showarrow=False,
        font={"size": 16, "color": "#666666"},
    )
    fig.update_layout(
        title=title,
        template=DEFAULT_TEMPLATE,
        xaxis={"visible": False},
        yaxis={"visible": False},
        height=420,
        margin={"l": 40, "r": 30, "t": 60, "b": 40},
    )
    return fig


def _apply_common_layout(
    fig: go.Figure,
    title: str,
    x_title: str,
    y_title: str,
    hovermode: str = "x unified",
) -> go.Figure:
    """Egységes stílust és elrendezést alkalmaz a Plotly grafikonokon."""
    fig.update_layout(
        title=title,
        xaxis_title=x_title,
        yaxis_title=y_title,
        template=DEFAULT_TEMPLATE,
        hovermode=hovermode,
        legend={
            "orientation": "h",
            "yanchor": "bottom",
            "y": 1.02,
            "xanchor": "right",
            "x": 1.0,
        },
        margin={"l": 50, "r": 30, "t": 80, "b": 50},
    )
    return fig


def plot_timeseries(
    df: pd.DataFrame,
    value_column: str,
    table_name: str | None = None,
    rolling_columns: Sequence[str] | None = None,
    chart_type: Literal["auto", "line", "bar"] = "auto",
    title: str | None = None,
) -> go.Figure:
    """Idősoros grafikon (5 perces teljesítmény, órás/napi/havi fogyasztás)
    opcionális mozgóátlag trendvonalakkal."""
    if chart_type not in ("auto", "line", "bar"):
        raise ValueError("A chart_type értéke csak 'auto', 'line' vagy 'bar' lehet.")

    resolved_title = (
        title
        if title is not None
        else TABLE_TITLES.get(table_name or "", f"Idősor ({_unit_label(value_column)})")
    )

    _validate_columns(df, ("timestamp", value_column))
    work = df.copy()
    work["timestamp"] = pd.to_datetime(work["timestamp"], errors="coerce")
    work[value_column] = pd.to_numeric(work[value_column], errors="coerce")
    work = work.dropna(subset=["timestamp", value_column]).sort_values("timestamp")

    if work.empty:
        return _empty_figure(resolved_title)

    active_rolling = (
        [col for col in work.columns if col.startswith("rolling_mean_")]
        if rolling_columns is None
        else list(rolling_columns)
    )
    if active_rolling:
        _validate_columns(work, active_rolling)

    resolved_type = (
        "bar"
        if (chart_type == "bar" or (chart_type == "auto" and table_name == "energy_monthly"))
        else "line"
    )

    fig = go.Figure()
    if resolved_type == "bar":
        x_values = (
            work["timestamp"].dt.strftime("%Y-%m")
            if table_name == "energy_monthly"
            else work["timestamp"]
        )
        fig.add_trace(
            go.Bar(
                x=x_values,
                y=work[value_column],
                name=_unit_label(value_column),
                marker_color="#457b9d",
            )
        )
    else:
        fig.add_trace(
            go.Scatter(
                x=work["timestamp"],
                y=work[value_column],
                mode="lines",
                name=_unit_label(value_column),
                line={"color": "#457b9d", "width": 1.8},
            )
        )

    rolling_colors = ("#e76f51", "#2a9d8f", "#e9c46a")
    for idx, col in enumerate(active_rolling):
        rolling_series = pd.to_numeric(work[col], errors="coerce")
        if rolling_series.notna().any():
            window_label = col.removeprefix("rolling_mean_")
            fig.add_trace(
                go.Scatter(
                    x=work["timestamp"],
                    y=rolling_series,
                    mode="lines",
                    name=f"Mozgóátlag ({window_label})",
                    line={
                        "color": rolling_colors[idx % len(rolling_colors)],
                        "width": 2.2,
                        "dash": "solid" if idx == 0 else "dash",
                    },
                )
            )

    return _apply_common_layout(
        fig,
        title=resolved_title,
        x_title="Időpont",
        y_title=_unit_label(value_column),
    )


def plot_hourly_weekday_heatmap(
    df: pd.DataFrame,
    value_column: str = "energy_kwh",
    title: str | None = None,
) -> go.Figure:
    """Hőtérkép: a nap órái (X: 0–23) vs. a hét napjai (Y: Hétfő–Vasárnap),
    a szín az átlagos fogyasztást vagy teljesítményt mutatja."""
    resolved_title = (
        title
        if title is not None
        else f"Átlagos {_unit_label(value_column).lower()} napszak és hét napja szerint"
    )

    _validate_columns(df, ("timestamp", value_column))
    work = df.copy()
    work["timestamp"] = pd.to_datetime(work["timestamp"], errors="coerce")
    work[value_column] = pd.to_numeric(work[value_column], errors="coerce")
    work = work.dropna(subset=["timestamp", value_column])

    if work.empty:
        return _empty_figure(resolved_title)

    work["hour"] = work["timestamp"].dt.hour
    work["day_of_week"] = work["timestamp"].dt.dayofweek

    pivot = work.pivot_table(
        index="day_of_week",
        columns="hour",
        values=value_column,
        aggfunc="mean",
    ).reindex(index=range(7), columns=range(24))

    value_fmt = ".1f" if value_column == "power_w" else ".3f"
    fig = go.Figure(
        data=go.Heatmap(
            z=pivot.to_numpy(),
            x=[f"{h:02d}:00" for h in range(24)],
            y=list(DAY_NAMES_HU),
            colorscale="YlOrRd",
            colorbar={"title": _unit_label(value_column)},
            hovertemplate=(
                "Nap: %{y}<br>Óra: %{x}<br>"
                f"Átlag: %{{z:{value_fmt}}}<extra></extra>"
            ),
        )
    )
    fig.update_yaxes(autorange="reversed")
    return _apply_common_layout(
        fig,
        title=resolved_title,
        x_title="Nap órái (0–23)",
        y_title="Hét napjai",
        hovermode="closest",
    )


def plot_anomalies_and_peaks(
    df: pd.DataFrame,
    value_column: str,
    anomaly_result: AnomalyResult | None = None,
    top_peaks: pd.DataFrame | None = None,
    title: str | None = None,
) -> go.Figure:
    """Idősoros görbe az Isolation Forest által talált anomáliák és a top
    csúcsterhelések kiemelésével."""
    resolved_title = (
        title
        if title is not None
        else f"Csúcsterhelések és anomáliák ({_unit_label(value_column)})"
    )

    base_df = anomaly_result.df if (df.empty and anomaly_result is not None) else df
    _validate_columns(base_df, ("timestamp", value_column))

    work = base_df.copy()
    work["timestamp"] = pd.to_datetime(work["timestamp"], errors="coerce")
    work[value_column] = pd.to_numeric(work[value_column], errors="coerce")
    work = work.dropna(subset=["timestamp", value_column]).sort_values("timestamp")

    if work.empty:
        return _empty_figure(resolved_title)

    fig = go.Figure()
    fig.add_trace(
        go.Scatter(
            x=work["timestamp"],
            y=work[value_column],
            mode="lines",
            name=_unit_label(value_column),
            line={"color": "#457b9d", "width": 1.6},
        )
    )

    # Anomáliák kiemelése (akár AnomalyResult-ból, akár a df is_anomaly oszlopából)
    anom_source = anomaly_result.df if anomaly_result is not None else work
    if "is_anomaly" in anom_source.columns:
        anom_work = anom_source.copy()
        anom_work["timestamp"] = pd.to_datetime(anom_work["timestamp"], errors="coerce")
        anom_work[value_column] = pd.to_numeric(anom_work[value_column], errors="coerce")
        anomalies = anom_work.loc[anom_work["is_anomaly"].fillna(False).astype(bool)]
        anomalies = anomalies.dropna(subset=["timestamp", value_column])

        if not anomalies.empty:
            has_score = "anomaly_score" in anomalies.columns
            customdata = anomalies["anomaly_score"] if has_score else None
            hovertemplate = (
                "Időpont: %{x}<br>Érték: %{y}<br>Anomália pontszám: %{customdata:.4f}<extra></extra>"
                if has_score
                else "Időpont: %{x}<br>Érték: %{y}<extra></extra>"
            )
            fig.add_trace(
                go.Scatter(
                    x=anomalies["timestamp"],
                    y=anomalies[value_column],
                    mode="markers",
                    name=f"Anomáliák ({len(anomalies)} db)",
                    marker={"color": "#d62828", "size": 9, "symbol": "circle"},
                    customdata=customdata,
                    hovertemplate=hovertemplate,
                )
            )

    # Top csúcsterhelések kiemelése
    if top_peaks is not None and not top_peaks.empty:
        _validate_columns(top_peaks, ("timestamp", value_column))
        peaks_work = top_peaks.copy()
        peaks_work["timestamp"] = pd.to_datetime(peaks_work["timestamp"], errors="coerce")
        peaks_work[value_column] = pd.to_numeric(peaks_work[value_column], errors="coerce")
        peaks_work = peaks_work.dropna(subset=["timestamp", value_column])

        if not peaks_work.empty:
            fig.add_trace(
                go.Scatter(
                    x=peaks_work["timestamp"],
                    y=peaks_work[value_column],
                    mode="markers",
                    name=f"Top csúcsterhelés ({len(peaks_work)} db)",
                    marker={
                        "color": "#f77f00",
                        "size": 13,
                        "symbol": "star",
                        "line": {"color": "#1d3557", "width": 1},
                    },
                )
            )

    return _apply_common_layout(
        fig,
        title=resolved_title,
        x_title="Időpont",
        y_title=_unit_label(value_column),
        hovermode="closest",
    )


def plot_clusters(
    result: ClusteringResult,
    x_column: str = "timestamp",
    title: str | None = None,
) -> go.Figure:
    """Színkódolt szórásdiagram a K-Means klaszterezés eredményeiről
    a Silhouette score feltüntetésével."""
    value_column = TABLE_SPECS[result.table_name].value_column
    resolved_title = (
        title
        if title is not None
        else (
            f"Fogyasztási profilok klaszterezése ({result.table_name} | "
            f"Silhouette: {result.silhouette_score:.2f})"
        )
    )

    if result.df.empty:
        return _empty_figure(resolved_title)

    _validate_columns(result.df, (x_column, value_column, "cluster", "cluster_label"))
    work = result.df.copy()
    if x_column == "timestamp":
        work["timestamp"] = pd.to_datetime(work["timestamp"], errors="coerce")
        work = work.dropna(subset=["timestamp", value_column]).sort_values("timestamp")
    else:
        work = work.dropna(subset=[x_column, value_column])

    if work.empty:
        return _empty_figure(resolved_title)

    fig = go.Figure()
    ordered_clusters = (
        work[["cluster", "cluster_label"]]
        .drop_duplicates()
        .assign(_is_outlier=lambda d: d["cluster"] < 0)
        .sort_values(["_is_outlier", "cluster"])
        .drop(columns=["_is_outlier"])
        .itertuples(index=False)
    )

    for idx, (cluster_id, label) in enumerate(ordered_clusters):
        subset = work.loc[work["cluster"] == cluster_id]
        is_outlier = int(cluster_id) < 0 or str(label) == "kiugró"
        color = CLUSTER_COLORS.get(
            str(label), _FALLBACK_COLORS[idx % len(_FALLBACK_COLORS)]
        )
        marker_style = (
            {
                "color": color,
                "size": 11,
                "symbol": "diamond",
                "opacity": 0.95,
                "line": {"color": "#1d3557", "width": 1},
            }
            if is_outlier
            else {"color": color, "size": 9, "opacity": 0.85}
        )
        fig.add_trace(
            go.Scatter(
                x=subset[x_column],
                y=subset[value_column],
                mode="markers",
                name=f"{label} ({len(subset)} db)",
                marker=marker_style,
            )
        )

    x_title = "Időpont" if x_column == "timestamp" else x_column
    return _apply_common_layout(
        fig,
        title=resolved_title,
        x_title=x_title,
        y_title=_unit_label(value_column),
        hovermode="closest",
    )


def plot_forecast(
    result: ForecastResult,
    history_df: pd.DataFrame | None = None,
    history_tail: int | None = 30,
    title: str | None = None,
) -> go.Figure:
    """Közös grafikonon jeleníti meg a valós adatokat, a teszt időszak
    előrejelzését és a jövőbeli előrejelzést (MAE és RMSE feltüntetésével)."""
    pred_col = f"predicted_{result.target_column}"
    resolved_title = (
        title
        if title is not None
        else (
            f"Fogyasztás-előrejelzés ({result.table_name} | {result.model_name} | "
            f"MAE: {result.metrics.mae:.3f}, RMSE: {result.metrics.rmse:.3f})"
        )
    )

    if result.test_predictions.empty and result.future_forecast.empty:
        return _empty_figure(resolved_title)

    fig = go.Figure()

    # 1. Valós történeti adatok
    if history_df is not None and not history_df.empty:
        _validate_columns(history_df, ("timestamp", result.target_column))
        hist = history_df[["timestamp", result.target_column]].copy()
        hist["timestamp"] = pd.to_datetime(hist["timestamp"], errors="coerce")
        hist[result.target_column] = pd.to_numeric(
            hist[result.target_column], errors="coerce"
        )
        hist = hist.dropna().sort_values("timestamp")
        if history_tail is not None and history_tail > 0:
            hist = hist.tail(history_tail)
        if not hist.empty:
            fig.add_trace(
                go.Scatter(
                    x=hist["timestamp"],
                    y=hist[result.target_column],
                    mode="lines",
                    name="Valós adatok",
                    line={"color": "#1d3557", "width": 2.0},
                )
            )
    elif not result.test_predictions.empty:
        fig.add_trace(
            go.Scatter(
                x=result.test_predictions["timestamp"],
                y=result.test_predictions["actual"],
                mode="lines",
                name="Valós adatok (teszt)",
                line={"color": "#1d3557", "width": 2.0},
            )
        )

    # 2. Teszt időszak predikciója
    if not result.test_predictions.empty:
        fig.add_trace(
            go.Scatter(
                x=result.test_predictions["timestamp"],
                y=result.test_predictions["predicted"],
                mode="lines",
                name="Teszt predikció",
                line={"color": "#e76f51", "width": 2.0, "dash": "dash"},
            )
        )

    # 3. Jövőbeli előrejelzés
    if not result.future_forecast.empty and pred_col in result.future_forecast.columns:
        fig.add_trace(
            go.Scatter(
                x=result.future_forecast["timestamp"],
                y=result.future_forecast[pred_col],
                mode="lines+markers",
                name=f"Jövőbeli előrejelzés ({len(result.future_forecast)} lépés)",
                line={"color": "#2a9d8f", "width": 2.4},
                marker={"size": 7},
            )
        )

    return _apply_common_layout(
        fig,
        title=resolved_title,
        x_title="Időpont",
        y_title=_unit_label(result.target_column),
    )


def plot_part_of_day_summary(
    df: pd.DataFrame,
    value_column: str = "energy_kwh",
    agg: Literal["mean", "sum"] = "mean",
    title: str | None = None,
) -> go.Figure:
    """Napszakonkénti (éjszaka, reggel, nappal, este) átlagos vagy összesített
    fogyasztás/teljesítmény oszlopdiagram."""
    if agg not in ("mean", "sum"):
        raise ValueError("Az agg paraméter csak 'mean' vagy 'sum' lehet.")

    agg_label = "Átlagos" if agg == "mean" else "Összesített"
    resolved_title = (
        title
        if title is not None
        else f"{agg_label} {_unit_label(value_column).lower()} napszakonként"
    )

    _validate_columns(df, ("napszak", value_column))
    work = df.copy()
    work[value_column] = pd.to_numeric(work[value_column], errors="coerce")
    work = work.dropna(subset=["napszak", value_column])

    if work.empty:
        return _empty_figure(resolved_title)

    grouped = (
        work.groupby("napszak")[value_column]
        .agg(agg)
        .reindex(PART_OF_DAY_ORDER)
        .dropna()
    )
    if grouped.empty:
        return _empty_figure(resolved_title)

    fig = go.Figure(
        data=go.Bar(
            x=list(grouped.index),
            y=grouped.to_numpy(),
            marker_color=["#264653", "#2a9d8f", "#e9c46a", "#e76f51"][: len(grouped)],
            text=[f"{val:.2f}" for val in grouped.to_numpy()],
            textposition="outside",
        )
    )
    return _apply_common_layout(
        fig,
        title=resolved_title,
        x_title="Napszak",
        y_title=_unit_label(value_column),
        hovermode="x",
    )


def plot_cost_overview(
    df: pd.DataFrame,
    cost_column: str = "estimated_cost_ft",
    title: str | None = None,
) -> go.Figure:
    """Becsült villanyszámla-költség (Ft) alakulása időpontonként oszlopdiagramon."""
    resolved_title = (
        title if title is not None else "Becsült fogyasztási költség alakulása"
    )

    _validate_columns(df, ("timestamp", cost_column))
    work = df.copy()
    work["timestamp"] = pd.to_datetime(work["timestamp"], errors="coerce")
    work[cost_column] = pd.to_numeric(work[cost_column], errors="coerce")
    work = work.dropna(subset=["timestamp", cost_column]).sort_values("timestamp")

    if work.empty:
        return _empty_figure(resolved_title)

    fig = go.Figure(
        data=go.Bar(
            x=work["timestamp"],
            y=work[cost_column],
            name="Becsült költség (Ft)",
            marker_color="#2a9d8f",
        )
    )
    return _apply_common_layout(
        fig,
        title=resolved_title,
        x_title="Időpont",
        y_title=_unit_label(cost_column),
        hovermode="x",
    )
