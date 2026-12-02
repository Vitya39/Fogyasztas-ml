"""Okoskonnektor Energiafogyasztás-elemző és ML Dashboard (Streamlit)."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import pandas as pd
import streamlit as st

from src.data_loader import (
    ExcelLoader,
    load_energy_usage_xls,
    load_power_xls,
    load_raw_exports,
)
from src.database import TABLE_SPECS, EnergyDatabase
from src.ml_models import (
    cluster_consumption,
    detect_anomalies,
    train_and_forecast,
)
from src.preprocessing import prepare_table, records_to_dataframe
from src.visualizer import (
    plot_anomalies_and_peaks,
    plot_clusters,
    plot_cost_overview,
    plot_forecast,
    plot_hourly_weekday_heatmap,
    plot_part_of_day_summary,
    plot_timeseries,
)

DB_PATH = Path("data/energy.db")
RAW_DIR = Path("data/raw")
POWER_FILENAME = "Power.xls"
ENERGY_FILENAME = "Energy Usage.xls"

TABLE_LABELS_HU: dict[str, str] = {
    "power_5min": "Teljesítmény - 5 perces (W)",
    "power_hourly": "Teljesítmény - Órás (W)",
    "energy_hourly": "Fogyasztás - Órás (kWh)",
    "energy_daily": "Fogyasztás - Napi (kWh)",
    "energy_monthly": "Fogyasztás - Havi (kWh)",
}


def init_database_if_empty(db: EnergyDatabase) -> str | None:
    """Inicializálja az SQLite adatbázist, és ha üres, betölti a data/raw/ fájlokat."""
    db.initialize()
    is_empty = all(len(db.query_range(tbl)) == 0 for tbl in TABLE_SPECS)
    if not is_empty:
        return None

    power_file = RAW_DIR / POWER_FILENAME
    energy_file = RAW_DIR / ENERGY_FILENAME
    if not (power_file.exists() and energy_file.exists()):
        return None

    sheets = load_raw_exports(raw_dir=RAW_DIR)
    counts = db.upsert_loaded_sheets(sheets)
    total = sum(counts.values())
    return f"Kezdeti adatbetöltés kész a data/raw/ mappából ({total} rekord)."


def handle_uploaded_files(
    db: EnergyDatabase,
    power_upload: Any | None,
    energy_upload: Any | None,
    target_date_str: str,
) -> tuple[dict[str, int], Path]:
    """Elmenti a feltöltött .xls fájlokat a data/raw/<YYYY-MM-DD>/ almappába,
    majd beolvassa és upserteli őket az adatbázisba."""
    target_dir = RAW_DIR / target_date_str
    target_dir.mkdir(parents=True, exist_ok=True)

    imported_counts: dict[str, int] = {}

    if power_upload is not None:
        p_path = target_dir / POWER_FILENAME
        p_path.write_bytes(power_upload.getvalue())
        sheets = load_power_xls(p_path)
        for table_name, count in db.upsert_loaded_sheets(sheets).items():
            imported_counts[table_name] = imported_counts.get(table_name, 0) + count

    if energy_upload is not None:
        e_path = target_dir / ENERGY_FILENAME
        e_path.write_bytes(energy_upload.getvalue())
        sheets = load_energy_usage_xls(e_path)
        for table_name, count in db.upsert_loaded_sheets(sheets).items():
            imported_counts[table_name] = imported_counts.get(table_name, 0) + count

    return imported_counts, target_dir


def reload_stored_raw_exports(
    db: EnergyDatabase,
    raw_dir: Path = RAW_DIR,
) -> dict[str, int]:
    """Újraolvassa a raw_dir mappában (és YYYY-MM-DD almappáiban) lévő
    .xls fájlokat, és frissíti az adatbázist. Hiányzó fájl esetén üres dict-et ad vissza."""
    if not raw_dir.exists():
        return {}

    power_files = sorted(raw_dir.rglob(POWER_FILENAME))
    energy_files = sorted(raw_dir.rglob(ENERGY_FILENAME))

    if not power_files and not energy_files:
        return {}

    loader = ExcelLoader()
    totals: dict[str, int] = {}

    for p_path in power_files:
        sheets = load_power_xls(p_path, loader=loader)
        for table_name, count in db.upsert_loaded_sheets(sheets).items():
            totals[table_name] = totals.get(table_name, 0) + count

    for e_path in energy_files:
        sheets = load_energy_usage_xls(e_path, loader=loader)
        for table_name, count in db.upsert_loaded_sheets(sheets).items():
            totals[table_name] = totals.get(table_name, 0) + count

    return totals


def load_table_df(db: EnergyDatabase, table_name: str) -> pd.DataFrame:
    """Lekérdezi az adott táblát az SQLite adatbázisból DataFrame formátumban."""
    records = db.query_range(table_name)
    value_col = TABLE_SPECS[table_name].value_column
    return records_to_dataframe(records, value_column=value_col)


def main() -> None:
    st.set_page_config(
        page_title="Okoskonnektor Energiaelemző",
        page_icon="⚡",
        layout="wide",
    )

    db = EnergyDatabase(DB_PATH)
    init_msg = init_database_if_empty(db)
    if init_msg:
        st.toast(init_msg, icon="✅")

    st.title("⚡ Okoskonnektor Energiafogyasztás-elemző & ML Dashboard")

    # --- OLDALSÁV (SIDEBAR) ---
    with st.sidebar:
        st.header("📥 Új export importálása")
        upload_date = st.date_input(
            "Export dátuma (YYYY-MM-DD)",
            format="YYYY-MM-DD",
            key="upload_date",
        )
        power_file = st.file_uploader(
            "Power.xls (5 perces és órás W)", type=["xls"], key="power_up"
        )
        energy_file = st.file_uploader(
            "Energy Usage.xls (órás, napi, havi kWh)", type=["xls"], key="energy_up"
        )

        if st.button("Mentés adatbázisba", use_container_width=True, type="primary"):
            if power_file is None and energy_file is None:
                st.warning("Válassz ki legalább egy .xls fájlt a feltöltéshez!")
            elif upload_date is None:
                st.warning("Adj meg egy érvényes dátumot (YYYY-MM-DD)!")
            else:
                try:
                    date_folder = upload_date.strftime("%Y-%m-%d")
                    counts, saved_dir = handle_uploaded_files(
                        db, power_file, energy_file, date_folder
                    )
                    details = ", ".join(f"{k}: +{v}" for k, v in counts.items())
                    st.session_state["last_import_msg"] = (
                        f"Mentve ide: `{saved_dir}` | Importálva: ({details})"
                    )
                    st.rerun()
                except Exception as exc:
                    st.error(f"Hiba az importálás során: {exc}")

        if st.button("🔄 Adatok újratöltése (data/raw)", use_container_width=True):
            try:
                counts = reload_stored_raw_exports(db, raw_dir=RAW_DIR)
                if counts:
                    details = ", ".join(f"{k}: {v}" for k, v in counts.items())
                    st.session_state["last_import_msg"] = (
                        f"Adatbázis frissítve a data/raw/ mappából! ({details})"
                    )
                else:
                    st.session_state["last_import_info"] = (
                        "Nem található .xls fájl a data/raw/ mappában; "
                        "a már feltöltött adatbázis-adatok aktívak."
                    )
                st.rerun()
            except Exception as exc:
                st.error(f"Hiba az újratöltés során: {exc}")

        if "last_import_msg" in st.session_state:
            st.success(st.session_state.pop("last_import_msg"))
        if "last_import_info" in st.session_state:
            st.info(st.session_state.pop("last_import_info"))

        st.divider()
        st.header("⚙️ Elemzési beállítások")
        unit_price = st.slider(
            "Áram egységár (Ft/kWh)",
            min_value=20.0,
            max_value=150.0,
            value=36.0,
            step=1.0,
            help="Rezsicsökkentett lakossági ár ~36 Ft/kWh, piaci ár ~70 Ft/kWh.",
        )

        st.subheader("🤖 ML Hiperparaméterek")
        n_clusters = st.slider("Klaszterek száma (K-Means)", 2, 4, 3)
        contamination = st.slider(
            "Anomália arány (Isolation Forest)", 0.01, 0.20, 0.05, step=0.01
        )
        forecast_model = st.selectbox(
            "Előrejelző modell",
            options=["random_forest", "gradient_boosting"],
            format_func=lambda m: (
                "Random Forest Regressor"
                if m == "random_forest"
                else "Gradient Boosting Regressor"
            ),
        )

    # --- ADATOK BETÖLTÉSE ÉS FELSŐ KPI-K ---
    raw_daily = load_table_df(db, "energy_daily")
    raw_power_5m = load_table_df(db, "power_5min")
    raw_power_1h = load_table_df(db, "power_hourly")
    raw_energy_1h = load_table_df(db, "energy_hourly")
    raw_monthly = load_table_df(db, "energy_monthly")

    if raw_daily.empty and raw_power_5m.empty and raw_energy_1h.empty:
        st.info(
            "Az adatbázis jelenleg üres. Tölts fel egy `Power.xls` vagy "
            "`Energy Usage.xls` fájlt a bal oldali sávon a kezdéshez!"
        )
        return

    all_timestamps = pd.concat(
        [
            df["timestamp"]
            for df in (raw_daily, raw_power_5m, raw_energy_1h)
            if not df.empty
        ]
    )
    min_date = all_timestamps.min().date()
    max_date = all_timestamps.max().date()

    with st.sidebar:
        st.divider()
        st.subheader("📅 Időszakszűrés")
        date_range = st.date_input(
            "Elemzett időszak",
            value=(min_date, max_date),
            min_value=min_date,
            max_value=max_date,
        )

    if isinstance(date_range, tuple) and len(date_range) == 2:
        start_dt = pd.Timestamp(date_range[0])
        end_dt = (
            pd.Timestamp(date_range[1]) + pd.Timedelta(days=1) - pd.Timedelta(seconds=1)
        )
    else:
        start_dt = pd.Timestamp(min_date)
        end_dt = (
            pd.Timestamp(max_date) + pd.Timedelta(days=1) - pd.Timedelta(seconds=1)
        )

    def filter_by_date(df: pd.DataFrame) -> pd.DataFrame:
        if df.empty:
            return df
        mask = (df["timestamp"] >= start_dt) & (df["timestamp"] <= end_dt)
        return df.loc[mask].reset_index(drop=True)

    daily_proc = prepare_table(filter_by_date(raw_daily), "energy_daily", unit_price)
    power_5m_proc = prepare_table(filter_by_date(raw_power_5m), "power_5min")
    power_1h_proc = prepare_table(filter_by_date(raw_power_1h), "power_hourly")
    energy_1h_proc = prepare_table(
        filter_by_date(raw_energy_1h), "energy_hourly", unit_price
    )
    monthly_proc = prepare_table(raw_monthly, "energy_monthly", unit_price)

    total_kwh = (
        float(daily_proc.df["energy_kwh"].sum()) if not daily_proc.df.empty else 0.0
    )
    avg_daily_kwh = (
        float(daily_proc.df["energy_kwh"].mean()) if not daily_proc.df.empty else 0.0
    )
    peak_w = (
        int(power_5m_proc.df["power_w"].max())
        if not power_5m_proc.df.empty
        else (
            int(power_1h_proc.df["power_w"].max()) if not power_1h_proc.df.empty else 0
        )
    )
    total_cost_ft = total_kwh * unit_price

    kpi1, kpi2, kpi3, kpi4 = st.columns(4)
    kpi1.metric("Összfogyasztás (időszak)", f"{total_kwh:.2f} kWh")
    kpi2.metric("Napi átlagfogyasztás", f"{avg_daily_kwh:.2f} kWh / nap")
    kpi3.metric("Csúcsteljesítmény", f"{peak_w} W")
    kpi4.metric("Becsült költség", f"{total_cost_ft:,.0f} Ft".replace(",", " "))

    st.divider()

    # --- 4 ELEMZŐ FÜL ---
    tab1, tab2, tab3, tab4 = st.tabs(
        [
            "📊 Áttekintés & Mintázatok",
            "🚨 Csúcsterhelés & Anomáliák",
            "🧩 Klaszterezés",
            "🔮 Előrejelzés",
        ]
    )

    # 1. FÜL: Áttekintés & Mintázatok
    with tab1:
        selected_table = st.selectbox(
            "Válassz adatsort a részletes megjelenítéshez:",
            options=list(TABLE_LABELS_HU.keys()),
            format_func=lambda t: TABLE_LABELS_HU[t],
            index=3,
        )
        proc_map = {
            "power_5min": power_5m_proc,
            "power_hourly": power_1h_proc,
            "energy_hourly": energy_1h_proc,
            "energy_daily": daily_proc,
            "energy_monthly": monthly_proc,
        }
        current_proc = proc_map[selected_table]
        st.plotly_chart(
            plot_timeseries(
                df=current_proc.df,
                value_column=current_proc.value_column,
                table_name=selected_table,
            ),
            use_container_width=True,
        )

        col_left, col_right = st.columns(2)
        heatmap_source = (
            energy_1h_proc if not energy_1h_proc.df.empty else power_5m_proc
        )
        with col_left:
            st.plotly_chart(
                plot_hourly_weekday_heatmap(
                    df=heatmap_source.df,
                    value_column=heatmap_source.value_column,
                ),
                use_container_width=True,
            )
        with col_right:
            st.plotly_chart(
                plot_part_of_day_summary(
                    df=heatmap_source.df,
                    value_column=heatmap_source.value_column,
                    agg="mean",
                ),
                use_container_width=True,
            )

        col_bottom_left, col_bottom_right = st.columns(2)
        with col_bottom_left:
            st.plotly_chart(
                plot_timeseries(
                    df=monthly_proc.df,
                    value_column="energy_kwh",
                    table_name="energy_monthly",
                    title="Havi energiafogyasztás (aktív hónapok)",
                ),
                use_container_width=True,
            )
        with col_bottom_right:
            cost_source = daily_proc if not daily_proc.df.empty else monthly_proc
            st.plotly_chart(
                plot_cost_overview(
                    df=cost_source.df,
                    title="Becsült áramköltség alakulása (Ft)",
                ),
                use_container_width=True,
            )

    # 2. FÜL: Csúcsterhelés & Anomáliák
    with tab2:
        anom_table = st.radio(
            "Anomáliakeresés forrása:",
            options=["power_5min", "energy_hourly"],
            format_func=lambda t: TABLE_LABELS_HU[t],
            horizontal=True,
        )
        target_proc = power_5m_proc if anom_table == "power_5min" else energy_1h_proc

        try:
            anom_res = detect_anomalies(
                target_proc.df,
                table_name=anom_table,
                contamination=contamination,
            )
            st.plotly_chart(
                plot_anomalies_and_peaks(
                    df=target_proc.df,
                    value_column=target_proc.value_column,
                    anomaly_result=anom_res,
                    top_peaks=target_proc.top_peaks,
                ),
                use_container_width=True,
            )

            c1, c2 = st.columns(2)
            with c1:
                st.subheader("Top 5 csúcsterhelés")
                st.dataframe(
                    target_proc.top_peaks[["timestamp", target_proc.value_column]],
                    use_container_width=True,
                    hide_index=True,
                )
            with c2:
                st.subheader(f"Detektált anomáliák ({anom_res.anomaly_count} db)")
                anom_rows = anom_res.df[anom_res.df["is_anomaly"]][
                    ["timestamp", target_proc.value_column, "anomaly_score"]
                ]
                st.dataframe(anom_rows, use_container_width=True, hide_index=True)
        except ValueError as exc:
            st.warning(str(exc))

    # 3. FÜL: Klaszterezés
    with tab3:
        cluster_table = st.radio(
            "Klaszterezendő adatsor:",
            options=["energy_daily", "energy_hourly"],
            format_func=lambda t: TABLE_LABELS_HU[t],
            horizontal=True,
        )
        c_proc = daily_proc if cluster_table == "energy_daily" else energy_1h_proc

        try:
            clust_res = cluster_consumption(
                c_proc.df,
                table_name=cluster_table,
                n_clusters=n_clusters,
            )
            st.metric("Silhouette Score", f"{clust_res.silhouette_score:.3f}")
            st.plotly_chart(
                plot_clusters(result=clust_res),
                use_container_width=True,
            )
            st.subheader("Klaszterek statisztikai összefoglalója")
            st.dataframe(
                clust_res.cluster_summary, use_container_width=True, hide_index=True
            )
        except ValueError as exc:
            st.warning(str(exc))

    # 4. FÜL: Előrejelzés
    with tab4:
        fc_table = st.radio(
            "Előrejelzés céladatsora:",
            options=["energy_daily", "energy_hourly"],
            format_func=lambda t: TABLE_LABELS_HU[t],
            horizontal=True,
        )
        fc_proc = daily_proc if fc_table == "energy_daily" else energy_1h_proc
        default_h = 7 if fc_table == "energy_daily" else 24
        horizon = st.slider(
            "Előrejelzési horizont (lépések száma)",
            min_value=3,
            max_value=30 if fc_table == "energy_daily" else 48,
            value=default_h,
        )

        try:
            fc_res = train_and_forecast(
                fc_proc.df,
                table_name=fc_table,
                horizon=horizon,
                model_type=forecast_model,
            )
            m1, m2 = st.columns(2)
            m1.metric("MAE (Átlagos abszolút hiba)", f"{fc_res.metrics.mae:.4f}")
            m2.metric("RMSE (Négyzetes átlaghiba)", f"{fc_res.metrics.rmse:.4f}")

            st.plotly_chart(
                plot_forecast(result=fc_res, history_df=fc_proc.df),
                use_container_width=True,
            )
            st.subheader("Előrejelzett értékek")
            st.dataframe(
                fc_res.future_forecast, use_container_width=True, hide_index=True
            )
        except ValueError as exc:
            st.warning(str(exc))


if __name__ == "__main__":
    main()