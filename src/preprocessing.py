"""Az SQL adatbázisból lekérdezett DataFrame-ek előkészítése az
elemzéshez és a gépi tanuláshoz."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from typing import Any, Literal

import pandas as pd

from src.database import TABLE_SPECS

INTRADAY_TABLES: frozenset[str] = frozenset(
    {"power_5min", "power_hourly", "energy_hourly"}
)

DEFAULT_ROLLING_WINDOWS: dict[str, tuple[str, ...]] = {
    "power_5min": ("1h", "3h"),
    "power_hourly": ("3h", "24h"),
    "energy_hourly": ("3h", "24h"),
    "energy_daily": ("7D",),
    "energy_monthly": (),
}


@dataclass(frozen=True)
class ProcessedTable:
    """Egyetlen feldolgozott adatbázistábla eredményeit összefogó adattároló."""

    table_name: str
    value_column: str
    df: pd.DataFrame
    top_peaks: pd.DataFrame
    daily_peaks: pd.DataFrame | None


def _validate_columns(df: pd.DataFrame, required: Sequence[str]) -> None:
    """Ellenőrzi, hogy a kötelező oszlopok léteznek-e a DataFrame-ben."""
    missing = [col for col in required if col not in df.columns]
    if missing:
        raise ValueError(
            f"Hiányzó kötelező oszlop(ok) a DataFrame-ben: {', '.join(missing)}"
        )


def _classify_part_of_day(hour: int) -> str:
    """Az óra (0–23) alapján meghatározza a napszakot."""
    if 6 <= hour <= 9:
        return "reggel"
    if 10 <= hour <= 17:
        return "nappal"
    if 18 <= hour <= 21:
        return "este"
    return "éjszaka"


def records_to_dataframe(
    records: Sequence[Mapping[str, Any]], value_column: str
) -> pd.DataFrame:
    """A query_range() kimenetét DataFrame-mé alakítja
    (timestamp -> datetime64[ns], value_column -> numerikus).
    Üres bemenetnél is visszaadja a két elvárt oszlopot."""
    expected_columns = ["timestamp", value_column]
    if not records:
        df = pd.DataFrame(columns=expected_columns)
    else:
        df = pd.DataFrame(records)
        _validate_columns(df, expected_columns)
        df = df[expected_columns].copy()

    # A pd.to_datetime() és pd.to_numeric() magától is ValueError-t dob,
    # de az exception chaininggel saját, beszédesebb hibaüzenetet adunk.
    try:
        df["timestamp"] = pd.to_datetime(df["timestamp"])
        df[value_column] = pd.to_numeric(df[value_column])
    except ValueError as exc:
        raise ValueError(
            f"Érvénytelen időbélyeg vagy numerikus érték a '{value_column}' rekordokban."
        ) from exc

    return df


def clean_timeseries(
    df: pd.DataFrame,
    value_column: str,
    freq: str | None = None,
    duplicate_keep: Literal["first", "last"] = "last",
) -> pd.DataFrame:
    """Időbélyeg-konverzió, időrendbe rendezés, duplikált timestamp-ek
    szűrése, opcionális fix időrácsra igazítás (freq), majd időalapú
    interpoláció (method="time")."""
    _validate_columns(df, ("timestamp", value_column))
    if duplicate_keep not in ("first", "last"):
        raise ValueError("A duplicate_keep értéke csak 'first' vagy 'last' lehet.")

    work = df.copy()
    work["timestamp"] = pd.to_datetime(work["timestamp"], errors="coerce")
    work[value_column] = pd.to_numeric(work[value_column], errors="coerce")

    if work.empty:
        return work.reset_index(drop=True)

    work = work.dropna(subset=["timestamp"])
    work = work.sort_values("timestamp")
    work = work.drop_duplicates(subset=["timestamp"], keep=duplicate_keep)

    if work.empty:
        return work.reset_index(drop=True)

    work = work.set_index("timestamp")
    if freq is not None:
        work = work.asfreq(freq)

    if work[value_column].isna().any() and work[value_column].notna().any():
        work[value_column] = work[value_column].interpolate(method="time").bfill()

    return work.reset_index()


def trim_leading_zeros(
    df: pd.DataFrame, value_column: str = "energy_kwh"
) -> pd.DataFrame:
    """Levágja a sorozat elején lévő <= 0 (használat előtti) sorokat az első
    pozitív értékig. A későbbi 0.0 értékeket megtartja, és kezeli az üres vagy
    csupa 0.0 értékű DataFrame esetét is."""
    _validate_columns(df, (value_column,))
    work = df.copy()

    if work.empty:
        return work.reset_index(drop=True)

    positive_mask = pd.to_numeric(work[value_column], errors="coerce") > 0
    if not positive_mask.any():
        return work.iloc[0:0].reset_index(drop=True)

    first_positive_pos = int(positive_mask.to_numpy().argmax())
    return work.iloc[first_positive_pos:].reset_index(drop=True)


def add_time_features(
    df: pd.DataFrame, include_intraday: bool = True
) -> pd.DataFrame:
    """Időalapú jellemzőkkel bővíti a DataFrame-et: day_of_week, is_weekend,
    valamint al-napi adatoknál (include_intraday=True) hour és napszak."""
    _validate_columns(df, ("timestamp",))
    work = df.copy()
    timestamps = pd.to_datetime(work["timestamp"])
    work["timestamp"] = timestamps

    work["day_of_week"] = timestamps.dt.dayofweek
    work["is_weekend"] = work["day_of_week"] >= 5

    if include_intraday:
        work["hour"] = timestamps.dt.hour
        work["napszak"] = work["hour"].map(_classify_part_of_day)

    return work


def add_rolling_features(
    df: pd.DataFrame,
    value_column: str,
    windows: Sequence[int | str],
    shift: int = 0,
) -> pd.DataFrame:
    """Mozgóátlag oszlopokat (rolling_mean_<ablak>) ad a DataFrame-hez.

    A shift=1 beállítással elkerülhető a gépi tanulásnál az adatszivárgás
    (data leakage), így az aktuális időpont értéke nem kerül be a mozgóátlagba.
    """
    _validate_columns(df, ("timestamp", value_column))
    if isinstance(shift, bool) or shift < 0:
        raise ValueError("A shift paraméter csak nemnegatív egész szám lehet.")

    work = df.copy()
    if not windows:
        return work

    work["timestamp"] = pd.to_datetime(work["timestamp"])
    work = work.sort_values("timestamp").reset_index(drop=True)

    for window in windows:
        if isinstance(window, bool) or (isinstance(window, int) and window <= 0):
            raise ValueError(f"Érvénytelen mozgóátlag ablakméret: {window!r}")

        col_name = f"rolling_mean_{window}"
        if work.empty:
            work[col_name] = pd.Series(dtype="float64")
            continue

        if isinstance(window, str):
            indexed = work.set_index("timestamp")[value_column]
            rolling_values = (
                indexed.rolling(window=window, min_periods=1).mean().to_numpy()
            )
            rolling_series = pd.Series(rolling_values, index=work.index)
        else:
            rolling_series = (
                work[value_column].rolling(window=window, min_periods=1).mean()
            )

        if shift > 0:
            rolling_series = rolling_series.shift(shift)

        work[col_name] = rolling_series

    return work


def add_estimated_cost(
    df: pd.DataFrame,
    unit_price_ft_per_kwh: float,
    energy_column: str = "energy_kwh",
    cost_column: str = "estimated_cost_ft",
) -> pd.DataFrame:
    """Fogyasztási adatok (kWh) alapján becsült költséget (Ft) számít
    paraméterezhető Ft/kWh egységárral."""
    if isinstance(unit_price_ft_per_kwh, bool) or unit_price_ft_per_kwh < 0:
        raise ValueError("A Ft/kWh egységár nem lehet negatív.")

    _validate_columns(df, (energy_column,))
    work = df.copy()
    work[cost_column] = pd.to_numeric(work[energy_column]) * float(
        unit_price_ft_per_kwh
    )
    return work


def get_top_peaks(
    df: pd.DataFrame, value_column: str, top_n: int = 5
) -> pd.DataFrame:
    """Visszaadja a Top N legnagyobb értékű időpontot csökkenő sorrendben."""
    if isinstance(top_n, bool) or top_n <= 0:
        raise ValueError("A top_n értékének pozitív egész számnak kell lennie.")

    _validate_columns(df, ("timestamp", value_column))
    work = df.copy()
    if work.empty:
        return work.reset_index(drop=True)

    valid = work.dropna(subset=[value_column])
    sorted_df = valid.sort_values(
        by=[value_column, "timestamp"], ascending=[False, True]
    )
    return sorted_df.head(top_n).reset_index(drop=True)


def get_daily_peaks(df: pd.DataFrame, value_column: str) -> pd.DataFrame:
    """Naponként meghatározza a legnagyobb mért értéket és a csúcs pontos
    időpontját (date, peak_timestamp, <value_column>)."""
    _validate_columns(df, ("timestamp", value_column))
    work = df.copy()
    work["timestamp"] = pd.to_datetime(work["timestamp"], errors="coerce")
    work[value_column] = pd.to_numeric(work[value_column], errors="coerce")
    valid = work.dropna(subset=["timestamp", value_column])

    if valid.empty:
        return pd.DataFrame(
            {
                "date": pd.Series(dtype="datetime64[ns]"),
                "peak_timestamp": pd.Series(dtype="datetime64[ns]"),
                value_column: pd.Series(dtype="float64"),
            }
        )

    day_key = valid["timestamp"].dt.normalize()
    peak_indices = valid.groupby(day_key)[value_column].idxmax()

    peaks = valid.loc[peak_indices, ["timestamp", value_column]].copy()
    peaks["date"] = peaks["timestamp"].dt.normalize()
    peaks = peaks.rename(columns={"timestamp": "peak_timestamp"})
    peaks = peaks[["date", "peak_timestamp", value_column]]
    return peaks.sort_values("date").reset_index(drop=True)


def prepare_table(
    df: pd.DataFrame,
    table_name: str,
    unit_price_ft_per_kwh: float | None = None,
    rolling_windows: Sequence[int | str] | None = None,
    top_n_peaks: int = 5,
    rolling_shift: int = 0,
) -> ProcessedTable:
    """Összefogó előfeldolgozó pipeline: a táblanév alapján lefuttatja a
    megfelelő tisztítási, feature engineering, költségszámítási és
    csúcsterhelés-kinyerési lépéseket."""
    if table_name not in TABLE_SPECS:
        allowed = ", ".join(sorted(TABLE_SPECS.keys()))
        raise ValueError(
            f"Ismeretlen táblanév: '{table_name}'. Engedélyezett táblák: {allowed}"
        )

    spec = TABLE_SPECS[table_name]
    value_column = spec.value_column
    is_intraday = table_name in INTRADAY_TABLES

    processed = clean_timeseries(df, value_column=value_column)

    if table_name == "energy_monthly":
        processed = trim_leading_zeros(processed, value_column=value_column)

    processed = add_time_features(processed, include_intraday=is_intraday)

    active_windows = (
        DEFAULT_ROLLING_WINDOWS.get(table_name, ())
        if rolling_windows is None
        else rolling_windows
    )
    if active_windows:
        processed = add_rolling_features(
            processed,
            value_column=value_column,
            windows=active_windows,
            shift=rolling_shift,
        )

    if unit_price_ft_per_kwh is not None and value_column == "energy_kwh":
        processed = add_estimated_cost(
            processed,
            unit_price_ft_per_kwh=unit_price_ft_per_kwh,
            energy_column=value_column,
        )

    top_peaks = get_top_peaks(
        processed, value_column=value_column, top_n=top_n_peaks
    )
    daily_peaks = (
        get_daily_peaks(processed, value_column=value_column)
        if is_intraday
        else None
    )

    return ProcessedTable(
        table_name=table_name,
        value_column=value_column,
        df=processed,
        top_peaks=top_peaks,
        daily_peaks=daily_peaks,
    )
