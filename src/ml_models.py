"""Gépi tanulási modellek az okoskonnektor fogyasztási és teljesítményadataihoz.

Három fő pipeline-t biztosít az előfeldolgozott adatokra:
- K-Means klaszterezés (fogyasztási profilok és Silhouette score)
- Isolation Forest anomáliadetektálás (kiugró teljesítmény/fogyasztás)
- Idősoros regressziós előrejelzés (RandomForest / GradientBoosting)
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass
from typing import Literal

import numpy as np
import pandas as pd
from sklearn.cluster import KMeans
from sklearn.ensemble import (
    GradientBoostingRegressor,
    IsolationForest,
    RandomForestRegressor,
)
from sklearn.metrics import mean_absolute_error, mean_squared_error, silhouette_score
from sklearn.preprocessing import StandardScaler

from src.database import TABLE_SPECS
from src.preprocessing import INTRADAY_TABLES

TABLE_FREQS: dict[str, str] = {
    "power_5min": "5min",
    "power_hourly": "1h",
    "energy_hourly": "1h",
    "energy_daily": "1D",
    "energy_monthly": "MS",
}

DEFAULT_FORECAST_HORIZONS: dict[str, int] = {
    "power_5min": 12,
    "power_hourly": 24,
    "energy_hourly": 24,
    "energy_daily": 7,
    "energy_monthly": 3,
}

DEFAULT_LAGS: dict[str, tuple[int, ...]] = {
    "power_5min": (1, 2, 12),
    "power_hourly": (1, 2, 24),
    "energy_hourly": (1, 2, 24),
    "energy_daily": (1, 2, 7),
    "energy_monthly": (1, 2),
}

CLUSTER_LABELS_BY_COUNT: dict[int, tuple[str, ...]] = {
    2: ("alacsony", "magas"),
    3: ("alacsony", "átlagos", "magas"),
    4: ("nagyon alacsony", "alacsony", "magas", "nagyon magas"),
}

OUTLIER_CLUSTER_ID = -1
OUTLIER_CLUSTER_LABEL = "kiugró"

MIN_ANOMALY_ROWS = 5
MIN_FORECAST_ROWS = 10

ModelType = Literal["random_forest", "gradient_boosting"]


@dataclass(frozen=True)
class ClusteringResult:
    """A K-Means klaszterezés eredményeit összefogó adattároló."""

    table_name: str
    n_clusters: int
    silhouette_score: float
    feature_columns: tuple[str, ...]
    df: pd.DataFrame
    cluster_summary: pd.DataFrame


@dataclass(frozen=True)
class AnomalyResult:
    """Az Isolation Forest anomáliadetektálás eredményeit összefogó adattároló."""

    table_name: str
    contamination: float
    anomaly_count: int
    feature_columns: tuple[str, ...]
    df: pd.DataFrame


@dataclass(frozen=True)
class ForecastMetrics:
    """Az előrejelzési modell teszthalmazon mért hibametrikái."""

    mae: float
    rmse: float


@dataclass(frozen=True)
class ForecastResult:
    """Az idősoros előrejelzés kiértékelését és jövőbeli értékeit összefogó adattároló."""

    table_name: str
    target_column: str
    model_name: str
    feature_columns: tuple[str, ...]
    metrics: ForecastMetrics
    test_predictions: pd.DataFrame
    future_forecast: pd.DataFrame


def _validate_table_name(table_name: str) -> str:
    """Ellenőrzi a táblanevet a TABLE_SPECS alapján és visszaadja az értékoszlopot."""
    if table_name not in TABLE_SPECS:
        allowed = ", ".join(sorted(TABLE_SPECS.keys()))
        raise ValueError(
            f"Ismeretlen táblanév: '{table_name}'. Engedélyezett táblák: {allowed}"
        )
    return TABLE_SPECS[table_name].value_column


def _validate_columns(df: pd.DataFrame, required: Sequence[str]) -> None:
    """Ellenőrzi, hogy a kötelező oszlopok léteznek-e a DataFrame-ben."""
    missing = [col for col in required if col not in df.columns]
    if missing:
        raise ValueError(
            f"Hiányzó kötelező oszlop(ok) a DataFrame-ben: {', '.join(missing)}"
        )


def _default_cluster_features(
    df: pd.DataFrame, table_name: str, value_column: str
) -> list[str]:
    """Kiválasztja a táblatípushoz illő alapértelmezett klaszterezési jellemzőket."""
    features = [value_column]
    # Korábbi többdimenziós megoldás (az is_weekend / hour eltolta a fogyasztási sávokat):
    # if table_name in INTRADAY_TABLES and "hour" in df.columns:
    #     features.append("hour")
    # if "is_weekend" in df.columns:
    #     features.append("is_weekend")
    # if table_name == "energy_daily" and "rolling_mean_7D" in df.columns:
    #     features.append("rolling_mean_7D")
    return features


def _default_anomaly_features(
    df: pd.DataFrame, table_name: str, value_column: str
) -> list[str]:
    """Kiválasztja a táblatípushoz illő alapértelmezett anomália-jellemzőket."""
    features = [value_column]
    if table_name in INTRADAY_TABLES:
        if "hour" in df.columns:
            features.append("hour")
        if "is_weekend" in df.columns:
            features.append("is_weekend")
    return features


def _extract_numeric_matrix(
    df: pd.DataFrame, feature_columns: Sequence[str]
) -> pd.DataFrame:
    """Numerikus mátrixot készít a megadott oszlopokból az sklearn modellekhez."""
    if not feature_columns:
        raise ValueError("Legalább egy bemeneti jellemzőoszlop megadása kötelező.")

    _validate_columns(df, feature_columns)
    matrix = pd.DataFrame(index=df.index)

    for col in feature_columns:
        series = df[col]
        if pd.api.types.is_datetime64_any_dtype(series):
            raise ValueError(
                f"A(z) '{col}' dátum-idő oszlop nem használható közvetlenül numerikus jellemzőként."
            )
        if pd.api.types.is_bool_dtype(series):
            matrix[col] = series.astype(int)
            continue

        converted = pd.to_numeric(series, errors="coerce")
        if (series.notna() & converted.isna()).any():
            raise ValueError(
                f"A(z) '{col}' oszlop nem numerikus értékeket tartalmaz, nem használható az ML modellben."
            )
        matrix[col] = converted

    return matrix


def _build_regressor(
    model_type: ModelType, random_state: int
) -> RandomForestRegressor | GradientBoostingRegressor:
    """Létrehozza a kért regressziós modellt alapértelmezett paraméterekkel."""
    if model_type == "random_forest":
        return RandomForestRegressor(n_estimators=100, random_state=random_state)
    if model_type == "gradient_boosting":
        return GradientBoostingRegressor(random_state=random_state)
    raise ValueError(
        f"Ismeretlen modell típus: '{model_type}'. "
        "Engedélyezett: 'random_forest', 'gradient_boosting'."
    )


def cluster_consumption(
    df: pd.DataFrame,
    table_name: str,
    n_clusters: int = 3,
    feature_columns: Sequence[str] | None = None,
    random_state: int = 42,
    mark_outliers: bool = True,
    iqr_factor: float = 1.5,
) -> ClusteringResult:
    """K-Means klaszterezést végez fogyasztási profilok azonosítására,
    átlagfogyasztás szerint rendezi a klasztereket, az IQR-alapú outliereket
    külön ('kiugró', cluster=-1) csoportként jelöli, és kiszámítja a Silhouette score-t."""
    value_column = _validate_table_name(table_name)
    if isinstance(n_clusters, bool) or not isinstance(n_clusters, int) or n_clusters < 2:
        raise ValueError("A klaszterszámnak (n_clusters) legalább 2 egész számnak kell lennie.")
    if (
        isinstance(iqr_factor, bool)
        or not isinstance(iqr_factor, (int, float))
        or float(iqr_factor) <= 0
    ):
        raise ValueError("Az iqr_factor értékének pozitív számnak kell lennie.")

    selected_features = (
        _default_cluster_features(df, table_name, value_column)
        if feature_columns is None
        else list(dict.fromkeys(feature_columns))
    )
    if not selected_features:
        raise ValueError("Legalább egy klaszterezési jellemző megadása kötelező.")

    _validate_columns(df, (value_column, *selected_features))
    work = df.copy()
    feature_matrix = _extract_numeric_matrix(work, selected_features)
    value_series = _extract_numeric_matrix(work, (value_column,))[value_column]

    valid_mask = feature_matrix.notna().all(axis=1) & value_series.notna()
    valid_df = work.loc[valid_mask].copy().reset_index(drop=True)
    valid_x = feature_matrix.loc[valid_mask].reset_index(drop=True)
    valid_df[value_column] = value_series.loc[valid_mask].to_numpy()

    if len(valid_df) <= n_clusters:
        raise ValueError(
            f"Túl kevés érvényes adat ({len(valid_df)} sor) a {n_clusters} klaszterhez; "
            f"a Silhouette score számításához legalább {n_clusters + 1} sor szükséges."
        )

    distinct_rows = len(valid_x.drop_duplicates())
    if distinct_rows < 2:
        raise ValueError(
            "A klaszterezés csak 1 elkülönülő csoportot talált (az adatok valószínűleg konstansak)."
        )
    if distinct_rows < n_clusters:
        raise ValueError(
            f"Túl kevés különböző adatpont ({distinct_rows}) a {n_clusters} klaszter kialakításához."
        )

    # IQR-alapú outlier-elkülönítés, hogy a szélsőséges pontok ne húzzák el a K-Means középpontokat.
    outlier_mask = pd.Series(False, index=valid_df.index)
    if mark_outliers:
        q1 = float(valid_df[value_column].quantile(0.25))
        q3 = float(valid_df[value_column].quantile(0.75))
        iqr = q3 - q1
        if iqr > 0:
            lower_bound = q1 - float(iqr_factor) * iqr
            upper_bound = q3 + float(iqr_factor) * iqr
            candidate_outliers = (valid_df[value_column] < lower_bound) | (
                valid_df[value_column] > upper_bound
            )
            inlier_candidate_x = valid_x.loc[~candidate_outliers]
            if (
                len(inlier_candidate_x) > n_clusters
                and len(inlier_candidate_x.drop_duplicates()) >= n_clusters
            ):
                outlier_mask = candidate_outliers

    inlier_mask = ~outlier_mask
    inlier_x = valid_x.loc[inlier_mask]
    inlier_values = valid_df.loc[inlier_mask, value_column]

    scaler = StandardScaler()
    x_scaled = scaler.fit_transform(inlier_x)

    kmeans = KMeans(n_clusters=n_clusters, n_init="auto", random_state=random_state)
    raw_labels = kmeans.fit_predict(x_scaled)

    unique_raw = np.unique(raw_labels)
    if len(unique_raw) < 2:
        raise ValueError(
            "A klaszterezés csak 1 elkülönülő csoportot talált (az adatok valószínűleg konstansak)."
        )

    # A klaszterazonosítókat a céloszlop átlaga alapján növekvő sorrendbe rendezzük,
    # így a 0-s klaszter mindig a legalacsonyabb fogyasztást jelöli.
    inlier_means = (
        pd.DataFrame({"_raw_cluster": raw_labels, "_val": inlier_values.to_numpy()})
        .groupby("_raw_cluster")["_val"]
        .mean()
        .sort_values(ascending=True)
    )
    ordered_raw_ids = inlier_means.index.tolist()
    cluster_remap = {old_id: new_id for new_id, old_id in enumerate(ordered_raw_ids)}
    ordered_inlier_labels = np.array(
        [cluster_remap[label] for label in raw_labels], dtype=int
    )

    score = float(silhouette_score(x_scaled, ordered_inlier_labels))
    label_names = CLUSTER_LABELS_BY_COUNT.get(len(ordered_raw_ids))

    full_cluster_ids = np.full(len(valid_df), OUTLIER_CLUSTER_ID, dtype=int)
    full_cluster_ids[inlier_mask.to_numpy()] = ordered_inlier_labels

    valid_df["cluster"] = full_cluster_ids
    valid_df["cluster_label"] = [
        OUTLIER_CLUSTER_LABEL
        if cid == OUTLIER_CLUSTER_ID
        else (label_names[cid] if label_names is not None else f"klaszter_{cid + 1}")
        for cid in full_cluster_ids
    ]

    cluster_summary = (
        valid_df.groupby(["cluster", "cluster_label"], as_index=False)[value_column]
        .agg(count="count", mean="mean", min="min", max="max")
        .assign(_is_outlier=lambda d: d["cluster"] < 0)
        .sort_values(["_is_outlier", "cluster"])
        .drop(columns=["_is_outlier"])
        .reset_index(drop=True)
    )

    return ClusteringResult(
        table_name=table_name,
        n_clusters=len(ordered_raw_ids),
        silhouette_score=score,
        feature_columns=tuple(selected_features),
        df=valid_df,
        cluster_summary=cluster_summary,
    )


def detect_anomalies(
    df: pd.DataFrame,
    table_name: str,
    contamination: float = 0.05,
    feature_columns: Sequence[str] | None = None,
    random_state: int = 42,
) -> AnomalyResult:
    """Isolation Forest segítségével megjelöli a szokatlan mérési pontokat
    (is_anomaly) és kiszámítja az anomália pontszámukat (anomaly_score)."""
    value_column = _validate_table_name(table_name)
    if (
        isinstance(contamination, bool)
        or not isinstance(contamination, (int, float))
        or not (0.0 < float(contamination) <= 0.5)
    ):
        raise ValueError("A contamination értékének (0.0, 0.5] tartományba kell esnie.")

    selected_features = (
        _default_anomaly_features(df, table_name, value_column)
        if feature_columns is None
        else list(dict.fromkeys(feature_columns))
    )
    if not selected_features:
        raise ValueError("Legalább egy anomáliadetektálási jellemző megadása kötelező.")

    _validate_columns(df, (value_column, *selected_features))
    work = df.copy()
    feature_matrix = _extract_numeric_matrix(work, selected_features)
    value_series = _extract_numeric_matrix(work, (value_column,))[value_column]

    valid_mask = feature_matrix.notna().all(axis=1) & value_series.notna()
    valid_df = work.loc[valid_mask].copy().reset_index(drop=True)
    valid_x = feature_matrix.loc[valid_mask].reset_index(drop=True)

    if len(valid_df) < MIN_ANOMALY_ROWS:
        raise ValueError(
            f"Túl kevés érvényes adat ({len(valid_df)} sor) az anomáliadetektáláshoz; "
            f"legalább {MIN_ANOMALY_ROWS} sor szükséges."
        )

    scaler = StandardScaler()
    x_scaled = scaler.fit_transform(valid_x)

    model = IsolationForest(
        contamination=float(contamination), random_state=random_state
    )
    predictions = model.fit_predict(x_scaled)
    scores = model.decision_function(x_scaled)

    valid_df["is_anomaly"] = predictions == -1
    valid_df["anomaly_score"] = scores.astype(float)
    anomaly_count = int(valid_df["is_anomaly"].sum())

    return AnomalyResult(
        table_name=table_name,
        contamination=float(contamination),
        anomaly_count=anomaly_count,
        feature_columns=tuple(selected_features),
        df=valid_df,
    )


def add_lag_features(
    df: pd.DataFrame, value_column: str, lags: Sequence[int]
) -> pd.DataFrame:
    """Időrendbe rendezés után eltolt (lag_<k>) oszlopokat ad a DataFrame-hez."""
    _validate_columns(df, ("timestamp", value_column))
    if not lags:
        raise ValueError("Legalább egy lag értéket meg kell adni.")

    for lag in lags:
        if isinstance(lag, bool) or not isinstance(lag, int) or lag <= 0:
            raise ValueError(f"Érvénytelen lag érték: {lag!r}. Csak pozitív egész szám adható meg.")

    work = df.copy()
    work["timestamp"] = pd.to_datetime(work["timestamp"])
    work = work.sort_values("timestamp").reset_index(drop=True)

    for lag in lags:
        work[f"lag_{lag}"] = work[value_column].shift(lag)

    return work


def evaluate_forecast(
    y_true: Sequence[float] | pd.Series, y_pred: Sequence[float] | np.ndarray
) -> ForecastMetrics:
    """Kiszámítja az előrejelzés MAE és RMSE hibametrikáit."""
    true_arr = np.asarray(y_true, dtype=float)
    pred_arr = np.asarray(y_pred, dtype=float)

    if true_arr.ndim != 1 or pred_arr.ndim != 1:
        raise ValueError("Az y_true és y_pred bemeneteknek egydimenziósnak kell lenniük.")
    if len(true_arr) == 0:
        raise ValueError("Üres bemenetre nem számítható kiértékelési metrika.")
    if len(true_arr) != len(pred_arr):
        raise ValueError(
            f"Az y_true ({len(true_arr)}) és az y_pred ({len(pred_arr)}) hossza nem egyezik."
        )
    if np.isnan(true_arr).any() or np.isnan(pred_arr).any():
        raise ValueError("Az y_true és y_pred nem tartalmazhat NaN értéket.")

    mae = float(mean_absolute_error(true_arr, pred_arr))
    rmse = float(np.sqrt(mean_squared_error(true_arr, pred_arr)))
    return ForecastMetrics(mae=mae, rmse=rmse)


def train_and_forecast(
    df: pd.DataFrame,
    table_name: str,
    horizon: int | None = None,
    model_type: ModelType = "random_forest",
    test_size: float = 0.2,
    lags: Sequence[int] | None = None,
    random_state: int = 42,
) -> ForecastResult:
    """Időrendi train/test szétválasztással betanít egy regressziós modellt,
    kiszámítja a MAE és RMSE metrikákat, majd rekurzívan előrejelez horizon lépést."""
    value_column = _validate_table_name(table_name)
    _validate_columns(df, ("timestamp", value_column))

    if model_type not in ("random_forest", "gradient_boosting"):
        raise ValueError(
            f"Ismeretlen modell típus: '{model_type}'. "
            "Engedélyezett: 'random_forest', 'gradient_boosting'."
        )
    if (
        isinstance(test_size, bool)
        or not isinstance(test_size, (int, float))
        or not (0.0 < float(test_size) <= 0.5)
    ):
        raise ValueError("A test_size értékének (0.0, 0.5] tartományba kell esnie.")

    active_horizon = DEFAULT_FORECAST_HORIZONS[table_name] if horizon is None else horizon
    if isinstance(active_horizon, bool) or not isinstance(active_horizon, int) or active_horizon <= 0:
        raise ValueError("A horizon értékének pozitív egész számnak kell lennie.")

    raw_lags = DEFAULT_LAGS[table_name] if lags is None else lags
    active_lags = list(dict.fromkeys(raw_lags))
    if not active_lags:
        raise ValueError("Legalább egy lag értéket meg kell adni az előrejelzéshez.")

    work = df[["timestamp", value_column]].copy()
    work["timestamp"] = pd.to_datetime(work["timestamp"], errors="coerce")
    work[value_column] = pd.to_numeric(work[value_column], errors="coerce")
    work = work.dropna(subset=["timestamp", value_column])
    work = (
        work.sort_values("timestamp")
        .drop_duplicates(subset=["timestamp"], keep="last")
        .reset_index(drop=True)
    )

    is_intraday = table_name in INTRADAY_TABLES
    work["day_of_week"] = work["timestamp"].dt.dayofweek.astype(int)
    work["is_weekend"] = (work["day_of_week"] >= 5).astype(int)
    if is_intraday:
        work["hour"] = work["timestamp"].dt.hour.astype(int)

    work = add_lag_features(work, value_column=value_column, lags=active_lags)

    calendar_cols = ["day_of_week", "is_weekend"] + (["hour"] if is_intraday else [])
    lag_cols = [f"lag_{lag}" for lag in active_lags]
    feature_columns = tuple([*calendar_cols, *lag_cols])

    model_df = work.dropna(subset=[value_column, *feature_columns]).reset_index(drop=True)
    if len(model_df) < MIN_FORECAST_ROWS:
        raise ValueError(
            f"Túl kevés tanítható minta ({len(model_df)} sor) a lag jellemzők levonása után; "
            f"legalább {MIN_FORECAST_ROWS} sor szükséges."
        )

    # Szigorúan időrendi szétválasztás (keverés nélkül), hogy ne szivárogjon jövőbeli adat.
    test_count = max(1, int(round(len(model_df) * float(test_size))))
    split_idx = len(model_df) - test_count
    if split_idx < 2:
        raise ValueError(
            f"Túl kevés tanítóminta ({split_idx} sor) maradt a train/test vágás után."
        )

    feature_list = list(feature_columns)
    train_df = model_df.iloc[:split_idx]
    test_df = model_df.iloc[split_idx:]

    eval_model = _build_regressor(model_type, random_state=random_state)
    eval_model.fit(train_df[feature_list], train_df[value_column])
    raw_test_pred = eval_model.predict(test_df[feature_list])
    clipped_test_pred = np.clip(raw_test_pred, 0.0, None)

    metrics = evaluate_forecast(test_df[value_column], clipped_test_pred)
    test_predictions = pd.DataFrame(
        {
            "timestamp": test_df["timestamp"].to_numpy(),
            "actual": test_df[value_column].to_numpy(dtype=float),
            "predicted": clipped_test_pred.astype(float),
        }
    )

    final_model = _build_regressor(model_type, random_state=random_state)
    final_model.fit(model_df[feature_list], model_df[value_column])

    last_ts = work["timestamp"].iloc[-1]
    future_timestamps = pd.date_range(
        start=last_ts, periods=active_horizon + 1, freq=TABLE_FREQS[table_name]
    )[1:]
    history_values = work[value_column].astype(float).tolist()

    forecast_values: list[float] = []
    for ts in future_timestamps:
        row_features: dict[str, int | float] = {
            "day_of_week": int(ts.dayofweek),
            "is_weekend": int(ts.dayofweek >= 5),
        }
        if is_intraday:
            row_features["hour"] = int(ts.hour)
        for lag in active_lags:
            row_features[f"lag_{lag}"] = float(history_values[-lag])

        x_next = pd.DataFrame([row_features], columns=feature_list)
        pred_val = max(0.0, float(final_model.predict(x_next)[0]))
        history_values.append(pred_val)
        forecast_values.append(pred_val)

    future_forecast = pd.DataFrame(
        {
            "timestamp": future_timestamps,
            f"predicted_{value_column}": forecast_values,
        }
    )

    return ForecastResult(
        table_name=table_name,
        target_column=value_column,
        model_name=model_type,
        feature_columns=feature_columns,
        metrics=metrics,
        test_predictions=test_predictions,
        future_forecast=future_forecast,
    )
