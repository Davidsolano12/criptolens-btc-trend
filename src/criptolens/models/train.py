"""Clasificador de tendencia diaria de Bitcoin, con validación walk-forward.

Sigue el diseño del plan CriptoLens (secciones 1.4, 2.3 y 4.3):
- Predice el signo del retorno de BTC-USD en t+1 usando información disponible hasta t.
- Compara regresión logística, Random Forest y XGBoost contra la línea base ingenua
  (predecir siempre la clase mayoritaria).
- Valida con ventanas expansivas (walk-forward) y un día de embargo entre train y test,
  nunca con partición aleatoria.
- Incluye la prueba de fuga temporal (etiquetas aleatorias) exigida en la sección 4.3.
"""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, f1_score, matthews_corrcoef, brier_score_loss
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from xgboost import XGBClassifier

BASE_DIR = Path(__file__).resolve().parents[2].parent
FEATURES_PATH = BASE_DIR / "data" / "processed" / "features_daily.parquet"
REPORTS_DIR = BASE_DIR / "reports"

TARGET_TICKER = "BTC-USD"
EMBARGO_DAYS = 1
N_TEST_WINDOWS = 12          # número de bloques de prueba en la validación walk-forward
TEST_WINDOW_SIZE = 21        # ~1 mes de trading por bloque
MIN_TRAIN_SIZE = 180         # mínimo de días para el primer entrenamiento

FEATURE_COLUMNS = [
    "retorno_1d", "retorno_7d", "roc_3d", "roc_14d", "ma_ratio_7_21", "rsi_14",
    "macd", "macd_signal", "macd_hist",
    "bb_pct_b", "bb_bandwidth", "atr_14", "stoch_k_14",
    "volatilidad_30d", "volumen_relativo_20d", "drawdown",
    "beta_sp500_60d", "fear_greed",
    # corr_btc_30d se excluye: no está definida para BTC-USD consigo mismo (siempre NaN).
]

MODELS = {
    "regresion_logistica": lambda: make_pipeline(
        StandardScaler(), LogisticRegression(max_iter=5000, class_weight="balanced")
    ),
    "random_forest": lambda: RandomForestClassifier(
        n_estimators=300, max_depth=5, min_samples_leaf=10, class_weight="balanced", random_state=42
    ),
    "xgboost": lambda: XGBClassifier(
        n_estimators=300, max_depth=3, learning_rate=0.05, subsample=0.8,
        colsample_bytree=0.8, eval_metric="logloss", random_state=42,
    ),
}


def build_dataset() -> pd.DataFrame:
    features = pd.read_parquet(FEATURES_PATH)
    btc = features[features["ticker"] == TARGET_TICKER].sort_values("fecha").reset_index(drop=True)
    btc["etiqueta"] = (btc["cierre"].shift(-1) > btc["cierre"]).astype(int)
    # La última fila no tiene "mañana" conocido todavía: se descarta del entrenamiento/evaluación.
    btc = btc.iloc[:-1]
    cols = ["fecha"] + FEATURE_COLUMNS + ["etiqueta"]
    btc = btc[cols].dropna().reset_index(drop=True)
    return btc


def walk_forward_splits(n: int) -> list[tuple[np.ndarray, np.ndarray]]:
    """Ventanas expansivas: el train crece, el test es un bloque contiguo posterior,
    con un embargo de EMBARGO_DAYS entre el final del train y el inicio del test."""
    splits = []
    first_test_start = max(MIN_TRAIN_SIZE, n - N_TEST_WINDOWS * TEST_WINDOW_SIZE)
    test_start = first_test_start
    while test_start + TEST_WINDOW_SIZE <= n:
        train_end = test_start - EMBARGO_DAYS
        test_end = test_start + TEST_WINDOW_SIZE
        train_idx = np.arange(0, train_end)
        test_idx = np.arange(test_start, test_end)
        if len(train_idx) >= MIN_TRAIN_SIZE:
            splits.append((train_idx, test_idx))
        test_start = test_end
    return splits


def evaluate_model(model_fn, X: pd.DataFrame, y: pd.Series, splits) -> pd.DataFrame:
    rows = []
    for train_idx, test_idx in splits:
        X_train, y_train = X.iloc[train_idx], y.iloc[train_idx]
        X_test, y_test = X.iloc[test_idx], y.iloc[test_idx]

        model = model_fn()
        model.fit(X_train, y_train)
        proba = model.predict_proba(X_test)[:, 1]
        pred = (proba >= 0.5).astype(int)

        baseline_pred = np.full_like(y_test, y_train.mode()[0])

        rows.append({
            "test_start": test_idx[0],
            "n_test": len(test_idx),
            "accuracy": accuracy_score(y_test, pred),
            "f1": f1_score(y_test, pred, zero_division=0),
            "mcc": matthews_corrcoef(y_test, pred) if len(set(y_test)) > 1 else np.nan,
            "brier": brier_score_loss(y_test, proba),
            "accuracy_baseline": accuracy_score(y_test, baseline_pred),
        })
    return pd.DataFrame(rows)


def leakage_sanity_check(model_fn, X: pd.DataFrame, y: pd.Series, splits) -> float:
    """Prueba de etiquetas aleatorias (sección 4.3): con la etiqueta permutada,
    el modelo no debería poder hacerlo mejor que el azar."""
    rng = np.random.default_rng(42)
    y_shuffled = pd.Series(rng.permutation(y.values), index=y.index)
    results = evaluate_model(model_fn, X, y_shuffled, splits)
    return results["accuracy"].mean()


def main() -> None:
    dataset = build_dataset()
    X = dataset[FEATURE_COLUMNS]
    y = dataset["etiqueta"]

    print(f"Dataset: {len(dataset)} días de BTC-USD con features completas "
          f"({dataset['fecha'].min().date()} a {dataset['fecha'].max().date()})")
    print(f"Balance de clases: {y.mean():.1%} días alcistas\n")

    splits = walk_forward_splits(len(dataset))
    print(f"Validación walk-forward: {len(splits)} ventanas de prueba de {TEST_WINDOW_SIZE} días, "
          f"embargo de {EMBARGO_DAYS} día(s)\n")

    all_results = {}
    for name, model_fn in MODELS.items():
        results = evaluate_model(model_fn, X, y, splits)
        all_results[name] = results

    summary_rows = []
    for name, results in all_results.items():
        summary_rows.append({
            "modelo": name,
            "accuracy": results["accuracy"].mean(),
            "f1": results["f1"].mean(),
            "mcc": results["mcc"].mean(),
            "brier": results["brier"].mean(),
            "accuracy_linea_base": results["accuracy_baseline"].mean(),
            "ventaja_pp": (results["accuracy"].mean() - results["accuracy_baseline"].mean()) * 100,
        })
    # Se ordena por MCC, no por F1: el propio plan (sección 6.1) señala que MCC "resiste
    # mejor el desbalance de clases" y no se deja engañar por un modelo que colapsa a la
    # clase mayoritaria, que es justo el riesgo que ya se vio con F1 en la primera corrida.
    summary = pd.DataFrame(summary_rows).set_index("modelo").sort_values("mcc", ascending=False)

    print("=== Resultados walk-forward (promedio sobre todas las ventanas de prueba) ===")
    print(summary.round(4).to_string())

    champion = summary.index[0]
    print(f"\nModelo campeón (mayor MCC): {champion}")
    meets_bar = summary.loc[champion, "accuracy"] >= 0.58 and summary.loc[champion, "f1"] >= 0.58
    beats_baseline = summary.loc[champion, "ventaja_pp"] >= 3
    print(f"¿Cumple el umbral mínimo del plan (accuracy y F1 >= 0.58)? {'Sí' if meets_bar else 'No'}")
    print(f"¿Supera la línea base por >= 3 puntos porcentuales? {'Sí' if beats_baseline else 'No'}")

    print("\n=== Prueba de fuga temporal (etiquetas permutadas al azar) ===")
    champion_fn = MODELS[champion]
    shuffled_acc = leakage_sanity_check(champion_fn, X, y, splits)
    print(f"Accuracy del modelo campeón con etiquetas aleatorias: {shuffled_acc:.3f} "
          f"(debe rondar 0.50; muy por encima indicaría fuga de información)")

    REPORTS_DIR.mkdir(parents=True, exist_ok=True)
    summary.to_csv(REPORTS_DIR / "resultados_modelos_btc.csv")
    for name, results in all_results.items():
        results.to_csv(REPORTS_DIR / f"walkforward_detalle_{name}.csv", index=False)
    print(f"\nResultados guardados en {REPORTS_DIR}")


if __name__ == "__main__":
    main()
