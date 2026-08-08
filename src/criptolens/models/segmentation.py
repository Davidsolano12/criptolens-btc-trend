"""Segmentación K-Means de activos por perfil riesgo-retorno (historia de usuario 5 del plan)."""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.cluster import KMeans
from sklearn.metrics import silhouette_score
from sklearn.preprocessing import StandardScaler

from criptolens.eda import FEATURES_PATH, REPORTS_DIR, summarize_risk_return

CLUSTER_FEATURES = [
    "retorno_medio_anualizado",
    "volatilidad_anualizada",
    "asimetria",
    "curtosis",
    "drawdown_maximo",
    "corr_btc_prom",
]


def select_k(X: np.ndarray, k_range: range = range(3, 6)) -> tuple[int, dict[int, float]]:
    scores = {}
    for k in k_range:
        labels = KMeans(n_clusters=k, n_init=10, random_state=42).fit_predict(X)
        scores[k] = silhouette_score(X, labels)
    best_k = max(scores, key=scores.get)
    return best_k, scores


def run_clustering(summary: pd.DataFrame) -> tuple[pd.DataFrame, int, dict[int, float]]:
    data = summary[CLUSTER_FEATURES].copy()
    # Beta y correlación con BTC no aplican a BTC mismo ni al benchmark de mercado; se imputan con la mediana
    data = data.fillna(data.median())

    scaler = StandardScaler()
    X = scaler.fit_transform(data)

    best_k, scores = select_k(X)
    model = KMeans(n_clusters=best_k, n_init=10, random_state=42)
    labels = model.fit_predict(X)

    result = summary.copy()
    result["cluster"] = labels
    return result, best_k, scores


def characterize_clusters(result: pd.DataFrame) -> pd.DataFrame:
    return result.groupby("cluster")[CLUSTER_FEATURES].mean().join(
        result.groupby("cluster").size().rename("n_activos")
    )


def main() -> None:
    features = pd.read_parquet(FEATURES_PATH)
    summary = summarize_risk_return(features)

    result, best_k, scores = run_clustering(summary)

    print("=== Coeficiente de silueta por k ===")
    for k, s in scores.items():
        marker = "  <- seleccionado" if k == best_k else ""
        print(f"  k={k}: silueta={s:.3f}{marker}")

    print(f"\n=== Asignación de clústeres (k={best_k}) ===")
    print(result[["cluster"] + CLUSTER_FEATURES].round(3).sort_values("cluster").to_string())

    char = characterize_clusters(result)
    print("\n=== Caracterización de clústeres (promedios) ===")
    print(char.round(3).to_string())

    REPORTS_DIR.mkdir(parents=True, exist_ok=True)
    result.to_csv(REPORTS_DIR / "segmentacion_kmeans.csv")
    char.to_csv(REPORTS_DIR / "caracterizacion_clusters.csv")
    print(f"\nGuardado en {REPORTS_DIR / 'segmentacion_kmeans.csv'}")

    if scores[best_k] < 0.45:
        print(
            f"\n[aviso] La silueta obtenida ({scores[best_k]:.3f}) no alcanza el umbral "
            "de 0.45 definido en el criterio de éxito del plan (sección 1.4). "
            "Los clústeres deben revisarse antes de presentarse como definitivos."
        )


if __name__ == "__main__":
    main()
