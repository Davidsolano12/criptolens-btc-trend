"""Análisis descriptivo: retornos, volatilidad, drawdowns y correlaciones de los 20 activos."""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

BASE_DIR = Path(__file__).resolve().parents[2]
FEATURES_PATH = BASE_DIR / "data" / "processed" / "features_daily.parquet"
REPORTS_DIR = BASE_DIR / "reports"

TRADING_DAYS = 365  # cripto opera todos los días; se usa el mismo factor para todos los activos por consistencia


def summarize_risk_return(features: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for ticker, g in features.groupby("ticker"):
        ret = g.sort_values("fecha")["retorno_1d"].dropna()
        close = g.sort_values("fecha")["cierre"]
        cum_max = close.cummax()
        drawdown = close / cum_max - 1
        rows.append({
            "ticker": ticker,
            "retorno_medio_anualizado": ret.mean() * TRADING_DAYS,
            "volatilidad_anualizada": ret.std() * np.sqrt(TRADING_DAYS),
            "asimetria": ret.skew(),
            "curtosis": ret.kurt(),
            "drawdown_maximo": drawdown.min(),
            "beta_sp500_prom": g["beta_sp500_60d"].mean() if "beta_sp500_60d" in g else np.nan,
            "corr_btc_prom": g["corr_btc_30d"].mean() if "corr_btc_30d" in g else np.nan,
        })
    return pd.DataFrame(rows).set_index("ticker").sort_values("volatilidad_anualizada")


def correlation_matrix(features: pd.DataFrame) -> pd.DataFrame:
    wide_ret = features.pivot(index="fecha", columns="ticker", values="retorno_1d")
    return wide_ret.corr()


def main() -> None:
    features = pd.read_parquet(FEATURES_PATH)
    REPORTS_DIR.mkdir(parents=True, exist_ok=True)

    summary = summarize_risk_return(features)
    summary_path = REPORTS_DIR / "resumen_riesgo_retorno.csv"
    summary.to_csv(summary_path)
    print("=== Resumen riesgo-retorno (anualizado) ===")
    print(summary.round(3).to_string())
    print(f"\nGuardado en {summary_path}")

    corr = correlation_matrix(features)
    corr_path = REPORTS_DIR / "matriz_correlaciones.csv"
    corr.to_csv(corr_path)
    print(f"\nMatriz de correlaciones guardada en {corr_path}")

    print("\n=== Correlación de cada activo con BTC-USD ===")
    print(corr["BTC-USD"].sort_values(ascending=False).round(3).to_string())


if __name__ == "__main__":
    main()
