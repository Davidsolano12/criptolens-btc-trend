"""Sistema de señales por reglas y umbrales para la tendencia de BTC-USD.

Es la vía de "degradación controlada" que el propio plan de CriptoLens contempla
(sección 1.3, "criterio de renuncia") cuando el clasificador de ML no supera la línea
base: en vez de forzar una predicción todos los días, el sistema solo emite señal
cuando varios indicadores coinciden en la misma dirección, y se abstiene el resto de
los días. Se evalúa en dos horizontes decididos de antemano (no ajustados a partir del
resultado): 1 día (el horizonte original del plan) y 5 días (~1 semana de trading),
bajo la hipótesis de que el ruido de un solo día puede ahogar una señal que sí exista
a un plazo algo mayor.

Advertencia metodológica: al reportar dos horizontes se corre un riesgo leve de
comparación múltiple. Ninguno de los dos se elige después de ver cuál "gana"; ambos
se reportan siempre, y ninguno se usa para decidir un tercer horizonte a posteriori.
"""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

BASE_DIR = Path(__file__).resolve().parents[2].parent
FEATURES_PATH = BASE_DIR / "data" / "processed" / "features_daily.parquet"
REPORTS_DIR = BASE_DIR / "reports"

TARGET_TICKER = "BTC-USD"
HORIZONS = [1, 5]
MIN_VOTES = 2  # de 3 indicadores posibles; decidido a priori (mayoría simple), no ajustado


def _votes(row: pd.Series) -> int:
    """Suma votos direccionales de tres indicadores independientes entre sí.

    - Tendencia: MA7 por encima/debajo de MA21.
    - Momentum: histograma de MACD positivo/negativo.
    - Reversión: RSI en sobreventa (<30, vota alcista) o sobrecompra (>70, vota bajista);
      RSI neutro no vota.
    """
    v = 0
    v += 1 if row["ma_ratio_7_21"] > 0 else -1
    v += 1 if row["macd_hist"] > 0 else -1
    if row["rsi_14"] < 30:
        v += 1
    elif row["rsi_14"] > 70:
        v -= 1
    return v


def build_signals(features: pd.DataFrame, horizon: int) -> pd.DataFrame:
    btc = features[features["ticker"] == TARGET_TICKER].sort_values("fecha").reset_index(drop=True)
    btc["voto"] = btc.apply(_votes, axis=1)
    btc["senal"] = np.select(
        [btc["voto"] >= MIN_VOTES, btc["voto"] <= -MIN_VOTES],
        [1, -1],
        default=0,  # 0 = abstención, no se emite señal
    )
    btc["etiqueta"] = np.sign(btc["cierre"].shift(-horizon) - btc["cierre"])
    btc = btc.iloc[:-horizon]
    return btc[["fecha", "voto", "senal", "etiqueta"]].dropna()


def evaluate(signals: pd.DataFrame) -> dict:
    total = len(signals)
    con_senal = signals[signals["senal"] != 0]
    cobertura = len(con_senal) / total if total else np.nan

    if len(con_senal) == 0:
        return {"cobertura": 0.0, "n_dias_con_senal": 0, "accuracy_con_senal": np.nan,
                "accuracy_siempre_sube": np.nan, "ventaja_pp": np.nan}

    aciertos = (con_senal["senal"] == con_senal["etiqueta"]).mean()
    # Línea base sobre el mismo subconjunto de días: predecir siempre "sube" (clase mayoritaria histórica)
    baseline_subset = (con_senal["etiqueta"] == 1).mean()
    baseline_general = (signals["etiqueta"] == 1).mean()

    return {
        "cobertura": cobertura,
        "n_dias_con_senal": len(con_senal),
        "accuracy_con_senal": aciertos,
        "accuracy_siempre_sube_subconjunto": baseline_subset,
        "accuracy_siempre_sube_general": baseline_general,
        "ventaja_pp": (aciertos - baseline_subset) * 100,
    }


def main() -> None:
    features = pd.read_parquet(FEATURES_PATH)
    rows = []
    for horizon in HORIZONS:
        signals = build_signals(features, horizon)
        result = evaluate(signals)
        result["horizonte_dias"] = horizon
        rows.append(result)
        print(f"=== Horizonte {horizon} día(s) ===")
        for k, v in result.items():
            if k == "horizonte_dias":
                continue
            print(f"  {k}: {v:.3f}" if isinstance(v, float) else f"  {k}: {v}")
        print()

    summary = pd.DataFrame(rows).set_index("horizonte_dias")
    REPORTS_DIR.mkdir(parents=True, exist_ok=True)
    summary.to_csv(REPORTS_DIR / "resultados_sistema_reglas.csv")
    print(f"Guardado en {REPORTS_DIR / 'resultados_sistema_reglas.csv'}")

    print("\n=== Lectura ===")
    for horizon, row in summary.iterrows():
        if pd.isna(row["ventaja_pp"]):
            continue
        veredicto = "por encima" if row["ventaja_pp"] >= 3 else "por debajo de o cerca de"
        print(f"Horizonte {horizon}d: cobertura {row['cobertura']:.0%} de los días, "
              f"ventaja {veredicto} el umbral de 3pp ({row['ventaja_pp']:+.1f}pp) "
              f"sobre {row['n_dias_con_senal']:.0f} días con señal.")


if __name__ == "__main__":
    main()
