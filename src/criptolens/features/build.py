"""Construye la tabla de features (capa oro) a partir de los precios crudos (capa bronce).

Regla de oro (sección 2.2 del plan CriptoLens): cada fila usa únicamente información
disponible hasta su propia fecha. Ninguna ventana móvil mira hacia adelante.
"""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

from criptolens.features import technical as ta

BASE_DIR = Path(__file__).resolve().parents[3]
RAW_PATH = BASE_DIR / "data" / "raw" / "precios_diarios.parquet"
SENTIMENT_PATH = BASE_DIR / "data" / "raw" / "fear_greed.parquet"
PROCESSED_DIR = BASE_DIR / "data" / "processed"

FEATURE_SET_VERSION = "v2"  # v2: agrega Bollinger, ATR, estocástico, ROC multi-horizonte y Fear&Greed
MARKET_TICKER = "^GSPC"
REFERENCE_CRYPTO = "BTC-USD"


def _load_wide(df: pd.DataFrame, value_col: str) -> pd.DataFrame:
    return df.pivot(index="fecha", columns="ticker", values=value_col).sort_index()


def build_features(df: pd.DataFrame, sentiment: pd.DataFrame | None = None) -> pd.DataFrame:
    wide_close = _load_wide(df, "cierre")
    wide_high = _load_wide(df, "maximo")
    wide_low = _load_wide(df, "minimo")

    # Calendario diario completo (cripto opera 365 días); los activos bursátiles
    # se llevan hacia adelante (ffill) en días no hábiles, tal como define el plan
    # en 2.2 ("serie completa para los indicadores de cripto").
    full_calendar = pd.date_range(wide_close.index.min(), wide_close.index.max(), freq="D")
    wide_close = wide_close.reindex(full_calendar).ffill()
    wide_high = wide_high.reindex(full_calendar).ffill()
    wide_low = wide_low.reindex(full_calendar).ffill()
    wide_close.index.name = "fecha"

    market_ret = ta.returns(wide_close[MARKET_TICKER])
    btc_ret = ta.returns(wide_close[REFERENCE_CRYPTO])

    fear_greed = None
    if sentiment is not None:
        fear_greed = (
            sentiment.set_index("fecha")["fear_greed"]
            .reindex(full_calendar)
            .ffill()  # el índice se publica una vez al día; se arrastra si falta el dato de hoy
        )

    frames = []
    for ticker in wide_close.columns:
        close = wide_close[ticker]
        high = wide_high[ticker]
        low = wide_low[ticker]
        ret = ta.returns(close)
        macd_df = ta.macd(close)
        bb_df = ta.bollinger_pct_b(close)

        vol_raw = df.loc[df["ticker"] == ticker, ["fecha", "volumen"]].set_index("fecha")["volumen"]
        vol_raw = vol_raw.reindex(full_calendar).ffill()

        feat = pd.DataFrame(index=wide_close.index)
        feat["ticker"] = ticker
        feat["cierre"] = close
        feat["retorno_1d"] = ret
        feat["retorno_7d"] = close.pct_change(7)
        feat["roc_3d"] = ta.rate_of_change(close, 3)
        feat["roc_14d"] = ta.rate_of_change(close, 14)
        feat["ma_7"] = ta.moving_average(close, 7)
        feat["ma_21"] = ta.moving_average(close, 21)
        feat["ma_ratio_7_21"] = feat["ma_7"] / feat["ma_21"] - 1
        feat["rsi_14"] = ta.rsi(close, 14)
        feat = feat.join(macd_df)
        feat = feat.join(bb_df)
        feat["atr_14"] = ta.average_true_range(high, low, close, 14)
        feat["stoch_k_14"] = ta.stochastic_k(high, low, close, 14)
        feat["volatilidad_30d"] = ta.realized_volatility(ret, 30)
        feat["volumen_relativo_20d"] = ta.volume_relative(vol_raw, 20)
        feat["drawdown"] = ta.max_drawdown(close)

        if ticker != MARKET_TICKER:
            feat["beta_sp500_60d"] = ta.rolling_beta(ret, market_ret, 60)
        if ticker != REFERENCE_CRYPTO:
            feat["corr_btc_30d"] = ta.rolling_corr(ret, btc_ret, 30)
        if fear_greed is not None:
            feat["fear_greed"] = fear_greed

        feat["feature_set_version"] = FEATURE_SET_VERSION
        frames.append(feat.reset_index())

    out = pd.concat(frames, ignore_index=True)
    return out


def main() -> None:
    df = pd.read_parquet(RAW_PATH)
    sentiment = pd.read_parquet(SENTIMENT_PATH) if SENTIMENT_PATH.exists() else None
    features = build_features(df, sentiment)
    PROCESSED_DIR.mkdir(parents=True, exist_ok=True)
    out_path = PROCESSED_DIR / "features_daily.parquet"
    features.to_parquet(out_path, index=False)
    print(f"Guardado {len(features):,} filas x {features.shape[1]} columnas en {out_path}")
    print(features.groupby("ticker")["retorno_1d"].count().sort_values())


if __name__ == "__main__":
    main()
