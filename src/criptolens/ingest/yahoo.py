"""Descarga OHLCV diario para el universo de activos de CriptoLens vía yfinance."""
from __future__ import annotations

from pathlib import Path

import pandas as pd
import yfinance as yf

RAW_DIR = Path(__file__).resolve().parents[3] / "data" / "raw"

# 15 criptoactivos + 5 referentes bursátiles, según la ficha del proyecto (sección 2.2 del plan)
CRYPTO_TICKERS = [
    "BTC-USD", "ETH-USD", "SOL-USD", "BNB-USD", "XRP-USD",
    "ADA-USD", "DOGE-USD", "AVAX-USD", "DOT-USD", "LINK-USD",
    "MATIC-USD", "LTC-USD", "TRX-USD", "ATOM-USD", "XLM-USD",
]
BENCHMARK_TICKERS = ["^GSPC", "^IXIC", "GC=F", "DX-Y.NYB", "^TNX"]

ALL_TICKERS = CRYPTO_TICKERS + BENCHMARK_TICKERS


def download_prices(tickers: list[str], period: str = "3y") -> pd.DataFrame:
    """Descarga OHLCV diario para una lista de tickers y devuelve un DataFrame largo."""
    frames = []
    for ticker in tickers:
        df = yf.download(ticker, period=period, interval="1d", auto_adjust=True, progress=False)
        if df.empty:
            print(f"[aviso] sin datos para {ticker}, se omite")
            continue
        df = df.copy()
        df.columns = [c[0] if isinstance(c, tuple) else c for c in df.columns]
        df["ticker"] = ticker
        df = df.reset_index().rename(columns={"Date": "fecha"})
        frames.append(df[["fecha", "ticker", "Open", "High", "Low", "Close", "Volume"]])
    out = pd.concat(frames, ignore_index=True)
    out.columns = ["fecha", "ticker", "apertura", "maximo", "minimo", "cierre", "volumen"]
    return out


def main() -> None:
    RAW_DIR.mkdir(parents=True, exist_ok=True)
    df = download_prices(ALL_TICKERS)
    out_path = RAW_DIR / "precios_diarios.parquet"
    df.to_parquet(out_path, index=False)
    print(f"Guardado {len(df):,} filas de {df['ticker'].nunique()} activos en {out_path}")
    print(df.groupby("ticker")["fecha"].agg(["min", "max", "count"]))


if __name__ == "__main__":
    main()
