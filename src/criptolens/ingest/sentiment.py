"""Descarga el histórico del Fear & Greed Index (alternative.me), gratuito y sin API key.

Es la fuente de sentimiento de mercado que el plan de CriptoLens señala explícitamente
como ausente en la model card (sección 7.1, "Limitaciones conocidas").
"""
from __future__ import annotations

import json
import urllib.request
from pathlib import Path

import pandas as pd

RAW_DIR = Path(__file__).resolve().parents[3] / "data" / "raw"
URL = "https://api.alternative.me/fng/?limit=0&format=json"  # limit=0 trae todo el histórico


def download_fear_greed() -> pd.DataFrame:
    req = urllib.request.Request(URL, headers={"User-Agent": "Mozilla/5.0"})
    with urllib.request.urlopen(req, timeout=30) as r:
        payload = json.load(r)
    df = pd.DataFrame(payload["data"])
    df["fecha"] = pd.to_datetime(df["timestamp"].astype(int), unit="s").dt.normalize()
    df["fear_greed"] = df["value"].astype(int)
    return df[["fecha", "fear_greed", "value_classification"]].sort_values("fecha").reset_index(drop=True)


def main() -> None:
    RAW_DIR.mkdir(parents=True, exist_ok=True)
    df = download_fear_greed()
    out_path = RAW_DIR / "fear_greed.parquet"
    df.to_parquet(out_path, index=False)
    print(f"Guardado {len(df):,} días de Fear & Greed Index ({df['fecha'].min().date()} a "
          f"{df['fecha'].max().date()}) en {out_path}")


if __name__ == "__main__":
    main()
