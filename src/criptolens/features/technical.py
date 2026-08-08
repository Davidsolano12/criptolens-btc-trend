"""Indicadores técnicos y métricas de riesgo, calculados de forma causal (sin fuga temporal).

Cada función usa únicamente información disponible hasta la fecha de la propia fila:
todas las ventanas móviles son "trailing" (terminan en t), nunca centradas.
"""
from __future__ import annotations

import numpy as np
import pandas as pd


def returns(close: pd.Series) -> pd.Series:
    return close.pct_change()


def log_returns(close: pd.Series) -> pd.Series:
    return np.log(close / close.shift(1))


def moving_average(close: pd.Series, window: int) -> pd.Series:
    return close.rolling(window, min_periods=window).mean()


def rsi(close: pd.Series, window: int = 14) -> pd.Series:
    delta = close.diff()
    gain = delta.clip(lower=0)
    loss = -delta.clip(upper=0)
    avg_gain = gain.ewm(alpha=1 / window, min_periods=window, adjust=False).mean()
    avg_loss = loss.ewm(alpha=1 / window, min_periods=window, adjust=False).mean()
    rs = avg_gain / avg_loss.replace(0, np.nan)
    return 100 - (100 / (1 + rs))


def macd(close: pd.Series, fast: int = 12, slow: int = 26, signal: int = 9) -> pd.DataFrame:
    ema_fast = close.ewm(span=fast, min_periods=fast, adjust=False).mean()
    ema_slow = close.ewm(span=slow, min_periods=slow, adjust=False).mean()
    macd_line = ema_fast - ema_slow
    signal_line = macd_line.ewm(span=signal, min_periods=signal, adjust=False).mean()
    return pd.DataFrame({"macd": macd_line, "macd_signal": signal_line, "macd_hist": macd_line - signal_line})


def realized_volatility(ret: pd.Series, window: int = 30) -> pd.Series:
    """Volatilidad anualizada (desviación estándar de retornos diarios * sqrt(365))."""
    return ret.rolling(window, min_periods=window).std() * np.sqrt(365)


def volume_relative(volume: pd.Series, window: int = 20) -> pd.Series:
    avg_volume = volume.rolling(window, min_periods=window).mean()
    return volume / avg_volume.replace(0, np.nan)


def rolling_beta(asset_ret: pd.Series, market_ret: pd.Series, window: int = 60) -> pd.Series:
    cov = asset_ret.rolling(window, min_periods=window).cov(market_ret)
    var = market_ret.rolling(window, min_periods=window).var()
    return cov / var.replace(0, np.nan)


def rolling_corr(a: pd.Series, b: pd.Series, window: int = 30) -> pd.Series:
    return a.rolling(window, min_periods=window).corr(b)


def max_drawdown(close: pd.Series, window: int | None = None) -> pd.Series:
    """Drawdown respecto del máximo acumulado (o del máximo en la ventana móvil dada)."""
    if window is None:
        running_max = close.cummax()
    else:
        running_max = close.rolling(window, min_periods=1).max()
    return close / running_max - 1


def bollinger_pct_b(close: pd.Series, window: int = 20, n_std: float = 2.0) -> pd.DataFrame:
    """%B (posición del precio dentro de las bandas) y ancho de banda normalizado."""
    ma = close.rolling(window, min_periods=window).mean()
    std = close.rolling(window, min_periods=window).std()
    upper = ma + n_std * std
    lower = ma - n_std * std
    pct_b = (close - lower) / (upper - lower).replace(0, np.nan)
    bandwidth = (upper - lower) / ma.replace(0, np.nan)
    return pd.DataFrame({"bb_pct_b": pct_b, "bb_bandwidth": bandwidth})


def average_true_range(high: pd.Series, low: pd.Series, close: pd.Series, window: int = 14) -> pd.Series:
    prev_close = close.shift(1)
    tr = pd.concat([
        high - low,
        (high - prev_close).abs(),
        (low - prev_close).abs(),
    ], axis=1).max(axis=1)
    return tr.rolling(window, min_periods=window).mean() / close


def stochastic_k(high: pd.Series, low: pd.Series, close: pd.Series, window: int = 14) -> pd.Series:
    lowest_low = low.rolling(window, min_periods=window).min()
    highest_high = high.rolling(window, min_periods=window).max()
    return 100 * (close - lowest_low) / (highest_high - lowest_low).replace(0, np.nan)


def rate_of_change(close: pd.Series, window: int) -> pd.Series:
    return close.pct_change(window)
