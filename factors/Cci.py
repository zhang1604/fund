import pandas as pd
import numpy as np
from numba import jit


@jit(nopython=True)
def _rolling_mad(values, window):
    n = len(values)
    result = np.empty(n)
    result[:window - 1] = np.nan
    for i in range(window - 1, n):
        w = values[i - window + 1:i + 1]
        m = w.mean()
        result[i] = np.abs(w - m).mean()
    return result


def signal(candle_df, param, *args):
    window = param
    factor_name = args[0]

    tp = (candle_df['high'] + candle_df['low'] + candle_df['close']) / 3
    sma = tp.rolling(window=window, min_periods=1).mean()
    mad = pd.Series(_rolling_mad(tp.values.astype(float), window), index=tp.index)
    mad = mad.bfill()
    candle_df[factor_name] = (tp - sma) / (0.015 * mad)

    return candle_df


def calculate_cci(df, window=100):
    tp = (df['high'] + df['low'] + df['close']) / 3
    sma = tp.rolling(window=window, min_periods=1).mean()
    mad = pd.Series(_rolling_mad(tp.values.astype(float), window), index=tp.index)
    mad = mad.bfill()
    cci = (tp - sma) / (0.015 * mad)
    return cci
