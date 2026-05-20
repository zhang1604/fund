import pandas as pd
import numpy as np
from numba import jit


@jit(nopython=True)
def _rolling_ols_slope(high_vals, low_vals, window):
    n = len(high_vals)
    result = np.zeros(n)
    for i in range(window - 1, n):
        x = low_vals[i - window + 1:i + 1]
        y = high_vals[i - window + 1:i + 1]
        x_mean = x.mean()
        y_mean = y.mean()
        numerator = 0.0
        denominator = 0.0
        for j in range(window):
            dx = x[j] - x_mean
            numerator += dx * (y[j] - y_mean)
            denominator += dx * dx
        if denominator != 0:
            result[i] = numerator / denominator
        else:
            result[i] = 0.0
    return result


def calculate_rsrs_slope(candle_df, n):
    high_vals = candle_df['high'].values.astype(float)
    low_vals = candle_df['low'].values.astype(float)
    slopes = _rolling_ols_slope(high_vals, low_vals, n)
    rsrs_slope = pd.Series(slopes, index=candle_df.index).shift(1)
    return rsrs_slope


def calculate_standardized_rsrs(rsrs_slope, n):
    rolling_mean = rsrs_slope.rolling(window=n, min_periods=1).mean()
    rolling_std = rsrs_slope.rolling(window=n, min_periods=1).std().replace(0, 1e-9)
    standardized_rsrs = (rsrs_slope - rolling_mean) / rolling_std
    standardized_rsrs = standardized_rsrs.clip(-3, 3)
    return standardized_rsrs


def calculate_trend_filter(candle_df, ma_period=20):
    ma = candle_df['close'].rolling(window=ma_period, min_periods=1).mean()
    trend_filter = (candle_df['close'] > ma).astype(int)
    return trend_filter


def signal(candle_df, param, *args):
    factor_name = args[0]
    n = param[0] if isinstance(param, (list, tuple)) and len(param) > 1 else param
    m = param[1] if isinstance(param, (list, tuple)) and len(param) > 1 else 60

    rsrs_slope = calculate_rsrs_slope(candle_df, n)
    standardized_rsrs = calculate_standardized_rsrs(rsrs_slope, m)
    trend_filter = calculate_trend_filter(candle_df)

    directional_rsrs = standardized_rsrs.copy()
    directional_rsrs[trend_filter == 0] *= 0.5

    drsrs_max = directional_rsrs.abs().max()
    if drsrs_max != 0:
        directional_rsrs = directional_rsrs / drsrs_max

    candle_df[factor_name] = directional_rsrs
    candle_df[f'{factor_name}_slope'] = rsrs_slope
    candle_df[f'{factor_name}_standardized'] = standardized_rsrs
    candle_df[f'{factor_name}_trend_filter'] = trend_filter

    return candle_df
