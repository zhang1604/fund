import pandas as pd
import numpy as np
from numba import jit


@jit(nopython=True)
def _calc_kdj(close_vals, low_vals, high_vals, n, k_smooth, d_smooth):
    length = len(close_vals)
    k_values = np.zeros(length)
    d_values = np.zeros(length)

    low_min = np.zeros(length)
    high_max = np.zeros(length)

    for i in range(length):
        start = max(0, i - n + 1)
        lmin = low_vals[start]
        hmax = high_vals[start]
        for j in range(start + 1, i + 1):
            if low_vals[j] < lmin:
                lmin = low_vals[j]
            if high_vals[j] > hmax:
                hmax = high_vals[j]
        low_min[i] = lmin
        high_max[i] = hmax

    rsv = np.zeros(length)
    for i in range(length):
        if high_max[i] == low_min[i]:
            rsv[i] = 50.0
        else:
            rsv[i] = (close_vals[i] - low_min[i]) / (high_max[i] - low_min[i]) * 100.0

    k_values[0] = rsv[0]
    d_values[0] = rsv[0]
    for i in range(1, length):
        k_values[i] = (1 - k_smooth) * k_values[i - 1] + k_smooth * rsv[i]
        d_values[i] = (1 - d_smooth) * d_values[i - 1] + d_smooth * k_values[i]

    j_values = 3 * k_values - 2 * d_values
    return j_values


def signal(candle_df, param, *args):
    factor_name = args[0]

    if isinstance(param, (list, tuple)) and len(param) >= 3:
        n = param[0]
        m1 = param[1]
        m2 = param[2]
        k_smooth = 1 / m1
        d_smooth = 1 / m2
    else:
        n = param
        k_smooth = 1 / 3
        d_smooth = 1 / 3

    close_vals = candle_df['close'].values.astype(float)
    low_vals = candle_df['low'].values.astype(float)
    high_vals = candle_df['high'].values.astype(float)

    j_values = _calc_kdj(close_vals, low_vals, high_vals, n, k_smooth, d_smooth)
    candle_df[factor_name] = j_values

    return candle_df
