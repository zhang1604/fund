import numpy as np
import pandas as pd
from numba import jit


@jit(nopython=True)
def _vatsm_core(close_prices, vol_short_win, vol_long_win, lb_min, lb_max, ratio_cap):
    n = len(close_prices)
    result = np.full(n, np.nan)
    eps = 1e-12

    for i in range(1, n):
        s_start = max(1, i - vol_short_win + 1)
        l_start = max(1, i - vol_long_win + 1)

        if i - s_start < 1 or i - l_start < 1:
            continue

        short_buf = np.log(close_prices[s_start + 1:i + 1] / close_prices[s_start:i])
        long_buf = np.log(close_prices[l_start + 1:i + 1] / close_prices[l_start:i])

        vol_s = 0.0
        if len(short_buf) > 1:
            mean_s = short_buf.mean()
            for j in range(len(short_buf)):
                vol_s += (short_buf[j] - mean_s) ** 2
            vol_s = np.sqrt(vol_s / (len(short_buf) - 1))

        vol_l = 0.0
        if len(long_buf) > 1:
            mean_l = long_buf.mean()
            for j in range(len(long_buf)):
                vol_l += (long_buf[j] - mean_l) ** 2
            vol_l = np.sqrt(vol_l / (len(long_buf) - 1))

        ratio = min(ratio_cap, max(0.0, vol_s / max(vol_l, eps)))
        lb = int(lb_min + (lb_max - lb_min) * (1.0 - ratio))
        lb = max(lb_min, min(lb, lb_max))

        if i > lb and close_prices[i - lb] > 0:
            result[i] = (close_prices[i] - close_prices[i - lb]) / close_prices[i - lb]

    return result


def signal(candle_df, param, *args):
    if isinstance(param, (list, tuple)) and len(param) >= 2:
        lb_min, lb_max = param[0], param[1]
    else:
        lb_min, lb_max = 10, 60

    factor_name = args[0]

    vol_short_win = 20
    vol_long_win = 60
    ratio_cap = 0.9

    close_prices = candle_df['close'].values.astype(float)
    result = _vatsm_core(close_prices, vol_short_win, vol_long_win, lb_min, lb_max, ratio_cap)

    candle_df[factor_name] = result
    return candle_df


def signal_volatility(candle_df, param, *args):
    factor_name = args[0]
    close_prices = candle_df['close'].values.astype(float)
    log_returns = np.log(close_prices[1:] / close_prices[:-1])
    log_returns = np.concatenate([[np.nan], log_returns])
    vol = pd.Series(log_returns).rolling(window=param, min_periods=2).std().values
    candle_df[factor_name] = vol
    return candle_df
