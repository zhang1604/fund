import pandas as pd
import numpy as np
from numba import jit


@jit(nopython=True)
def _calc_duration(is_positive, max_duration):
    n = len(is_positive)
    result = np.zeros(n)
    current = 0
    for i in range(n):
        if is_positive[i]:
            current += 1
            if current > max_duration:
                current = max_duration
        else:
            current = 0
        result[i] = current
    return result


def signal(candle_df, param, *args):
    factor_name = args[0]
    n = param

    returns = candle_df['close'].pct_change()
    is_positive = (returns > 0).values.astype(np.float64)
    is_negative = (returns < 0).values.astype(np.float64)

    positive_duration = _calc_duration(is_positive, n)
    negative_duration = _calc_duration(is_negative, n)

    cumulative_return = candle_df['close'].pct_change(n)
    volatility = returns.rolling(window=n, min_periods=1).std()
    skewness = returns.rolling(window=n, min_periods=3).skew()

    indicators = pd.DataFrame({
        'cumulative_return': cumulative_return.fillna(0),
        'positive_duration': positive_duration,
        'negative_duration': negative_duration,
        'volatility': volatility.fillna(0),
        'skewness': skewness.fillna(0),
    }, index=candle_df.index)

    weights = {
        'cumulative_return': 0.4,
        'positive_duration': 0.2,
        'negative_duration': -0.2,
        'volatility': -0.1,
        'skewness': 0.1,
    }

    normalized = indicators.copy()
    for col in indicators.columns:
        std = indicators[col].std()
        if std != 0:
            normalized[col] = (indicators[col] - indicators[col].mean()) / std
        else:
            normalized[col] = 0

    d_mom = pd.Series(0.0, index=candle_df.index)
    for col, weight in weights.items():
        d_mom += normalized[col] * weight

    d_mom_max = d_mom.abs().max()
    if d_mom_max != 0:
        d_mom = d_mom / d_mom_max

    candle_df[factor_name] = d_mom
    return candle_df
