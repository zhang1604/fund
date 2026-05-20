import numpy as np
import pandas as pd


def signal(*args):
    df = args[0]
    n_count = args[1][0]
    n_volume = args[1][1]
    n_change = args[1][2]
    factor_name = args[2]

    required_cols = ['open', 'close', 'high', 'low', 'volume']
    for col in required_cols:
        if col not in df.columns:
            raise ValueError(f"缺少必要列: {col}")

    base_score = np.where(
        df['close'] > df['open'], 1.0,
        np.where(df['close'] < df['open'], -1.0, 0.0)
    )

    price_change_pct = (df['close'] - df['open']).abs() / df['open']

    avg_volume = df['volume'].rolling(window=n_volume, min_periods=1).mean()
    avg_change = price_change_pct.rolling(window=n_change, min_periods=1).mean()

    volume_multiplier = np.where(df['volume'] > avg_volume, 2.0, 1.0)
    change_multiplier = np.where(price_change_pct > avg_change, 2.0, 1.0)

    final_score = np.clip(base_score * volume_multiplier * change_multiplier, -4, 4)

    positive_sum = pd.Series(final_score).clip(lower=0).rolling(window=n_count, min_periods=1).sum()
    negative_abs_sum = pd.Series(final_score).clip(upper=0).abs().rolling(window=n_count, min_periods=1).sum()
    total = positive_sum + negative_abs_sum

    df[factor_name] = np.where(total == 0, 0.5, positive_sum / total)

    return df
