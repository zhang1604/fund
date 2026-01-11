

import numpy as np
import pandas as pd

def signal(candle_df, param, *args):
    """
    计算 ATR 与收盘价比值因子
    :param candle_df: 单个币种的K线数据
    :param param: 参数，ATR计算周期
    :param args: args[0] 为因子名称
    :return: 包含因子数据的 K 线数据
    """
    factor_name = args[0]
    n = param

    # 计算ATR（平均真实波幅）的核心组件：真实波幅TR
    # TR = max(当前最高价-当前最低价, |当前最高价-前一期收盘价|, |当前最低价-前一期收盘价|)
    tr1 = candle_df['high'] - candle_df['low']
    tr2 = abs(candle_df['high'] - candle_df['close'].shift(1))
    tr3 = abs(candle_df['low'] - candle_df['close'].shift(1))
    TR = pd.concat([tr1, tr2, tr3], axis=1).max(axis=1)

    # 计算n周期ATR（滚动平均真实波幅）
    ATR = TR.rolling(n, min_periods=1).mean()

    # 计算ATR与收盘价比值（避免收盘价为0的极端情况，用replace替换为NA）
    AtrCloseRatio = ATR / candle_df['close'].replace(0, np.nan)
    candle_df[factor_name] = AtrCloseRatio

    return candle_df