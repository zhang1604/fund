import numpy as np


def signal(candle_df, param, *args):
    """
    计算成交量震荡因子
    :param candle_df: 单个币种的K线数据
    :param param: 参数，可以是元组 (short, long) 或单个整数
                  - 元组: (短期周期, 长期周期)
                  - 单个整数: 使用该值作为短期周期，长期周期默认为短期周期的2倍
    :param args: args[0] 为因子名称
    :return: 包含因子数据的 K 线数据
    """
    factor_name = args[0]

    if isinstance(param, tuple):
        short = param[0]
        long = param[1]
    else:
        short = int(param)
        long = short * 2

    short_std = candle_df['volume'].rolling(short, min_periods=1).std()
    long_std = candle_df['volume'].rolling(long, min_periods=1).std()
    candle_df[factor_name] = short_std / long_std

    return candle_df
