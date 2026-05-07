# -*- coding: utf-8 -*-
"""
AvgAmount_Filter 因子 (5日日均成交额过滤)
==========================================
功能说明：
过滤掉日均成交额低于指定阈值的ETF。

计算逻辑：
1. 计算最近 N 个交易日的日均成交额（amount）
2. 如果日均成交额 >= threshold，返回 1（保留）
3. 如果日均成交额 < threshold，返回 0（过滤）

参数：
- param: tuple (lookback_days, threshold)
  - lookback_days: 计算均值的回溯天数，默认 5
  - threshold: 成交额阈值（单位：元），默认 10,000,000（1000万）

使用示例：
- ('AvgAmount_Filter', (5, 10000000), 'val:>=1')
  含义：只选择近5日日均成交额 >= 1000万的ETF
"""

import pandas as pd
import numpy as np


def signal(candle_df, param, *args):
    """
    AvgAmount_Filter 因子计算函数
    :param candle_df: 单个ETF的K线数据
    :param param: tuple (lookback_days, threshold)
    :param args: args[0] 为因子列名
    :return: candle_df
    """
    if isinstance(param, tuple):
        lookback_days = int(param[0])
        threshold = float(param[1])
    else:
        lookback_days = 5
        threshold = float(param)

    factor_name = args[0]

    avg_amount = candle_df['amount'].rolling(lookback_days, min_periods=1).mean()
    candle_df[factor_name] = (avg_amount >= threshold).astype(int)

    return candle_df
