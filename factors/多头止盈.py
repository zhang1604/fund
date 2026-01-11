# -*- coding: utf-8 -*-
"""
多头止盈因子
计算过去n小时内的最大回撤强度，用于判断是否应该止盈
"""

import pandas as pd
import numpy as np


def signal(candle_df, param, *args):
    """
    计算多头止盈因子
    :param candle_df: 单个币种的K线数据
    :param param: 参数，滚动窗口周期
    :param args: args[0] 为因子名称
    :return: 包含因子数据的 K 线数据
    """
    factor_name = args[0]
    n = param

    # n小时最高收盘价
    candle_df['n_hour_close'] = candle_df['close'].rolling(n, min_periods=1).max()

    # 当前价格距离最高价的回撤比例（0~1）
    # ratio = 最高价/当前价 - 1，正值表示当前价低于最高价（回撤）
    candle_df['ratio'] = candle_df['n_hour_close'] / candle_df['close'] - 1

    # 取过去n小时内的最大回撤强度
    candle_df[factor_name] = candle_df['ratio'].rolling(n, min_periods=1).max()

    # 删除临时列
    del candle_df['n_hour_close'], candle_df['ratio']

    return candle_df
