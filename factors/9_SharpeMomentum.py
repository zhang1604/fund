# -*- coding: utf-8 -*-
"""
多头动量因子9 | 夏普动量因子
author: D Luck
"""

import pandas as pd
import numpy as np


def signal(candle_df, param, *args):
    """
    计算夏普动量因子
    :param candle_df: 单个币种的K线数据
    :param param: 参数，滚动窗口周期
    :param args: args[0] 为因子名称
    :return: 包含因子数据的 K 线数据
    """
    factor_name = args[0]
    n = param

    ret = candle_df['close'].pct_change()
    mean_ = ret.rolling(n, min_periods=1).mean()
    std_ = ret.rolling(n, min_periods=1).std()

    candle_df[factor_name] = mean_ / (std_ + 1e-12)
    return candle_df


def signal_multi_params(candle_df, param_list) -> dict:
    """
    多参数版本，用于参数搜索
    :param candle_df: 单个币种的K线数据
    :param param_list: 参数列表
    :return: 包含多个参数结果的字典
    """
    ret_dic = {}
    ret = candle_df['close'].pct_change()

    for param in param_list:
        n = int(param)

        mean_ = ret.rolling(n).mean()
        std_ = ret.rolling(n).std()

        ret_dic[str(param)] = mean_ / (std_ + 1e-12)

    return ret_dic
