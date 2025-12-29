# -*- coding: utf-8 -*-
"""
近似处置效应因子 | 构建自 VWAP 偏离率
"""

def signal(candle_df, param, *args):
    """
    计算SVWapBias因子核心逻辑
    :param candle_df: 单个币种的K线数据
    :param param: 参数，滚动窗口大小
    :param args: 其他可选参数，args[0] 为因子名称
    :return: 包含因子数据的 K 线数据
    """
    n = param  # 滚动窗口大小
    factor_name = args[0]  # 从额外参数中获取因子名称

    # 使用标准成交额计算 VWAP，避免 quote_volume 噪音
    candle_df['amount'] = candle_df['close'] * candle_df['volume']  # 成交额 = 价格 * 成交量
    vwap = candle_df['amount'].rolling(n, min_periods=1).sum() / \
           candle_df['volume'].rolling(n, min_periods=1).sum()

    # 使用平滑收盘价，减少偶发 wick 造成的假偏离
    candle_df['smooth_close'] = candle_df['close'].rolling(5, min_periods=1).median()

    # 趋势增强：只有上涨趋势中偏离才更可靠
    trend = candle_df['close'] / candle_df['close'].rolling(n, min_periods=1).mean()

    # 计算偏离率（但使用平滑价格）
    raw_bias = (candle_df['smooth_close'] - vwap) / vwap

    # 偏离率 * 趋势方向（增强信号稳定性）
    candle_df[factor_name] = raw_bias * trend

    return candle_df


def signal_multi_params(df, param_list) -> dict:
    """
    多参数计算版本
    """
    ret = dict()
    for param in param_list:
        n = int(param)
        vwap = (df['quote_volume'].rolling(n, min_periods=1).sum() /
                df['volume'].rolling(n, min_periods=1).sum())
        ret[str(param)] = (df['close'] - vwap) / vwap
    return ret