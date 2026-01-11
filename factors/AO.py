"""
AO 因子（Awesome Oscillator，动量震荡）— 量纲归一版本

定义
- 使用中位价 `mid=(high+low)/2` 的短/长均线差作为动量源
- 先对均线差做比例归一：`(SMA_s - SMA_l) / SMA_l`
- 再对结果以 `ATR(l)` 做风险归一，得到跨币种可比的无量纲指标

用途
- 作为前置过滤（方向确认）：AO > 0 表示短期动量强于长期动量
- 也可作为选币因子，但推荐保留主因子（如 VWapBias）主导排名
"""

import numpy as np
import pandas as pd


def _parse_param(param):
    """解析参数，支持 (s,l)、"s,l" 两种写法；默认 (5,34)"""
    if isinstance(param, (tuple, list)) and len(param) >= 2:
        return int(param[0]), int(param[1])
    if isinstance(param, str) and "," in param:
        a, b = param.split(",")
        return int(a), int(b)
    return 5, 34


def _atr(df, n):
    """计算 ATR(n)：真实波动范围的均值，用于风险归一"""
    prev_close = df["close"].shift(1).fillna(df["open"])  # 前收盘价（首根用开盘补齐）
    # 真实波动 TR = max(高-低, |高-前收|, |低-前收|)
    tr = np.maximum(
        df["high"] - df["low"],
        np.maximum(np.abs(df["high"] - prev_close), np.abs(df["low"] - prev_close)),
    )
    return pd.Series(tr).rolling(n, min_periods=1).mean()  # 滚动均值作为 ATR


def signal(candle_df, param, *args):
    """
    计算 AO 因子（Awesome Oscillator，动量震荡）
    :param candle_df: 单个币种的K线数据
    :param param: 参数，支持元组 (s,l)、字符串 "s,l" 或单个整数
                  - 元组: (短期窗口, 长期窗口)
                  - 字符串: "s,l" 格式
                  - 单个整数: 使用该值作为短期窗口，长期窗口默认为34
    :param args: args[0] 为因子名称
    :return: 包含因子数据的 K 线数据
    """
    factor_name = args[0]
    s, l = _parse_param(param)
    eps = 1e-12
    mid = (candle_df["high"] + candle_df["low"]) / 2.0
    sma_s = mid.rolling(s, min_periods=1).mean()
    sma_l = mid.rolling(l, min_periods=1).mean()
    atr_l = _atr(candle_df, l)
    ao = ((sma_s - sma_l) / (sma_l + eps)) / (atr_l + eps)
    candle_df[factor_name] = ao.replace([np.inf, -np.inf], 0).fillna(0)
    return candle_df
