import pandas as pd
import numpy as np

def signal(candle_df, param, *args):
    """
    计算CCI因子核心逻辑
    :param candle_df: 单个币种的K线数据
    :param param: 参数，计算窗口大小
    :param args: 其他可选参数，args[0] 为因子名称
    :return: 包含因子数据的 K 线数据
    """
    window = param  # 计算窗口大小
    factor_name = args[0]  # 从额外参数中获取因子名称

    # 计算典型价格
    tp = (candle_df['high'] + candle_df['low'] + candle_df['close']) / 3
    
    # 计算移动平均
    sma = tp.rolling(window=window).mean()
    
    # 计算平均绝对偏差
    mad = tp.rolling(window=window).apply(lambda x: np.abs(x - x.mean()).mean(), raw=True)
    
    # 计算CCI
    cci = (tp - sma) / (0.015 * mad)
    
    candle_df[factor_name] = cci

    return candle_df


def calculate_cci(df, window=100):
    """
    计算CCI指标
    
    Parameters:
    df (pd.DataFrame): 包含high, low, close列的DataFrame
    window (int): 计算窗口大小，默认100
    
    Returns:
    pd.Series: CCI指标值
    """
    # 计算典型价格
    tp = (df['high'] + df['low'] + df['close']) / 3
    
    # 计算移动平均
    sma = tp.rolling(window=window).mean()
    
    # 计算平均绝对偏差
    mad = tp.rolling(window=window).apply(lambda x: np.abs(x - x.mean()).mean(), raw=True)
    
    # 计算CCI
    cci = (tp - sma) / (0.015 * mad)
    
    return cci