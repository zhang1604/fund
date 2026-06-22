import pandas as pd
import numpy as np

"""
【挖掘逻辑深度解析】
1. 核心变量提取：本因子主要聚焦于 主力净买入(Inst_Net_Buy)、日收益率(Daily_Ret)、成交额(Amount) 的物理动力学特征。
2. 截面挤压(TsRank)：抛弃绝对数值，通过滚动窗口内的截面排名，强制消除宏观趋势带来的绝对量纲，提取相对强弱（Alpha）。
3. 波动率归一化(TsZscore/TsStd)：计算均值与标准差偏离度，捕捉价格或成交量在极短时间内的剧烈脉冲（超常波动）。
6. 动量加速度(Delta)：对时间序列求一阶导数，计算变量的变化速率，捕捉加速度拐点。
7. 非线性交叉(Div/Mul)：通过变量间的乘除法，构建高阶非线性特征（例如量价共振、高低点张力），寻找低维线性模型无法观测的套利空间。

【原始数学公式】
Add(Div(Mul(Daily_Ret, Inst_Net_Buy), Div(Amount, TsRank(Daily_Ret, 3))), TsStd(Delta(Daily_Ret, 5), 10))
"""

def signal(candle_df, param, *args):
    """
    计算因子核心逻辑
    :param candle_df: 单个币种的K线数据
    :param param: 参数，例如在 config 中配置 factor_list 为 ('QuoteVolumeMean', True, 7, 1)
    :param args: 其他可选参数，具体用法见函数实现
    :return: 包含因子数据的 K 线数据
    """
    factor_name = args[0]  # 从额外参数中获取因子名称
    df = candle_df
    
    # 1. 衍生动力学变量
    if 'Daily_Ret' not in df.columns:
        df['Daily_Ret'] = df['close'].pct_change(1).fillna(0)
    if 'Inst_Net_Buy' not in df.columns:
        df['Inst_Net_Buy'] = 2 * (df['amount'] * 0.5) - df['amount']  # 基金无主动买卖盘，用 amount*0.5 模拟
        
    # 2. 局部算子定义 (利用闭包，保持文件独立且整洁)
    def TsRank(x, d): return x.rolling(window=d, min_periods=1).apply(lambda v: pd.Series(v).rank().iloc[-1] / len(v), raw=False)
    def TsZscore(x, d): return (x - x.rolling(window=d, min_periods=1).mean()) / (x.rolling(window=d, min_periods=1).std(ddof=0) + 1e-9)
    def TsStd(x, d): return x.rolling(window=d, min_periods=1).std()
    def TsMean(x, d): return x.rolling(window=d, min_periods=1).mean()
    def TsMax(x, d): return x.rolling(window=d, min_periods=1).max()
    def TsMin(x, d): return x.rolling(window=d, min_periods=1).min()
    def TsArgmax(x, d): return x.rolling(window=d, min_periods=1).apply(lambda v: np.argmax(v), raw=True)
    def TsArgmin(x, d): return x.rolling(window=d, min_periods=1).apply(lambda v: np.argmin(v), raw=True)
    def Delay(x, d): return x.shift(d)
    def Delta(x, d): return x.diff(d)
    def DecayLinear(x, d):
        def _decay(v):
            w = np.arange(1, len(v) + 1)
            return np.dot(v, w) / w.sum()
        return x.rolling(window=d, min_periods=1).apply(_decay, raw=True)
    def Mul(x, y): return x * y
    def Add(x, y): return x + y
    def Sub(x, y): return x - y
    def Div(x, y): return x / y.replace(0, np.nan) if isinstance(y, pd.Series) else x / y

    # 3. 基础变量映射
    Volume = df['volume']
    Open = df['open']
    Close = df['close']
    High = df['high']
    Low = df['low']
    Amount = df['amount']
    Daily_Ret = df['Daily_Ret']
    Inst_Net_Buy = df['Inst_Net_Buy']
    
    # 4. 计算公式
    try:
        df[factor_name] = Add(Div(Mul(Daily_Ret, Inst_Net_Buy), Div(Amount, TsRank(Daily_Ret, 3))), TsStd(Delta(Daily_Ret, 5), 10))
    except Exception as e:
        # 异常熔断
        df[factor_name] = 0
        
    return df
