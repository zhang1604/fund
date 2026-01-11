# -*- coding: utf-8 -*-
"""
CciBiasRatioStd 因子（时间序列）
基于 CCI Bias 比例型因子的 n 期标准差衡量 CCI 波动强度
author: 邢不行框架适配
"""
def signal(candle_df, param, *args):
    df = candle_df.copy()
    n = param
    factor_name = args[0]

    df['tp'] = (df['high'] + df['low'] + df['close']) / 3
    df['ma'] = df['tp'].rolling(window=n, min_periods=1).mean()
    df['md'] = abs(df['tp'] - df['ma']).rolling(window=n, min_periods=1).mean()
    df['cci_tmp'] = (df['tp'] - df['ma']) / df['md'] / 0.015

    df['cci_ma'] = df['cci_tmp'].rolling(window=n, min_periods=1).mean()

    df['cci_bias_ratio'] = (df['cci_tmp'] - df['cci_ma']) / (df['cci_ma'].abs() + 1e-12)

    df[factor_name] = df['cci_bias_ratio'].rolling(window=n, min_periods=1).std()

    del df['tp'], df['ma'], df['md'], df['cci_tmp'], df['cci_ma'], df['cci_bias_ratio']

    return df
