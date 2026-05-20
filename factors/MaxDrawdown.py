import numpy as np
import pandas as pd


def signal(*args):
    df = args[0]
    param = args[1]
    factor_name = args[2]

    threshold = 0.45

    try:
        if df.empty or len(df) < 2:
            df[factor_name] = 0.0
            return df

        if df['close'].isna().any():
            print("警告: close价格数据中存在NaN值")
            df[factor_name] = 0.0
            return df

        if isinstance(param, tuple) and len(param) == 2:
            n1, n2 = param

            if n2 >= n1:
                print("错误: n2必须小于n1")
                df[factor_name] = 0.0
                return df

            if len(df) < max(n1, n2):
                df[factor_name] = 0.0
                return df

            rolling_max = df['close'].rolling(window=n2, min_periods=max(1, n2 // 2)).max()
            n2_drawdown = (rolling_max - df['close']) / rolling_max
            n2_drawdown = n2_drawdown.fillna(0.0)

            n1_max = n2_drawdown.rolling(window=n1, min_periods=max(1, n1 // 2)).max()
            df[factor_name] = (n1_max > threshold).astype(float)
        else:
            n = param if isinstance(param, int) else param[0] if isinstance(param, (list, tuple)) else param

            rolling_max = df['close'].rolling(window=n, min_periods=1).max()
            df[factor_name] = (rolling_max - df['close']) / rolling_max

        df[factor_name] = df[factor_name].fillna(0.0)

        return df

    except Exception as e:
        print(f"计算MaxDrawdown因子时出错: {e}")
        df[factor_name] = 0.0
        return df
