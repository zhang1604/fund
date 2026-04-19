"""
因子计算模块
"""

import pandas as pd
import numpy as np
import importlib
import warnings
import os
import sys
from datetime import datetime
from tqdm import tqdm

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))


def load_from_hdf(file_path):
    """
    从HDF文件加载数据
    
    Parameters:
    file_path (str): HDF文件路径
    
    Returns:
    dict: 包含基金数据的字典
    """
    try:
        data = {}
        with pd.HDFStore(file_path, mode='r') as store:
            keys = store.keys()
            
            for key in tqdm(keys, desc="加载基金数据", unit="只"):
                symbol = key.lstrip('/')
                data[symbol] = store.get(key)
                    
        return data
    except Exception as e:
        print(f"❌ 从HDF文件加载数据失败: {str(e)}")
        return {}

def pre_filter(df, pre_filter_factors):
    """
    前置过滤因子计算
    
    Parameters:
    df (pd.DataFrame): 基金数据
    pre_filter_factors (list): 前置过滤因子配置
    
    Returns:
    pd.DataFrame: 添加了前置过滤因子的基金数据
    """
    for factor_name, factor_param, filter_rule, keep_condition in pre_filter_factors:
        factor_col_name = f'{factor_name}_{factor_param}'
        
        if factor_col_name in df.columns:
            continue
        
        try:
            factor_module = importlib.import_module(f'factors.{factor_name}')
            signal_func = getattr(factor_module, 'signal')
            df = signal_func(df, factor_param, factor_col_name)
            df[factor_col_name] = df[factor_col_name].fillna(0)
        except Exception as e:
            print(f"❌ 计算前置过滤因子 {factor_name} 时出错: {str(e)}")
    return df

def daily_change(df):
    """
    计算基金的每日变化率
    
    Parameters:
    df (pd.DataFrame): 基金数据
    
    Returns:
    pd.DataFrame: 添加了每日变化率的基金数据
    """
    df['daily_change'] = df['close'].pct_change().fillna(0)
    
    df['overnight_return'] = ((df['open'] - df['close'].shift(1)) / df['close'].shift(1)).fillna(0)
    
    df['intraday_return'] = ((df['close'] - df['open']) / df['open']).fillna(0)
    
    return df

def factor_calculation(df, screening_factors):
    """
    因子计算和综合评分
    
    Parameters:
    df (pd.DataFrame): 基金数据
    screening_factors (list): 筛选因子配置
    
    Returns:
    pd.DataFrame: 添加了因子值和综合评分的基金数据
    """
    total_score = pd.Series(0.0, index=df.index, dtype=np.float64)
    
    for factor_name, sort_order, factor_param, weight in screening_factors:
        try:
            factor_module = importlib.import_module(f'factors.{factor_name}')
            signal_func = getattr(factor_module, 'signal')
            factor_col_name = f'{factor_name}_{factor_param}'
            
            df = signal_func(df, factor_param, factor_col_name)
            df[factor_col_name] = df[factor_col_name].fillna(0)
            
            factor_values = df[factor_col_name].astype(np.float64)
            
            if not factor_values.empty and factor_values.std() != 0:
                normalized_values = (factor_values - factor_values.mean()) / factor_values.std()
            else:
                normalized_values = factor_values
            
            if not sort_order:
                normalized_values = -normalized_values
            
            total_score += normalized_values * weight
            
        except Exception as e:
            print(f"❌ 计算筛选因子 {factor_name} 时出错: {str(e)}")
    
    df['Total_Score'] = total_score
    return df

def post_filtering(df, post_filter_factors):
    """
    后置过滤因子计算
    
    Parameters:
    df (pd.DataFrame): 基金数据
    post_filter_factors (list): 后置过滤因子配置
    
    Returns:
    pd.DataFrame: 添加了后置过滤因子的基金数据
    """
    for factor_name, factor_param, filter_rule, keep_condition in post_filter_factors:
        try:
            factor_module = importlib.import_module(f'factors.{factor_name}')
            signal_func = getattr(factor_module, 'signal')
            factor_col_name = f'{factor_name}_{factor_param}'
            
            df = signal_func(df, factor_param, factor_col_name)
            df[factor_col_name] = df[factor_col_name].fillna(0)
            
        except Exception as e:
            print(f"❌ 计算后置过滤因子 {factor_name} 时出错: {str(e)}")
    return df

def save_to_hdf(data, file_path):
    """
    保存数据到HDF文件（优化版本，压缩存储）
    
    Parameters:
    data (dict): 要保存的数据字典
    file_path (str): HDF文件路径
    """
    try:
        cache_dir = os.path.dirname(file_path)
        if not os.path.exists(cache_dir):
            os.makedirs(cache_dir)
        
        with pd.HDFStore(file_path, mode='w', complevel=9, complib='blosc') as store:
            for symbol, df in data.items():
                df_optimized = df.copy()
                
                for col in df_optimized.columns:
                    if df_optimized[col].dtype == 'float64':
                        if df_optimized[col].isna().all():
                            df_optimized[col] = df_optimized[col].astype('float32')
                        else:
                            min_val = df_optimized[col].min()
                            max_val = df_optimized[col].max()
                            if min_val >= -3.4e38 and max_val <= 3.4e38:
                                df_optimized[col] = df_optimized[col].astype('float32')
                    elif df_optimized[col].dtype == 'int64':
                        min_val = df_optimized[col].min()
                        max_val = df_optimized[col].max()
                        if min_val >= -2147483648 and max_val <= 2147483647:
                            df_optimized[col] = df_optimized[col].astype('int32')
                
                store.put(symbol, df_optimized, format='table')
        
        print(f"✅ 因子数据已保存到 {file_path}")
    except Exception as e:
        print(f"❌ 保存因子数据到HDF文件失败: {str(e)}")
        import traceback
        traceback.print_exc()

def calc_factors(config_module):
    """
    因子计算主函数（适配选股逻辑模式）

    Parameters:
    config_module: 配置信息模块

    Returns:
    dict: 添加了因子值的基金数据字典
    """
    fund_path = config_module.data_config.get('fund_path')
    market_data_file = os.path.join(fund_path, 'cache', 'market_data.h5')
    fund_data = load_from_hdf(market_data_file)

    if not fund_data:
        print("❌ 未能加载基金数据，无法进行因子计算")
        return {}

    pre_filter_factors = config_module.factor_config.get('pre_filter_factors', [])
    screening_factors = config_module.factor_config.get('screening_factors', [])
    post_filter_factors = config_module.factor_config.get('post_filter_factors', [])

    holding_period = config_module.holding_period if hasattr(config_module, 'holding_period') else '1W'

    if holding_period == '1D':
        period_days = 1
    elif holding_period == '1W':
        period_days = 7
    elif holding_period == '1M':
        period_days = 30
    else:
        period_days = 20

    for symbol, df in tqdm(fund_data.items(), desc="计算因子", unit="只"):
        try:
            df = pre_filter(df, pre_filter_factors)
            df = daily_change(df)
            df = factor_calculation(df, screening_factors)
            df = post_filtering(df, post_filter_factors)

            if 'daily_change' in df.columns:
                df['下周期每天涨跌幅'] = None

                if len(df) > period_days:
                    daily_changes_array = df['daily_change'].values
                    for i in range(len(df) - period_days):
                        future_changes = daily_changes_array[i+1:i+period_days+1]
                        df.iloc[i, df.columns.get_loc('下周期每天涨跌幅')] = ','.join(map(str, future_changes))

                df['下日_开盘买入涨跌幅'] = df['daily_change'].shift(-1)
                df['下日_是否交易'] = 1
                df['下日_开盘涨停'] = False

            fund_data[symbol] = df

        except Exception as e:
            print(f"❌ 处理基金 {symbol} 的因子计算时出错: {str(e)}")
            import traceback
            traceback.print_exc()

    cache_file_path = os.path.join(fund_path, 'cache', 'fund_data_with_factors.h5')
    save_to_hdf(fund_data, cache_file_path)

    return fund_data