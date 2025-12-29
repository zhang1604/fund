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

# 添加项目根目录到Python路径
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import config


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
            # 获取所有键（基金代码）
            keys = store.keys()
            total_keys = len(keys)
            
            # 逐个加载基金数据
            for key in tqdm(keys, desc="加载基金数据", total=total_keys, unit="只"):
                # 移除开头的斜杠
                symbol = key.lstrip('/')
                data[symbol] = store.get(key)
                    
        return data
    except Exception as e:
        print(f"从HDF文件加载数据失败: {str(e)}")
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
    for factor_info in pre_filter_factors:
        factor_name, factor_param, filter_rule, keep_condition = factor_info
        
        # 构造因子列名
        factor_col_name = f'{factor_name}_{factor_param}'
        
        # 检查因子列是否已经存在于数据中
        if factor_col_name in df.columns:
            continue
        
        try:
            # 动态导入因子模块
            factor_module = importlib.import_module(f'factors.{factor_name}')
            # 使用signal函数
            signal_func = getattr(factor_module, 'signal')
            
            # 调用signal函数计算因子值
            df = signal_func(df, factor_param, factor_col_name)
            
            # 对因子列的空值进行填充
            df[factor_col_name] = df[factor_col_name].fillna(0)
            
        except Exception as e:
            print(f"计算前置过滤因子 {factor_name} 时出错: {str(e)}")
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
    total_score = pd.Series(0, index=df.index)
    
    for factor_info in screening_factors:
        factor_name, sort_order, factor_param, weight = factor_info
        
        try:
            # 动态导入因子模块
            factor_module = importlib.import_module(f'factors.{factor_name}')
            # 使用signal函数
            signal_func = getattr(factor_module, 'signal')
            
            # 构造因子列名
            factor_col_name = f'{factor_name}_{factor_param}'
            
            # 调用signal函数计算因子值
            df = signal_func(df, factor_param, factor_col_name)
            
            # 对因子列的空值进行填充
            df[factor_col_name] = df[factor_col_name].fillna(0)
            
            # 获取因子值
            factor_values = df[factor_col_name]
            
            # 归一化处理
            if not factor_values.empty and factor_values.std() != 0:
                normalized_values = (factor_values - factor_values.mean()) / factor_values.std()
            else:
                normalized_values = factor_values
            
            # 根据排序方式调整符号
            if not sort_order:  # 降序
                normalized_values = -normalized_values
            
            # 加权累加到总分
            total_score += normalized_values * weight
            
        except Exception as e:
            print(f"计算筛选因子 {factor_name} 时出错: {str(e)}")
    
    # 添加总分到DataFrame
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
    for factor_info in post_filter_factors:
        factor_name, factor_param, filter_rule, keep_condition = factor_info
        
        try:
            # 动态导入因子模块
            factor_module = importlib.import_module(f'factors.{factor_name}')
            # 使用signal函数
            signal_func = getattr(factor_module, 'signal')
            
            # 构造因子列名
            factor_col_name = f'{factor_name}_{factor_param}'
            
            # 调用signal函数计算因子值
            df = signal_func(df, factor_param, factor_col_name)
            
            # 对因子列的空值进行填充
            df[factor_col_name] = df[factor_col_name].fillna(0)
            
        except Exception as e:
            print(f"计算后置过滤因子 {factor_name} 时出错: {str(e)}")
    return df

def save_to_hdf(data, file_path):
    """
    保存数据到HDF文件
    
    Parameters:
    data (dict): 要保存的数据字典
    file_path (str): HDF文件路径
    """
    try:
        # 创建cache目录如果不存在
        cache_dir = os.path.dirname(file_path)
        if not os.path.exists(cache_dir):
            os.makedirs(cache_dir)
        
        # 保存到HDF文件
        with pd.HDFStore(file_path, mode='w') as store:
            for idx, (symbol, df) in enumerate(data.items()):
                store.put(symbol, df, format='table')
        
        print(f"因子数据已保存到 {file_path}")
    except Exception as e:
        print(f"保存因子数据到HDF文件失败: {str(e)}")
        import traceback
        traceback.print_exc()

def calc_factors(config):
    """
    因子计算主函数（适配选股逻辑模式）
    
    Parameters:
    config (dict): 配置信息
    
    Returns:
    dict: 添加了因子值的基金数据字典
    """
    # 直接从固定的HDF文件路径加载数据
    market_data_file = 'data/cache/market_data.h5'
    fund_data = load_from_hdf(market_data_file)
    
    if not fund_data:
        print("未能加载基金数据，无法进行因子计算")
        return {}
    
    # 获取因子配置
    pre_filter_factors = config.factor_config.get('pre_filter_factors', [])
    screening_factors = config.factor_config.get('screening_factors', [])
    post_filter_factors = config.factor_config.get('post_filter_factors', [])
    
    # 获取持仓周期配置
    holding_period = config.holding_period if hasattr(config, 'holding_period') else '1W'
    
    # 将持仓周期转换为天数
    if holding_period == '1D':
        period_days = 1
    elif holding_period == '1W':
        period_days = 7
    elif holding_period == '1M':
        period_days = 30
    else:
        period_days = 20
    
    # 处理每只基金的数据
    for idx, (symbol, df) in tqdm(enumerate(fund_data.items()), total=len(fund_data), desc="计算因子", unit="只"):
        try:
            # 前置过滤因子计算
            df = pre_filter(df, pre_filter_factors)
            
            # 计算每日变化率（对应选股逻辑中的涨跌幅）
            df = daily_change(df)
            
            # 筛选因子计算和综合评分
            df = factor_calculation(df, screening_factors)
            
            # 后置过滤因子计算
            df = post_filtering(df, post_filter_factors)
            
            # 按照选股逻辑，添加下周期涨跌幅数据
            # 将每日涨跌幅转换为下周期每天涨跌幅列表
            if 'daily_change' in df.columns:
                # 计算下周期每天涨跌幅（未来period_days天的涨跌幅）
                # 使用向量化操作提高性能
                df['下周期每天涨跌幅'] = None
                
                # 使用向量化操作替代循环
                for i in range(len(df) - period_days):
                    daily_changes = df['daily_change'].iloc[i+1:i+period_days+1]
                    if len(daily_changes) == period_days:
                        df.iloc[i, df.columns.get_loc('下周期每天涨跌幅')] = ','.join(map(str, daily_changes.values))
                
                # 计算下日开盘买入涨跌幅（假设开盘价等于前一日收盘价）
                df['下日_开盘买入涨跌幅'] = df['daily_change'].shift(-1)
                
                # 添加交易状态标识（参考选股逻辑）
                df['下日_是否交易'] = 1  # 基金通常每天都可交易
                df['下日_开盘涨停'] = False  # 基金没有涨停限制
            
            # 更新基金数据
            fund_data[symbol] = df
            
        except Exception as e:
            print(f"处理基金 {symbol} 的因子计算时出错: {str(e)}")
            import traceback
            traceback.print_exc()
    
    # 保存带有因子的数据到HDF文件
    cache_file_path = 'data/cache/fund_data_with_factors.h5'
    save_to_hdf(fund_data, cache_file_path)
    
    return fund_data