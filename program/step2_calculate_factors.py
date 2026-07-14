"""
因子计算模块
"""

import pandas as pd
import importlib
import logging
import os
import sys
from tqdm import tqdm

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

# 修复 B4-5/B4-6: 添加模块 logger，替代 print 和静默 except
logger = logging.getLogger('step2_calculate_factors')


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
        # 修复 B4-5: 改用 logger.error 替代 print，便于 UI 模式下被 LogCapture 捕获
        logger.error(f"从HDF文件加载数据失败: {file_path}: {e}")
        return {}

def _import_factor(factor_name):
    """
    导入因子模块，兼容 factors/ 和 factors/Alpha_factors/ 两种路径

    Parameters:
    factor_name (str): 因子模块名称

    Returns:
    module or None: 因子模块，导入失败返回 None
    """
    for module_path in [f'factors.{factor_name}', f'factors.Alpha_factors.{factor_name}']:
        try:
            return importlib.import_module(module_path)
        except Exception as e:
            # 修复 B4-6 + M1-10: 提升至 warning 级别（生产可见），便于运维定位缺失因子
            # 原 bug: 仅 logger.debug，生产 INFO 级下对用户等效静默
            logger.warning(f"导入因子模块 {module_path} 失败: {e}")
            continue
    return None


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
            factor_module = _import_factor(factor_name)
            if factor_module is None:
                print(f"❌ 无法导入前置过滤因子 {factor_name}，已尝试: factors/{factor_name}.py 和 factors/Alpha_factors/{factor_name}.py")
                continue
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
    for factor_name, sort_order, factor_param, weight in screening_factors:
        try:
            factor_module = _import_factor(factor_name)
            if factor_module is None:
                print(f"❌ 无法导入筛选因子 {factor_name}，已尝试: factors/{factor_name}.py 和 factors/Alpha_factors/{factor_name}.py")
                continue
            signal_func = getattr(factor_module, 'signal')
            factor_col_name = f'{factor_name}_{factor_param}'
            
            df = signal_func(df, factor_param, factor_col_name)
            df[factor_col_name] = df[factor_col_name].fillna(0)
        except Exception as e:
            print(f"❌ 计算筛选因子 {factor_name} 时出错: {str(e)}")
    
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
            factor_module = _import_factor(factor_name)
            if factor_module is None:
                print(f"❌ 无法导入后置过滤因子 {factor_name}，已尝试: factors/{factor_name}.py 和 factors/Alpha_factors/{factor_name}.py")
                continue
            signal_func = getattr(factor_module, 'signal')
            factor_col_name = f'{factor_name}_{factor_param}'
            
            df = signal_func(df, factor_param, factor_col_name)
            df[factor_col_name] = df[factor_col_name].fillna(0)
            
        except Exception as e:
            print(f"❌ 计算后置过滤因子 {factor_name} 时出错: {str(e)}")
    return df

def save_to_hdf(data, file_path):
    """
    保存数据到HDF文件（保留 float64 精度，避免 tool3/tool4 与 backtest 结果不一致）

    修复：原先将 float64 降级为 float32 以节省空间，但 float32 精度损失会改变
    AvgAmount_Filter 等因子列的边界值，导致 delete_pre_filter 在调仓日选基时
    排名翻转，选出不同基金。backtest 用 calc_factors 内存返回值（float64），
    tool3/tool4 用 load_from_hdf 磁盘版（float32），两者净值差 0.6%。

    保留 int64→int32 降级（int32 范围 ±21亿，无精度损失）。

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
                    if df_optimized[col].dtype == 'int64':
                        min_val = df_optimized[col].min()
                        max_val = df_optimized[col].max()
                        if min_val >= -2147483648 and max_val <= 2147483647:
                            df_optimized[col] = df_optimized[col].astype('int32')

                store.put(str(symbol), df_optimized, format='table')

        print(f"✅ 因子数据已保存到 {file_path}")
    except Exception as e:
        print(f"❌ 保存因子数据到HDF文件失败: {str(e)}")
        import traceback
        traceback.print_exc()

def calc_factors(config_module, fund_data=None):
    """
    因子计算主函数（适配选股逻辑模式）

    Parameters:
    config_module: 配置信息模块
    fund_data (dict): 预加载的基金数据字典（可选，传入时跳过 market_data.h5 加载）

    Returns:
    dict: 添加了因子值的基金数据字典
    """
    fund_path = config_module.data_config.get('fund_path')

    if fund_data is None:
        market_data_file = os.path.join(fund_path, 'cache', 'market_data.h5')
        fund_data = load_from_hdf(market_data_file)

    if not fund_data:
        # 修复 B5-1: 改用 logger.error 替代 print，便于 UI 模式下被 LogCapture 捕获
        logger.error("未能加载基金数据，无法进行因子计算")
        return {}

    pre_filter_factors = config_module.factor_config.get('pre_filter_factors', [])
    screening_factors = config_module.factor_config.get('screening_factors', [])
    post_filter_factors = config_module.factor_config.get('post_filter_factors', [])

    for symbol, df in tqdm(fund_data.items(), desc="计算因子", unit="只"):
        try:
            df = pre_filter(df, pre_filter_factors)
            df = daily_change(df)
            df = factor_calculation(df, screening_factors)
            df = post_filtering(df, post_filter_factors)

            # 修复 P0-01: 删除所有基于未来数据的派生列
            # - 下周期每天涨跌幅: 使用了 i+1..i+period_days 的未来数据
            # - 下日_开盘买入涨跌幅: 来自 daily_change.shift(-1)
            # - 下日_是否交易 / 下日_开盘涨停: 同上链路的衍生列
            # 这些列在历史回测/调参工具中曾被误用为特征，会导致未来函数泄漏，
            # 且 HDF 缓存一旦写入就长期污染下游所有调参与回测结果。
            future_columns = ['下周期每天涨跌幅', '下日_开盘买入涨跌幅', '下日_是否交易', '下日_开盘涨停']
            for col in future_columns:
                if col in df.columns:
                    df = df.drop(columns=[col])

            fund_data[symbol] = df

        except Exception as e:
            print(f"❌ 处理基金 {symbol} 的因子计算时出错: {str(e)}")
            import traceback
            traceback.print_exc()

    cache_file_path = os.path.join(fund_path, 'cache', 'fund_data_with_factors.h5')
    save_to_hdf(fund_data, cache_file_path)

    # 修复 P0-3: 写入缓存 meta，供下游工具（tool4 等）校验新鲜度。
    # 记录 market_data.h5 mtime + factor_config 指纹；任一变更即触发下游重建。
    # 注：下面三个变量复用函数 211-213 行的局部定义，确保指纹与实际计算使用的因子列表一致。
    try:
        from program.utils.cache_kit import write_hdf_cache_meta, compute_config_fingerprint
        market_data_file = os.path.join(fund_path, 'cache', 'market_data.h5')
        config_fp = compute_config_fingerprint({
            'pre_filter_factors': pre_filter_factors,
            'screening_factors': screening_factors,
            'post_filter_factors': post_filter_factors,
        })
        write_hdf_cache_meta(cache_file_path, market_data_file, config_fp)
    except Exception as e:
        print(f"⚠️ 写入缓存 meta 失败（不影响主流程）: {e}")

    return fund_data