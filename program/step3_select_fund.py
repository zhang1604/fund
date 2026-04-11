"""
基金选择模块
按照持仓周期循环进行基金选择和收益计算"""

from typing import Any
import pandas as pd
import numpy as np
import os
from datetime import datetime, timedelta
from tqdm import tqdm

try:
    from program.utils.wechat_notifier import WeChatNotifier
    WECHAT_NOTIFIER_AVAILABLE = True
except ImportError:
    WECHAT_NOTIFIER_AVAILABLE = False
    print("❌ 警告: 未找到 wechat_notifier 模块，将不发送企业微信通知")

def load_benchmark_data(config):
    """
    加载基准数据（沪深300ETF和创业板ETF）

    Parameters:
    config: 配置信息模块

    Returns:
    tuple: (benchmark_data1, benchmark_data2)
    """
    fund_path = config.data_config.get('fund_path')
    start_date = config.backtest_time_config.get('start_date')
    end_date = config.backtest_time_config.get('end_date')

    start_date_dt = datetime.strptime(start_date, '%Y-%m-%d')
    end_date_dt = datetime.strptime(end_date, '%Y-%m-%d')

    benchmark_file = os.path.join(fund_path, '159919.csv')
    benchmark_data1 = None
    if os.path.exists(benchmark_file):
        try:
            benchmark_data1 = pd.read_csv(benchmark_file)
            # 转换日期列为datetime类型
            benchmark_data1['date'] = pd.to_datetime(benchmark_data1['date'])
            # 筛选回测时间段内的数据
            benchmark_data1 = benchmark_data1[(benchmark_data1['date'] >= start_date_dt) & (benchmark_data1['date'] <= end_date_dt)]
            # 重置索引
            benchmark_data1 = benchmark_data1.reset_index(drop=True)
            print("✅ 基准数据1（沪深300ETF）加载成功")
        except Exception as e:
            print(f"❌ 加载基准数据1时出错: {str(e)}")
            benchmark_data1 = None
    else:
        print("❌ 未找到基准数据1文件，将不绘制基准曲线1")
    
    # 尝试加载创业板ETF作为基准数据2
    benchmark_file2 = os.path.join(fund_path, '159952.csv')
    benchmark_data2 = None
    if os.path.exists(benchmark_file2):
        try:
            benchmark_data2 = pd.read_csv(benchmark_file2)
            # 转换日期列为datetime类型
            benchmark_data2['date'] = pd.to_datetime(benchmark_data2['date'])
            # 筛选回测时间段内的数据
            benchmark_data2 = benchmark_data2[(benchmark_data2['date'] >= start_date_dt) & (benchmark_data2['date'] <= end_date_dt)]
            # 重置索引
            benchmark_data2 = benchmark_data2.reset_index(drop=True)
            print("✅ 基准数据2（创业板ETF）加载成功")
        except Exception as e:
            print(f"❌ 加载基准数据2时出错: {str(e)}")
            benchmark_data2 = None
    else:
        print("❌ 未找到基准数据2文件，将不绘制基准曲线2")
    
    return benchmark_data1, benchmark_data2

def load_from_hdf(file_path):
    """
    从HDF文件加载数据
    
    Parameters:
    file_path (str): HDF文件路径
    
    Returns:
    dict: 包含基金数据的字典    """
    try:
        data = {}
        print(f"🌀 正在打开HDF文件: {file_path}")
        with pd.HDFStore(file_path, mode='r') as store:
            # 获取所有键（基金代码）
            keys = store.keys()
            
            # 逐个加载基金数据
            for i, key in enumerate(keys):
                # 移除开头的斜杠
                symbol = key.lstrip('/')
                
                try:
                    # 加载基金数据
                    data[symbol] = store.get(key)
                    
                except Exception as e:
                    print(f"❌ 加载基金 {symbol} 失败: {str(e)}")
                    continue
                    
        print(f"✅ 成功从{file_path} 加载{len(data)} 只基金的数据")
        return data
    except Exception as e:
        print(f"❌ 从HDF文件加载数据失败: {str(e)}")
        import traceback
        traceback.print_exc()
        return {}

def delete_pre_filter(fund_data, pre_filter_factors):
    """
    删除不满足前置过滤条件的基金数据
    
    Parameters:
    fund_data (dict): 基金数据字典
    pre_filter_factors (list): 前置过滤因子配置
    
    Returns:
    dict: 过滤后的基金数据字典
    """
    # print(f"开始前置过滤，基金数量: {len(fund_data)}")
    # print(f"前置过滤因子数量: {len(pre_filter_factors)}")
    # print(f"前置过滤因子配置: {pre_filter_factors}")
    
    if not pre_filter_factors:
        print("❌ 没有前置过滤因子，跳过前置过滤")
        return fund_data
    
    # 为排名和百分位过滤预先计算所有基金的最新因子值、排名和百分位数
    factor_values_dict = {}
    factor_ranks_dict = {}
    factor_percentiles_dict = {}
    for factor_info in pre_filter_factors:
        factor_name, factor_param, filter_rule, keep_condition = factor_info
        
        # 构造实际的因子列名
        if factor_param is not None and factor_param != 0:
            factor_col_name = f"{factor_name}_{factor_param}"
        else:
            factor_col_name = factor_name
        
        if filter_rule.startswith('rank:') or filter_rule.startswith('pct:'):
            # 收集所有基金的最新因子值用于排名/百分位计算
            factor_values = []
            for symbol, df in fund_data.items():
                if factor_col_name in df.columns and not df.empty:
                    latest_value = df[factor_col_name].iloc[-1]
                    if not pd.isna(latest_value):
                        factor_values.append((symbol, latest_value))
            factor_values_dict[factor_col_name] = factor_values
            
            # 预计算排名（降序）
            temp_df = pd.DataFrame(factor_values, columns=['symbol', 'value'])
            temp_df['rank'] = temp_df['value'].rank(ascending=False)
            rank_dict = {row['symbol']: row['rank'] for _, row in temp_df.iterrows()}
            factor_ranks_dict[factor_col_name] = rank_dict
            
            # 预计算百分位数
            all_values = np.array([val for _, val in factor_values])
            percentile_dict = {}
            for symbol, val in factor_values:
                percentile = (np.sum(all_values < val) / len(all_values)) * 100
                percentile_dict[symbol] = percentile
            factor_percentiles_dict[factor_col_name] = percentile_dict
    
    filtered_data = {}
    removed_count = 0
    
    for symbol, df in fund_data.items():
        is_valid = True

        # 检查每个前置过滤因子
        for factor_info in pre_filter_factors:
            factor_name, factor_param, filter_rule, keep_condition = factor_info
            
            # 构造实际的因子列名（与pre_filter函数保持一致）
            if factor_param is not None and factor_param != 0:
                factor_col_name = f"{factor_name}_{factor_param}"
            else:
                factor_col_name = factor_name
            
            if factor_col_name in df.columns:
                # 解析过滤规则
                rule_parts = filter_rule.split(':')
                rule_type = rule_parts[0]
                rule_value = rule_parts[1]
                
                # 获取最新的因子值
                latest_value = df[factor_col_name].iloc[-1] if not df.empty else None
                
                # 如果值为NaN，则跳过该基金的过滤（保留）
                if pd.isna(latest_value):
                    continue
                
                if latest_value is not None:
                    # 根据规则类型进行判断
                    condition_met = False  # 是否满足过滤条件
                    
                    if rule_type == 'pct':
                        # 百分比过滤
                        operator = rule_value[:2] if rule_value.startswith(('>=', '<=', '==')) else rule_value[0]
                        threshold = float(rule_value[2:]) if rule_value.startswith(('>=', '<=', '==')) else float(rule_value[1:])
                        
                        # 使用预计算的百分位数
                        if factor_col_name in factor_percentiles_dict and symbol in factor_percentiles_dict[factor_col_name]:
                            percentile = factor_percentiles_dict[factor_col_name][symbol]
                        else:
                            # 如果没有预计算，则跳过该基金
                            is_valid = False
                            break
                        
                        if operator == '>=' and percentile >= threshold:
                            condition_met = True
                        elif operator == '>' and percentile > threshold:
                            condition_met = True
                        elif operator == '<=' and percentile <= threshold:
                            condition_met = True
                        elif operator == '<' and percentile < threshold:
                            condition_met = True
                        elif operator == '==' and abs(percentile - threshold) <= 0.001:
                            condition_met = True
                            
                    elif rule_type == 'rank':
                        # 排名过滤（在整个基金集合中计算排名）
                        operator = rule_value[:2] if rule_value.startswith(('>=', '<=', '==')) else rule_value[0]
                        threshold = int(rule_value[2:]) if rule_value.startswith(('>=', '<=', '==')) else int(rule_value[1:])
                        
                        # 使用预计算的排名
                        if factor_col_name in factor_ranks_dict and symbol in factor_ranks_dict[factor_col_name]:
                            fund_rank = factor_ranks_dict[factor_col_name][symbol]
                        else:
                            # 如果没有预计算，则跳过该基金
                            is_valid = False
                            break
                        
                        if operator == '>=' and fund_rank >= threshold:
                            condition_met = True
                        elif operator == '>' and fund_rank > threshold:
                            condition_met = True
                        elif operator == '<=' and fund_rank <= threshold:
                            condition_met = True
                        elif operator == '<' and fund_rank < threshold:
                            condition_met = True
                        elif operator == '==' and fund_rank == threshold:
                            condition_met = True
                            
                    elif rule_type == 'val':
                        # 数值过滤
                        operator = rule_value[:2] if rule_value.startswith(('>=', '<=', '==')) else rule_value[0]
                        threshold = float(rule_value[2:]) if rule_value.startswith(('>=', '<=', '==')) else float(rule_value[1:])
                        
                        if operator == '>=' and latest_value >= threshold:
                            condition_met = True
                        elif operator == '>' and latest_value > threshold:
                            condition_met = True
                        elif operator == '<=' and latest_value <= threshold:
                            condition_met = True
                        elif operator == '<' and latest_value < threshold:
                            condition_met = True
                        elif operator == '==' and abs(latest_value - threshold) <= 0.001:
                            condition_met = True
                    
                    # 根据keep_condition决定是否保留该基金
                    if keep_condition:
                        # 保留满足条件的基金，如果不满足条件则标记为无效
                        if not condition_met:
                            is_valid = False
                            removed_count += 1
                            # print(f"  剔除基金 {symbol}: 不满足条件{factor_col_name} {filter_rule}")
                    else:
                        # 删除满足条件的基金，如果满足条件则标记为无效
                        if condition_met:
                            is_valid = False
                            removed_count += 1
                            # print(f"  剔除基金 {symbol}: 满足条件 {factor_col_name} {filter_rule}")
            else:
                print(f"❌ 警告: 基金 {symbol} 中不存在因子列{factor_col_name}，跳过该因子的过滤")

        # 如果满足所有前置条件，则保留该基金
        if is_valid:
            filtered_data[symbol] = df
    
    # print(f"前置过滤完成，剩余基金数量 {len(filtered_data)}，剔除基金数量 {removed_count}")
    return filtered_data

def aggregate_factors(fund_data, screening_factors):
    """
    聚合所有基金数据，根据筛选因子计算综合评分并排序
    
    Parameters:
    fund_data (dict): 基金数据字典
    screening_factors (list): 筛选因子配置    
    Returns:
    pd.DataFrame: 按照综合评分排序的基金数据    """
    # print(f"开始聚合因子，筛选因子数量 {len(screening_factors)}")
    
    if not screening_factors:
        print("❌ 没有筛选因子，使用默认排序")
        # 如果没有筛选因子，则按基金代码排序
        score_data = []
        for symbol, df in fund_data.items():
            if not df.empty:
                fund_name = df['name'].iloc[-1] if 'name' in df.columns else symbol
                score_data.append({
                    'symbol': symbol,
                    'name': fund_name,
                    'total_score': 0
                })
        score_df = pd.DataFrame(score_data)
        return score_df
    
    # 预先计算所有基金的因子值和排名，避免重复计算
    # print("  预计算所有基金的因子值和排名...")
    factor_ranks_dict = {}
    for factor_info in screening_factors:
        factor_name, ascending, factor_param, factor_weight = factor_info
        
        # 构造实际的因子列名
        if factor_param is not None and factor_param != 0:
            factor_col_name = f"{factor_name}_{factor_param}"
        else:
            factor_col_name = factor_name
        
        # 收集所有基金的该因子值
        factor_values = []
        for symbol, df in fund_data.items():
            if factor_col_name in df.columns and not df.empty:
                latest_value = df[factor_col_name].iloc[-1]
                if not pd.isna(latest_value):
                    factor_values.append((symbol, latest_value))
        
        if factor_values:
            # 创建DataFrame并一次性计算所有基金的排名
            temp_df = pd.DataFrame(factor_values, columns=['symbol', 'value'])
            temp_df['rank'] = temp_df['value'].rank(ascending=ascending)
            
            # 计算归一化分数（排名越高分数越高）
            total_count = len(temp_df)
            temp_df['normalized_score'] = (total_count - temp_df['rank'] + 1) / total_count
            
            # 转换为字典以便快速查找
            rank_dict = {row['symbol']: row['normalized_score'] for _, row in temp_df.iterrows()}
            factor_ranks_dict[factor_col_name] = rank_dict
            # print(f"    因子 {factor_col_name}: {len(factor_values)} 只基金有有效值")
    
    # 创建一个空的DataFrame来存储所有基金的最新评分
    score_data = []
    
    # 计算基金综合评分
    for idx, (symbol, df) in enumerate(fund_data.items()):
        
        if not df.empty:
            # 计算综合评分
            total_score = 0
            valid_factor_count = 0
            
            for factor_info in screening_factors:
                factor_name, ascending, factor_param, factor_weight = factor_info
                
                # 构造实际的因子列名
                if factor_param is not None and factor_param != 0:
                    factor_col_name = f"{factor_name}_{factor_param}"
                else:
                    factor_col_name = factor_name
                
                if factor_col_name in df.columns:
                    latest_value = df[factor_col_name].iloc[-1]
                    
                    # 如果值为NaN，则跳过该因子
                    if pd.isna(latest_value):
                        continue
                    
                    # 直接使用预计算的归一化分数
                    if factor_col_name in factor_ranks_dict and symbol in factor_ranks_dict[factor_col_name]:
                        normalized_score = factor_ranks_dict[factor_col_name][symbol]
                        
                        # 累加加权分数
                        total_score += normalized_score * factor_weight
                        valid_factor_count += 1
                else:
                    print(f"❌ 警告: 基金 {symbol} 中不存在因子列{factor_col_name}，跳过该因子")
            
            # 如果有有效因子，则添加到结果中
            if valid_factor_count > 0:
                fund_name = df['name'].iloc[-1] if 'name' in df.columns else symbol
                score_data.append({
                    'symbol': symbol,
                    'name': fund_name,
                    'total_score': total_score
                })
    
    # 转换为DataFrame并按综合评分排序
    score_df = pd.DataFrame(score_data)
    if not score_df.empty:
        score_df = score_df.sort_values('total_score', ascending=False)
    
    # print(f"聚合因子完成，有效基金数: {len(score_df)}")
    return score_df

def delete_post_filtering(score_df, fund_data, post_filter_factors):
    """
    删除不满足后置过滤条件的基金
    
    Parameters:
    score_df (pd.DataFrame): 已排序的基金评分数据
    fund_data (dict): 基金数据字典
    post_filter_factors (list): 后置过滤因子配置
    
    Returns:
    pd.DataFrame: 过滤后的基金评分数据
    """
    # print(f"开始后置过滤，基金数量: {len(score_df)}")
    # print(f"后置过滤因子数量: {len(post_filter_factors)}")
    
    if score_df.empty:
        return score_df
    
    if not post_filter_factors:
        print("❌ 没有后置过滤因子，跳过后置过滤")
        return score_df
    
    filtered_symbols = []
    
    # 为排名和百分位过滤预先计算所有基金的最新因子值、排名和百分位数
    factor_values_dict = {}
    factor_ranks_dict = {}
    factor_percentiles_dict = {}
    for factor_info in post_filter_factors:
        factor_name, factor_param, filter_rule, keep_condition = factor_info
        
        # 构造实际的因子列名（与pre_filter函数保持一致）
        if factor_param is not None and factor_param != 0:
            factor_col_name = f"{factor_name}_{factor_param}"
        else:
            factor_col_name = factor_name
        
        if filter_rule.startswith('rank:') or filter_rule.startswith('pct:'):
            # 收集所有基金的最新因子值用于排名/百分位计算
            factor_values = []
            for symbol, df in fund_data.items():
                if factor_col_name in df.columns and not df.empty:
                    latest_value = df[factor_col_name].iloc[-1]
                    if not pd.isna(latest_value):
                        factor_values.append((symbol, latest_value))
            factor_values_dict[factor_col_name] = factor_values
            
            # 预计算排名（降序）
            temp_df = pd.DataFrame(factor_values, columns=['symbol', 'value'])
            temp_df['rank'] = temp_df['value'].rank(ascending=False)
            rank_dict = {row['symbol']: row['rank'] for _, row in temp_df.iterrows()}
            factor_ranks_dict[factor_col_name] = rank_dict
            
            # 预计算百分位数
            all_values = np.array([val for _, val in factor_values])
            percentile_dict = {}
            for symbol, val in factor_values:
                percentile = (np.sum(all_values < val) / len(all_values)) * 100
                percentile_dict[symbol] = percentile
            factor_percentiles_dict[factor_col_name] = percentile_dict
    
    for _, row in score_df.iterrows():
        symbol = row['symbol']
        if symbol in fund_data:
            df = fund_data[symbol]
            is_valid = True
            
            # 检查每个后置过滤因子
            for factor_info in post_filter_factors:
                factor_name, factor_param, filter_rule, keep_condition = factor_info
                
                # 构造实际的因子列名（与pre_filter函数保持一致）
                if factor_param is not None and factor_param != 0:
                    factor_col_name = f"{factor_name}_{factor_param}"
                else:
                    factor_col_name = factor_name
                
                if factor_col_name in df.columns:
                    # 解析过滤规则
                    rule_parts = filter_rule.split(':')
                    rule_type = rule_parts[0]
                    rule_value = rule_parts[1]
                    
                    # 获取最新的因子值
                    latest_value = df[factor_col_name].iloc[-1] if not df.empty else None
                    
                    if latest_value is not None and not pd.isna(latest_value):
                        # 根据规则类型进行判断
                        condition_met = False  # 是否满足过滤条件
                        
                        if rule_type == 'pct':
                            # 百分比过滤
                            operator = rule_value[:2] if rule_value.startswith(('>=', '<=', '==')) else rule_value[0]
                            threshold = float(rule_value[2:]) if rule_value.startswith(('>=', '<=', '==')) else float(rule_value[1:])
                            
                            # 使用预计算的百分位数
                            if factor_col_name in factor_percentiles_dict and symbol in factor_percentiles_dict[factor_col_name]:
                                percentile = factor_percentiles_dict[factor_col_name][symbol]
                            else:
                                # 如果没有预计算，则跳过该基金
                                is_valid = False
                                break
                            
                            if operator == '>=' and percentile >= threshold:
                                condition_met = True
                            elif operator == '>' and percentile > threshold:
                                condition_met = True
                            elif operator == '<=' and percentile <= threshold:
                                condition_met = True
                            elif operator == '<' and percentile < threshold:
                                condition_met = True
                            elif operator == '==' and abs(percentile - threshold) <= 0.001:
                                condition_met = True
                                
                        elif rule_type == 'rank':
                            # 排名过滤（在整个基金集合中计算排名）
                            operator = rule_value[:2] if rule_value.startswith(('>=', '<=', '==')) else rule_value[0]
                            threshold = int(rule_value[2:]) if rule_value.startswith(('>=', '<=', '==')) else int(rule_value[1:])
                            
                            # 使用预计算的排名
                            if factor_col_name in factor_ranks_dict and symbol in factor_ranks_dict[factor_col_name]:
                                fund_rank = factor_ranks_dict[factor_col_name][symbol]
                            else:
                                # 如果没有预计算，则跳过该基金
                                is_valid = False
                                break
                            
                            if operator == '>=' and fund_rank >= threshold:
                                condition_met = True
                            elif operator == '>' and fund_rank > threshold:
                                condition_met = True
                            elif operator == '<=' and fund_rank <= threshold:
                                condition_met = True
                            elif operator == '<' and fund_rank < threshold:
                                condition_met = True
                            elif operator == '==' and fund_rank == threshold:
                                condition_met = True
                                
                        elif rule_type == 'val':
                            # 数值过滤
                            operator = rule_value[:2] if rule_value.startswith(('>=', '<=', '==')) else rule_value[0]
                            threshold = float(rule_value[2:]) if rule_value.startswith(('>=', '<=', '==')) else float(rule_value[1:])
                            
                            if operator == '>=' and latest_value >= threshold:
                                condition_met = True
                            elif operator == '>' and latest_value > threshold:
                                condition_met = True
                            elif operator == '<=' and latest_value <= threshold:
                                condition_met = True
                            elif operator == '<' and latest_value < threshold:
                                condition_met = True
                            elif operator == '==' and abs(latest_value - threshold) <= 0.001:
                                condition_met = True
                        
                        # 根据keep_condition决定是否保留该基金
                        # keep_condition=True: 保留满足条件的基金
                        # keep_condition=False: 删除满足条件的基金（保留不满足条件的）
                        if keep_condition:
                            # 保留满足条件的基金，如果不满足条件则标记为无效
                            if not condition_met:
                                is_valid = False
                        else:
                            # 删除满足条件的基金，如果满足条件则标记为无效
                            if condition_met:
                                is_valid = False
            
            # 如果满足所有后置条件，则保留该基金
            if is_valid:
                filtered_symbols.append(symbol)
    
    # 返回过滤后的数据
    filtered_df = score_df[score_df['symbol'].isin(filtered_symbols)]
    # print(f"后置过滤完成，剩余基金数量 {len(filtered_df)}")
    return filtered_df

def calculate_capital_growth(config, offset=0, notifier=None):
    """
    根据选定的基金和调仓周期，计算资金曲线
    在每个调仓日重新选择基金

    Parameters:
    config (module): 配置信息模块
    offset (int): 调仓起始偏移天数
    notifier (WeChatNotifier): 企业微信通知器（可选）

    Returns:
    tuple: (pd.DataFrame: 资金曲线数据, dict: 最后一次调仓信息)
    """
    fund_path = config.data_config.get('fund_path')
    fund_data_file = os.path.join(fund_path, 'cache', 'fund_data_with_factors.h5')
    fund_data = load_from_hdf(fund_data_file)

    if not fund_data:
        print("❌ 未能加载基金数据，无法进行回测")
        return pd.DataFrame()

    print(f"✅ 成功加载 {len(fund_data)} 只基金的数据")

    rebalance_days = config.holding_period
    
    print(f"🧮 调仓周期: {rebalance_days} ")
    
    # 获取所有交易日
    all_dates = set()
    for df in fund_data.values():
        if 'date' in df.columns:
            all_dates.update(df['date'].tolist())
    
    # 按日期排序
    sorted_dates = sorted(list(all_dates))
    print(f"🧮 总交易天数 {len(sorted_dates)}")
    
    # 初始化结果列表
    capital_curve = []
    holdings_list = []  # 记录每日持仓信息
    current_holdings = {}  # 当前持仓 {symbol: weight}
    current_capital = config.initial_usdt if hasattr(config, 'initial_usdt') else 100000  # 初始资金
    last_rebalance_info = None  # 记录最后一次调仓信息
    
    # 跟踪当前调仓周期的天数
    current_period_days = 0  # 当前持仓天数
    
    # 获取第一个调仓日（考虑offset偏移）
    first_rebalance_idx = min(offset, len(sorted_dates) - 1)
    next_rebalance_date = sorted_dates[first_rebalance_idx] if sorted_dates else None
    print(f"第一个调仓日: {next_rebalance_date} (偏移天数: {offset})")
    
    # 获取配置参数
    pre_filter_factors = config.factor_config.get('pre_filter_factors', [])
    post_filter_factors = config.factor_config.get('post_filter_factors', [])
    screening_factors = config.factor_config.get('screening_factors', [])
    max_holding = config.max_holding_count if hasattr(config, 'max_holding_count') else 10
    reallocate_funds = config.reallocate_funds if hasattr(config, 'reallocate_funds') else True
    
    print(f"🧮 配置参数 - 前置过滤: {len(pre_filter_factors)}, 后置过滤: {len(post_filter_factors)}, 筛选因子 {len(screening_factors)}, 最大持仓 {max_holding}")
    print(f"⚙️ 资金重新分配开启 {reallocate_funds}")
    
    # 循环处理每个交易日
    for date in tqdm(sorted_dates, desc="回测进度"):
        is_rebalance_day = False  # 标记是否是调仓日
        old_holdings = current_holdings.copy() if current_holdings else {}  # 记录调仓前的持仓
        
        # 检查是否到达调仓日
        if date == next_rebalance_date:
            is_rebalance_day = True
            # 调仓日，重置持仓天数
            current_period_days = 0
            # print(f"\n{date}: 开始重新选择基金...")
            
            # 获取截至前一交易日的数据（使用前一交易日收盘价进行决策）
            filtered_fund_data = {}
            for symbol, df in fund_data.items():
                # 只保留前一交易日及之前的数据（不包含当天）
                df_filtered = df[df['date'] < date].copy()
                if not df_filtered.empty:
                    filtered_fund_data[symbol] = df_filtered
            
            # print(f"{date}: 截至前一交易日，有 {len(filtered_fund_data)} 只基金有数据")
            
            # ===步骤1: 前置过滤===
            filtered_data = delete_pre_filter(filtered_fund_data, pre_filter_factors)
            # print(f"{date}: 前置过滤后剩余基金数量 {len(filtered_data)}")
            
            # 标记是否需要跳过调仓
            skip_rebalance = False
            
            if len(filtered_data) == 0:
                # print(f"{date}: 前置过滤后没有基金，跳过本次调仓，但保留当前持仓")
                skip_rebalance = True
            else:
                # ===步骤2: 因子排序选股===
                score_df = aggregate_factors(filtered_data, screening_factors)
                # print(f"{date}: 聚合因子后基金数量 {len(score_df)}")
                
                if len(score_df) == 0:
                    # print(f"{date}: 聚合因子后没有基金，跳过本次调仓，但保留当前持仓")
                    skip_rebalance = True
                else:
                    # 选取排名靠前的基金（不超过最大持仓数量）
                    selected_funds = score_df.head(max_holding)
                    # print(f"{date}: 选中基金数量: {len(selected_funds)}")
                    # print(f"{date}: 选中基金列表: {selected_funds['symbol'].tolist()}")
                    
                    # ===步骤3: 后置过滤===
                    # 记录过滤前的状态
                    selected_count_before = len(selected_funds)
                    total_weight_before = sum([1.0 / max_holding] * selected_count_before)
                    
                    # 执行后置过滤
                    filtered_selected = delete_post_filtering(selected_funds, filtered_data, post_filter_factors)
                    # print(f"{date}: 后置过滤前基金数量 {selected_count_before}")
                    # print(f"{date}: 后置过滤后基金数量 {len(filtered_selected)}")
                    
                    if len(filtered_selected) == 0:
                        # print(f"{date}: 后置过滤后没有基金，跳过本次调仓，但保留当前持仓")
                        skip_rebalance = True
                    else:
                        # ===步骤4: 计算持仓权重===
                        # 计算选中基金的权重
                        selected_symbols = filtered_selected['symbol'].tolist()
                        num_selected = len(selected_symbols)
                        
                        if reallocate_funds:
                            # 启用资金重新分配：平均分配给所有选中的基金（满仓模式）
                            weight = 1.0 / num_selected
                            # print(f"{date}: 启用资金重新分配（满仓），每个基金权重 {weight:.4f}")
                        else:
                            # 不启用资金重新分配：保持原权重（部分仓位模式）
                            weight = 1.0 / max_holding
                            # print(f"{date}: 不启用资金重新分配（部分仓位），每个基金权重: {weight:.4f}")
                        
                        # 更新当前持仓
                        current_holdings = {symbol: weight for symbol in selected_symbols}
                        
                        # print(f"{date}: 更新持仓，持仓基金数量 {len(current_holdings)}")
                        
                        # 记录最后一次调仓信息，用于后续发送通知
                        last_rebalance_info = {
                            'date': date,
                            'selected_funds_list': [],
                            'current_capital': current_capital
                        }
                        
                        for symbol in selected_symbols:
                            fund_name = filtered_selected[filtered_selected['symbol'] == symbol]['name'].values[0] if not filtered_selected[filtered_selected['symbol'] == symbol].empty else symbol
                            last_rebalance_info['selected_funds_list'].append({
                                'symbol': symbol,
                                'name': fund_name,
                                'weight': weight
                            })
            
            # 计算下一个调仓日
            if skip_rebalance:
                current_date_idx = sorted_dates.index(date)
                if current_date_idx + rebalance_days < len(sorted_dates):
                    next_rebalance_date = sorted_dates[current_date_idx + rebalance_days]
            else:
                current_date_idx = sorted_dates.index(date)
                if current_date_idx + rebalance_days < len(sorted_dates):
                    next_rebalance_date = sorted_dates[current_date_idx + rebalance_days]
                    # print(f"{date}: 下一个调仓日: {next_rebalance_date}")
                else:
                    next_rebalance_date = None
                    # print(f"{date}: 已到达最后一个交易日")
        
        # 计算当日收益
        if current_holdings or is_rebalance_day:
            # 计算当日收益率
            portfolio_return = 0
            
            # 初始化portfolio_return为0，确保总是有值
            portfolio_return = 0
            
            if is_rebalance_day and old_holdings:
                # 检查调仓前后基金是否完全相同（包括数量和代码）
                old_symbols = set(old_holdings.keys())
                new_symbols = set(current_holdings.keys())
                holdings_unchanged = (old_symbols == new_symbols) and (len(old_symbols) == len(new_symbols))
                
                if holdings_unchanged:
                    # 调仓前后基金相同，按照普通日计算收益率
                    daily_returns = []
                    for symbol, weight in current_holdings.items():
                        if symbol in fund_data:
                            df = fund_data[symbol]
                            df_date = df[df['date'] == date]
                            if not df_date.empty and 'close' in df.columns and len(df) > 1 and df_date.index[0] > 0:
                                prev_close = df.iloc[df_date.index[0] - 1]['close']
                                curr_close = df_date['close'].iloc[0]
                                if prev_close > 0:
                                    daily_return = (curr_close - prev_close) / prev_close
                                    daily_returns.append(daily_return * weight)
                    
                    if daily_returns:
                        portfolio_return = sum(daily_returns)
                        # print(f"{date}: 调仓日但持仓未变化，按普通日计算收益率 {portfolio_return:.6f}")
                    else:
                        print(f"{date}:⚠️ 调仓日但持仓未变化，无法计算收益率，默认收益率为0")
                else:
                    # 调仓日且持仓变化：分别计算旧持仓和新持仓的收益
                    old_portfolio_return = 0
                    new_portfolio_return = 0
                    
                    # 计算旧持仓的收益：(开盘价 - 前一日收盘价) / 前一日收盘价
                    if old_holdings:
                        for symbol, weight in old_holdings.items():
                            if symbol in fund_data:
                                df = fund_data[symbol]
                                df_date = df[df['date'] == date]
                                if not df_date.empty and 'open' in df.columns and len(df) > 1 and df_date.index[0] > 0:
                                    prev_close = df.iloc[df_date.index[0] - 1]['close']
                                    open_price = df_date['open'].iloc[0]
                                    if prev_close > 0:
                                        old_return = (open_price - prev_close) / prev_close
                                        old_portfolio_return += old_return * weight
                                        # print(f"{date}: 旧持仓 {symbol} 从前一日收盘到开盘收益率: {old_return:.6f}, 权重: {weight:.4f}")
                    
                    # 计算新持仓的收益：(收盘价 - 开盘价) / 开盘价
                    if current_holdings:
                        for symbol, weight in current_holdings.items():
                            if symbol in fund_data:
                                df = fund_data[symbol]
                                df_date = df[df['date'] == date]
                                if not df_date.empty and 'open' in df.columns and 'close' in df.columns:
                                    open_price = df_date['open'].iloc[0]
                                    close_price = df_date['close'].iloc[0]
                                    if open_price > 0:
                                        new_return = (close_price - open_price) / open_price
                                        new_portfolio_return += new_return * weight
                                        # print(f"{date}: 新持仓 {symbol} 从开盘到收盘收益率: {new_return:.6f}, 权重: {weight:.4f}")
                    
                    # 总收益率 = 旧持仓收益率 + 新持仓收益率
                    portfolio_return = old_portfolio_return + new_portfolio_return
                    
                    # 扣除手续费（仅在调仓日且持仓变化时扣除）
                    c_rate = config.spot_c_rate if hasattr(config, 'spot_c_rate') else 0.001
                    portfolio_return = portfolio_return * (1 - c_rate)
                    # print(f"{date}: 调仓日且持仓变化，总收益率 {old_portfolio_return + new_portfolio_return:.6f}，扣除手续费后收益率 {portfolio_return:.6f}")
            else:
                # 非调仓日：使用当前持仓计算从昨日收盘到今日收盘的收益率
                daily_returns = []
                for symbol, weight in current_holdings.items():
                    if symbol in fund_data:
                        df = fund_data[symbol]
                        df_date = df[df['date'] == date]
                        if not df_date.empty and 'close' in df.columns and len(df) > 1 and df_date.index[0] > 0:
                            prev_close = df.iloc[df_date.index[0] - 1]['close']
                            curr_close = df_date['close'].iloc[0]
                            if prev_close > 0:
                                daily_return = (curr_close - prev_close) / prev_close
                                daily_returns.append(daily_return * weight)
                
                if daily_returns:
                    portfolio_return = sum(daily_returns)

            
            # 更新资金
            current_capital = current_capital * (1 + portfolio_return)
            
            # 总是记录资金曲线，确保调仓日数据不会缺失
            capital_curve.append({
                'date': date,
                'capital': current_capital,
                'daily_return': portfolio_return,
                'holdings': list(current_holdings.keys()),
                'current_period_days': current_period_days,
                'total_period_days': rebalance_days,
                'is_rebalance_day': is_rebalance_day
            })
        else:
            # 如果没有持仓且不是调仓日，跳过记录
            print(f"{date}:⚠️ 非调仓日且没有持仓，跳过记录")
        
        # 递增当前持仓天数（在记录后递增，确保调仓日记录为0）
        current_period_days += 1
    
    # 转换为DataFrame
    capital_df = pd.DataFrame(capital_curve)
    
    if not capital_df.empty:
        # 计算累计收益率
        capital_df['cumulative_return'] = (capital_df['capital'] / config.initial_usdt - 1) * 100
        print(f"\n✅ 回测完成，最终资金 {current_capital:.2f}")
        print(f"累计收益率 {capital_df['cumulative_return'].iloc[-1]:.2f}%")
    else:
        print("❌ 回测完成，但没有生成资金曲线数据")
    
    
    return capital_df, last_rebalance_info

def save_results(capital_df, output_path='data/回测结果'):
    """
    保存回测结果
    
    Parameters:
    capital_df (pd.DataFrame): 资金曲线数据
    output_path (str): 输出路径
    """
    if capital_df.empty:
        print("❌ 没有数据可保存")
        return
    
    # 创建输出目录
    os.makedirs(output_path, exist_ok=True)
    
    # 生成文件名（包含时间戳）
    filename = 'capital_curve.csv'
    filepath = os.path.join(output_path, filename)
    
    # 保存CSV文件
    capital_df.to_csv(filepath, index=False, encoding='utf-8-sig')
    print(f"✅ 资金曲线已保存到: {filepath}")
    
    return filepath

def select_funds(config, offset_list=None, notifier=None):
    """
    选择基金主函数（兼容backtest.py的调用接口）

    Parameters:
    config (module): 配置信息模块
    offset_list (list): 调仓起始偏移天数列表，如果为None则使用config.offset_list
    notifier (WeChatNotifier): 企业微信通知器（可选）

    Returns:
    dict: 包含资金增长率、持仓信息和基准数据的字典
    """
    print("🌀 开始基金轮动策略回测...")

    benchmark_data1, benchmark_data2 = load_benchmark_data(config)

    if offset_list is None:
        # 执行回测
        print("=" * 80)
        print("开始基金选择和收益计算")
        print("=" * 80)
        
        # 从config中读取offset_list配置
        offset_list = getattr(config, 'offset_list', [0])
        print(f"⚙️ Offset配置: {offset_list}")
        
        # 从config中读取reallocate_funds配置
        # reallocate_funds=True: 启用资金重新分配（剔除基金后资金平均分配到剩余基金）
        # reallocate_funds=False: 不启用资金重新分配（按原计划分配）
        reallocate_funds = config.reallocate_funds if hasattr(config, 'reallocate_funds') else True
        print(f"⚙️资金重新分配模式: {'启用（满仓）' if reallocate_funds else '禁用（部分仓位）'}")
        
        # 初始化last_rebalance_info
        last_rebalance_info = None
        
        # 如果只有一个offset，直接计算
        if len(offset_list) == 1:
            capital_df, last_rebalance_info = calculate_capital_growth(config, offset=offset_list[0], notifier=notifier)
        else:
            # 多个offset，循环计算
            capital_df_list = []
            for offset in offset_list:
                print(f"\n{'='*80}")
                print(f"开始处理Offset {offset}")
                print(f"{'='*80}")
                
                capital_df_offset, offset_last_rebalance = calculate_capital_growth(config, offset=offset, notifier=notifier)
                capital_df_offset['offset'] = offset
                capital_df_list.append(capital_df_offset)
                
                # 更新last_rebalance_info为最后一个offset的调仓信息
                last_rebalance_info = offset_last_rebalance
                
                print(f"✅ Offset {offset} 完成")
            
            # 合并所有offset的结果
            capital_df = pd.concat(capital_df_list, ignore_index=True)
        
        # 保存结果
        if not capital_df.empty:
            save_results(capital_df)
            
            # 打印结果摘要
            print("\n" + "=" * 80)
            print("📊  回测结果摘要")
            print("=" * 80)
            print(f"初始资金: {config.initial_usdt:.2f}")
            print(f"最终资金 {capital_df['capital'].iloc[-1]:.2f}")
            print(f"累计收益率 {capital_df['cumulative_return'].iloc[-1]:.2f}%")
            print(f"交易天数: {len(capital_df)}")
            print("=" * 80)
    
    # 构建持仓DataFrame
    holdings_df = pd.DataFrame()
    if not capital_df.empty and 'holdings' in capital_df.columns:
        fund_path = config.data_config.get('fund_path')
        fund_data_file = os.path.join(fund_path, 'cache', 'fund_data_with_factors.h5')
        fund_data = load_from_hdf(fund_data_file)

        holdings_list = []
        for idx, row in capital_df.iterrows():
            holdings = row['holdings']
            if isinstance(holdings, list) and len(holdings) > 0:
                for i, fund_code in enumerate(holdings):
                    # 从fund_data中获取基金名称
                    fund_name = fund_code  # 默认使用基金代码
                    if fund_code in fund_data:
                        df = fund_data[fund_code]
                        if 'name' in df.columns and not df.empty:
                            fund_name = df['name'].iloc[-1]
                    
                    holdings_list.append({
                        'date': row['date'],
                        'fund_code': fund_code,
                        'fund_name': fund_name,
                        'weight': 1.0 / len(holdings)
                    })
        
        if holdings_list:
            holdings_df = pd.DataFrame(holdings_list)
            holdings_df['date'] = pd.to_datetime(holdings_df['date'])
    
    # 返回结果字典（兼容backtest.py的调用接口）
    return {
        'capital_growth': capital_df,
        'holdings': holdings_df,
        'benchmark_data1': benchmark_data1,
        'benchmark_data2': benchmark_data2,
        'last_rebalance_date': last_rebalance_info['date'] if last_rebalance_info else None
    }