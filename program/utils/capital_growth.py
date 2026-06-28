"""
修复 P2-07: 把 step3_select_fund 中过长的 calculate_capital_growth (391 行)
与配套的 load_from_hdf (37 行) 抽到独立模块, 减少 step3 文件行数与认知负担.

为保持向后兼容, step3_select_fund 仍 re-export 这两个函数.
"""

import os
import logging
from datetime import datetime, timedelta
from typing import Any, Dict, Optional, Tuple

import numpy as np
import pandas as pd
from tqdm import tqdm

# ----------------------------------------------------------------------------------
# 工具: 业绩统计
# ----------------------------------------------------------------------------------
logger = logging.getLogger('fund_rotation.capital_growth')


def load_from_hdf(file_path):
    """
    从HDF文件加载数据
    """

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

def calculate_shares_with_min_limit(selected_symbols, fund_data, date, total_capital, min_shares=100, enable_min_shares=True):
    """
    根据A股真实交易规则计算实际持仓（严格100股取整）

    规则：
    1. 每只标的独立计算，理论可买数量向下取整至100的整数倍
    2. 不允许持有0~99零散股
    3. 剩余资金保留为现金，不跨标的合并凑手
    4. 返回详细计算过程

    修复 P0-04:
      - 原实现在 enable_min_shares=False 时仍强制 // min_shares * min_shares，
        等价于忽略了 enable_min_shares 参数；现已按参数真正分支。
      - 浮点截断改用 math.floor，避免 int() 对负值向上截断的隐性行为。

    Parameters:
    selected_symbols (list): 选中的股票代码列表
    fund_data (dict): 基金数据字典
    date: 调仓日期
    total_capital (float): 可用资金（总资金）
    min_shares (int): 最小交易单位（默认100股=1手）
    enable_min_shares (bool): 是否启用最小持仓股数限制
        True: 按 min_shares 取整（默认，模拟 A 股真实场景）
        False: 直接取整到整数股，不强制 100 股倍数（仅用于研究/对比）

    Returns:
    tuple: (holdings_dict, actual_capital_used, removed_symbols, rebalance_detail)
        - holdings_dict: {symbol: {'shares': 股数, 'value': 占用资金, 'price': 买入价, 'weight': 权重}}
        - actual_capital_used: 实际占用的资金
        - removed_symbols: 因资金不足被移除的股票列表
        - rebalance_detail: 调仓计算过程详情
    """
    import math

    holdings_dict = {}
    removed_symbols = []
    prices = {}
    rebalance_detail = {
        'total_capital': total_capital,
        'stocks': [],
        'enable_min_shares': enable_min_shares,
        'min_shares': min_shares,
    }

    for symbol in selected_symbols:
        if symbol in fund_data:
            df = fund_data[symbol]
            df_filtered = df[df['date'] <= date]
            if not df_filtered.empty and 'close' in df_filtered.columns:
                latest_price = df_filtered['close'].iloc[-1]
                if not pd.isna(latest_price) and latest_price > 0:
                    prices[symbol] = latest_price
                    continue
        removed_symbols.append(symbol)
        rebalance_detail['stocks'].append({
            'symbol': symbol, 'status': '无数据', 'price': None,
            'theoretical_shares': None, 'actual_shares': None,
            'cost': None, 'cash_remainder': None
        })

    valid_symbols = [s for s in selected_symbols if s in prices]

    if not valid_symbols:
        return {}, 0, selected_symbols, rebalance_detail

    remaining_capital = total_capital
    iteration_count = 0
    max_iterations = 10

    while iteration_count < max_iterations:
        iteration_count += 1
        symbols_to_remove = []

        num_valid = len(valid_symbols)
        if num_valid == 0:
            break

        capital_per_stock = remaining_capital / num_valid

        for symbol in valid_symbols:
            price = prices[symbol]
            theoretical_shares = capital_per_stock / price

            # 修复 P0-04: 按 enable_min_shares 真正分支
            if enable_min_shares:
                # 严格 100 股取整
                actual_shares = (math.floor(theoretical_shares) // min_shares) * min_shares
            else:
                # 仅取整到整数股（不强制 100 股倍数），用于研究/对比
                actual_shares = math.floor(theoretical_shares)

            if actual_shares < (min_shares if enable_min_shares else 1):
                symbols_to_remove.append(symbol)
                rebalance_detail['stocks'].append({
                    'symbol': symbol, 'status': '资金不足', 'price': price,
                    'theoretical_shares': theoretical_shares,
                    'actual_shares': 0, 'cost': 0,
                    'cash_remainder': 0
                })
            else:
                cost = actual_shares * price
                cash_remainder = capital_per_stock - cost
                holdings_dict[symbol] = {
                    'shares': actual_shares,
                    'value': cost,
                    'price': price,
                    'weight': cost / total_capital
                }
                rebalance_detail['stocks'].append({
                    'symbol': symbol, 'status': '买入', 'price': price,
                    'theoretical_shares': theoretical_shares,
                    'actual_shares': actual_shares, 'cost': cost,
                    'cash_remainder': cash_remainder
                })
        
        if not symbols_to_remove:
            break
        
        for symbol in symbols_to_remove:
            valid_symbols.remove(symbol)
            removed_symbols.append(symbol)
            if symbol in holdings_dict:
                del holdings_dict[symbol]
        
        actual_used = sum(h['value'] for h in holdings_dict.values())
        remaining_capital = total_capital - actual_used
    
    total_weight = sum(h['weight'] for h in holdings_dict.values())
    if total_weight > 0:
        for symbol in holdings_dict:
            holdings_dict[symbol]['weight'] = holdings_dict[symbol]['value'] / sum(h['value'] for h in holdings_dict.values())
    
    actual_capital_used = sum(h['value'] for h in holdings_dict.values())
    rebalance_detail['actual_capital_used'] = actual_capital_used
    rebalance_detail['idle_cash'] = total_capital - actual_capital_used
    
    return holdings_dict, actual_capital_used, removed_symbols, rebalance_detail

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



def calculate_capital_growth(config, offset=0, notifier=None, alarm_mode=False, fund_data=None, verbose=True):
    """
    根据选定的基金和调仓周期，计算资金曲线
    在每个调仓日重新选择基金

    Parameters:
    config (module): 配置信息模块
    offset (int): 调仓起始偏移天数
    notifier (WeChatNotifier): 企业微信通知器（可选）
    alarm_mode (bool): 是否为告警模式（True:只记录最新调仓, False:记录所有历史调仓）
    fund_data (dict): 预加载的基金数据字典（可选，传入时跳过 HDF 加载，优化器批量调用时应使用）
    verbose (bool): 是否输出详细日志（优化器批量调用时应设为 False）

    Returns:
    tuple: (pd.DataFrame: 资金曲线数据, dict: 最后一次调仓信息)
    """
    fund_path = config.data_config.get('fund_path')
    if fund_data is None:
        if config.data_config.get('use_bayesian_cache', False):
            fund_data_file = os.path.join(fund_path, 'cache', 'fund_data_with_factors_bayesian.h5')
            if not os.path.exists(fund_data_file):
                fund_data_file = os.path.join(fund_path, 'cache', 'fund_data_with_factors.h5')
        else:
            fund_data_file = os.path.join(fund_path, 'cache', 'fund_data_with_factors.h5')
        fund_data = load_from_hdf(fund_data_file)
    
    # 设置日志记录器（verbose=False 时仅保留文件日志，不创建控制台 handler）
    strategy_name = getattr(config, 'backtest_name', 'default')
    logger = logging.getLogger(f'rebalance_{offset}')
    logger.setLevel(logging.INFO)
    logger.handlers = []
    
    if verbose:
        log_dir = os.path.join(fund_path, '..', '..', 'data', 'logs')
        os.makedirs(log_dir, exist_ok=True)
        safe_name = ''.join(c for c in strategy_name if c.isalnum() or c in ('_', '-', '（', '）'))
        log_file = os.path.join(log_dir, f'{safe_name}.log')
        
        fh = logging.FileHandler(log_file, mode='a', encoding='utf-8')
        fh.setLevel(logging.INFO)
        ch = logging.StreamHandler()
        ch.setLevel(logging.INFO)
        
        formatter = logging.Formatter('%(message)s')
        fh.setFormatter(formatter)
        ch.setFormatter(formatter)
        
        logger.addHandler(fh)
        logger.addHandler(ch)
        
        logger.info(f"\n{'='*60}")
        logger.info(f"运行时间: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")
        logger.info(f"策略: {strategy_name}")
        logger.info(f"{'='*60}")

    if not fund_data:
        if verbose:
            print("未能加载基金数据，无法进行回测")
        return pd.DataFrame()

    if verbose:
        print(f"成功加载 {len(fund_data)} 只基金的数据")

    rebalance_days = config.holding_period
    
    if verbose:
        print(f"调仓周期: {rebalance_days} ")
    
    # 获取所有交易日
    all_dates = set()
    for df in fund_data.values():
        if 'date' in df.columns:
            all_dates.update(df['date'].tolist())
    
    # 按日期排序
    sorted_dates = sorted(list(all_dates))
    date_to_idx = {d: i for i, d in enumerate(sorted_dates)}  # O(1) 日期索引查找
    if verbose:
        print(f"总交易天数 {len(sorted_dates)}")
    
    # 初始化结果列表
    capital_curve = []
    holdings_list = []  # 记录每日持仓信息
    current_holdings = {}  # 当前持仓 {symbol: {'shares': N, 'buy_price': P}}
    current_capital = config.initial_usdt if hasattr(config, 'initial_usdt') else 100000  # 初始资金
    cash = current_capital  # 闲置现金
    last_rebalance_info = None  # 记录最后一次调仓信息
    
    # 跟踪当前调仓周期的天数
    current_period_days = 0  # 当前持仓天数
    
    # 获取第一个调仓日（考虑offset偏移）
    first_rebalance_idx = min(offset, len(sorted_dates) - 1)
    next_rebalance_date = sorted_dates[first_rebalance_idx] if sorted_dates else None
    if verbose:
        print(f"第一个调仓日: {next_rebalance_date} (偏移天数: {offset})")
    
    # 获取配置参数
    pre_filter_factors = config.factor_config.get('pre_filter_factors', [])
    post_filter_factors = config.factor_config.get('post_filter_factors', [])
    screening_factors = config.factor_config.get('screening_factors', [])
    max_holding = config.max_holding_count if hasattr(config, 'max_holding_count') else 10
    reallocate_funds = config.reallocate_funds if hasattr(config, 'reallocate_funds') else True
    min_shares = config.min_shares if hasattr(config, 'min_shares') else 100
    # 修复 P0-04: 与内层循环保持一致，A 股真实场景下默认应取整
    enable_min_shares = config.enable_min_shares if hasattr(config, 'enable_min_shares') else True
    keep_holding_on_empty = config.keep_holding_on_empty if hasattr(config, 'keep_holding_on_empty') else False

    if verbose:
        print(f"配置参数 - 前置过滤: {len(pre_filter_factors)}, 后置过滤: {len(post_filter_factors)}, 筛选因子 {len(screening_factors)}, 最大持仓 {max_holding}")
        print(f"资金重新分配开启 {reallocate_funds}")
        # 修复 P0-04: 打印 enable_min_shares 真实值，避免"日志与行为"不一致
        print(f"A股交易规则: 最低{min_shares}股/手，{'强制' if enable_min_shares else '不强制'}取整，闲置现金独立核算")
        print(f"选不出基金时: {'继续持有旧仓' if keep_holding_on_empty else '空仓转现金'}")
    
    # 循环处理每个交易日
    for date in tqdm(sorted_dates, desc="回测进度", disable=not verbose):
        is_rebalance_day = False
        old_holdings = current_holdings.copy() if current_holdings else {}
        
        # 检查是否到达调仓日
        if date == next_rebalance_date:
            is_rebalance_day = True
            current_period_days = 0
            
            filtered_fund_data = {}
            for symbol, df in fund_data.items():
                df_filtered = df[df['date'] < date].copy()
                if not df_filtered.empty:
                    filtered_fund_data[symbol] = df_filtered
            
            skip_rebalance = False
            
            if len(filtered_fund_data) == 0:
                skip_rebalance = True
            else:
                # ===步骤1: 前置过滤===
                filtered_data = delete_pre_filter(filtered_fund_data, pre_filter_factors)
                
                if len(filtered_data) == 0:
                    skip_rebalance = True
                else:
                    # ===步骤2: 因子排序选股===
                    score_df = aggregate_factors(filtered_data, screening_factors)
                    
                    if len(score_df) == 0:
                        skip_rebalance = True
                    else:
                        # 选取排名靠前的基金（不超过最大持仓数量）
                        selected_funds = score_df.head(max_holding)
                        
                        selected_count_before = len(selected_funds)
                        
                        # ===步骤3: 后置过滤===
                        filtered_selected = delete_post_filtering(selected_funds, filtered_data, post_filter_factors)
                    
                    if len(filtered_selected) == 0:
                        skip_rebalance = True
                    else:
                        selected_symbols = filtered_selected['symbol'].tolist()
                        
                        min_shares = config.min_shares if hasattr(config, 'min_shares') else 100
                        enable_min_shares = config.enable_min_shares if hasattr(config, 'enable_min_shares') else True
                        
                        # === A股真实交易规则调仓 ===
                        # 步骤1: 卖出旧持仓，回收现金（按当日收盘价）
                        sell_proceeds = 0
                        for symbol, h in old_holdings.items():
                            if symbol in fund_data:
                                df = fund_data[symbol]
                                sell_price = None
                                df_date = df[df['date'] == date]
                                if not df_date.empty and 'close' in df_date.columns:
                                    sell_price = df_date['close'].iloc[0]
                                if sell_price is None or pd.isna(sell_price) or sell_price <= 0:
                                    df_before = df[df['date'] <= date]
                                    if not df_before.empty and 'close' in df_before.columns:
                                        sell_price = df_before['close'].iloc[-1]
                                if sell_price is not None and not pd.isna(sell_price) and sell_price > 0:
                                    sell_proceeds += h['shares'] * sell_price
                        
                        # 扣除卖出手续费
                        c_rate = config.spot_c_rate if hasattr(config, 'spot_c_rate') else 0.001
                        sell_fee = sell_proceeds * c_rate
                        sell_proceeds_after_fee = sell_proceeds - sell_fee
                        
                        # 可用总资金 = 旧持仓卖出回收 + 原有闲置现金
                        available_capital = cash + sell_proceeds_after_fee
                        
                        # 步骤2: 用可用资金买入新持仓（严格100股取整）
                        # 买入价使用当日收盘价，与卖出价和市值计算价保持一致
                        # 选股决策仍基于前一日数据，不存在未来函数
                        
                        # 预留买入手续费空间
                        capital_for_stocks = available_capital / (1 + c_rate)
                        
                        holdings_info, actual_capital_used, removed_symbols, rebalance_detail = calculate_shares_with_min_limit(
                            selected_symbols=selected_symbols,
                            fund_data=fund_data,
                            date=date,
                            total_capital=capital_for_stocks,
                            min_shares=min_shares,
                            enable_min_shares=enable_min_shares
                        )
                        
                        # 买入手续费 = 实际占用资金 × 手续费率
                        buy_fee = actual_capital_used * c_rate
                        
                        if removed_symbols:
                            logger.info(f"{date}: 因资金不足移除 {len(removed_symbols)} 只: {removed_symbols}")
                        
                        if not holdings_info:
                            logger.info(f"{date}: 资金不足无法买入，全部持有现金")
                            skip_rebalance = True
                        else:
                            # 更新持仓（存储实际股数和买入价）
                            current_holdings = {}
                            for symbol, info in holdings_info.items():
                                current_holdings[symbol] = {
                                    'shares': info['shares'],
                                    'buy_price': info['price']
                                }
                            
                            # 更新现金 = 可用资金 - 实际占用资金 - 买入手续费
                            cash = available_capital - actual_capital_used - buy_fee
                            
                            last_rebalance_info = {
                                'date': date,
                                'selected_funds_list': [],
                                'current_capital': actual_capital_used + cash,
                                'actual_capital_used': actual_capital_used,
                                'idle_cash': cash,
                                'holdings_detail': holdings_info,
                                'rebalance_detail': rebalance_detail,
                                'available_capital': available_capital,
                                'sell_proceeds': sell_proceeds_after_fee,
                                'buy_fee': buy_fee
                            }
                            
                            for symbol, info in holdings_info.items():
                                fund_name = filtered_selected[filtered_selected['symbol'] == symbol]['name'].values[0] if not filtered_selected[filtered_selected['symbol'] == symbol].empty else symbol
                                last_rebalance_info['selected_funds_list'].append({
                                    'symbol': symbol,
                                    'name': fund_name,
                                    'shares': info.get('shares'),
                                    'value': info.get('value'),
                                    'price': info.get('price'),
                                    'weight': info['weight']
                                })
                            
                            if not alarm_mode:
                                logger.info("")
                                logger.info(f"{date} 调仓计算过程:")
                                logger.info(f"  可用资金: {available_capital:,.2f} (闲置现金 {cash + actual_capital_used + buy_fee - sell_proceeds_after_fee:,.2f} + 卖出回收 {sell_proceeds_after_fee:,.2f})")
                                for stock_detail in rebalance_detail['stocks']:
                                    if stock_detail['status'] == '买入':
                                        logger.info(f"  {stock_detail['symbol']}: 理论可买 {stock_detail['theoretical_shares']:.1f}股 → 取整 {stock_detail['actual_shares']}股 × {stock_detail['price']:.3f} = {stock_detail['cost']:,.2f}")
                                    elif stock_detail['status'] == '资金不足':
                                        logger.info(f"  {stock_detail['symbol']}: 理论可买 {stock_detail['theoretical_shares']:.1f}股 → 不足{min_shares}股，跳过")
                                logger.info(f"  占用资金: {actual_capital_used:,.2f} | 买入手续费: {buy_fee:,.2f} | 剩余现金: {cash:,.2f}")
                                logger.info(f"  账户总净值: {actual_capital_used + cash:,.2f}")
            
            # 计算下一个调仓日
            if skip_rebalance:
                if not keep_holding_on_empty and old_holdings:
                    sell_proceeds = 0
                    for symbol, h in old_holdings.items():
                        if symbol in fund_data:
                            df = fund_data[symbol]
                            sell_price = None
                            df_date = df[df['date'] == date]
                            if not df_date.empty and 'close' in df_date.columns:
                                sell_price = df_date['close'].iloc[0]
                            if sell_price is None or pd.isna(sell_price) or sell_price <= 0:
                                df_before = df[df['date'] <= date]
                                if not df_before.empty and 'close' in df_before.columns:
                                    sell_price = df_before['close'].iloc[-1]
                            if sell_price is not None and not pd.isna(sell_price) and sell_price > 0:
                                sell_proceeds += h['shares'] * sell_price
                    
                    c_rate = config.spot_c_rate if hasattr(config, 'spot_c_rate') else 0.001
                    sell_fee = sell_proceeds * c_rate
                    cash = cash + sell_proceeds - sell_fee
                    current_holdings = {}
                
                current_date_idx = date_to_idx[date]
                if current_date_idx + rebalance_days < len(sorted_dates):
                    next_rebalance_date = sorted_dates[current_date_idx + rebalance_days]
            else:
                current_date_idx = date_to_idx[date]
                if current_date_idx + rebalance_days < len(sorted_dates):
                    next_rebalance_date = sorted_dates[current_date_idx + rebalance_days]
                else:
                    next_rebalance_date = None
        
        # 计算当日资产（按收盘价计算市值）
        if current_holdings or is_rebalance_day:
            stock_market_value = 0
            holdings_market_values = {}
            
            for symbol, h in current_holdings.items():
                if symbol in fund_data:
                    df = fund_data[symbol]
                    df_date = df[df['date'] == date]
                    if not df_date.empty and 'close' in df_date.columns:
                        close_price = df_date['close'].iloc[0]
                        if not pd.isna(close_price) and close_price > 0:
                            mv = h['shares'] * close_price
                            stock_market_value += mv
                            holdings_market_values[symbol] = mv
                    else:
                        # 当日无数据，使用最近的历史收盘价
                        df_before = df[df['date'] <= date]
                        if not df_before.empty and 'close' in df_before.columns:
                            last_close = df_before['close'].iloc[-1]
                            if not pd.isna(last_close) and last_close > 0:
                                mv = h['shares'] * last_close
                                stock_market_value += mv
                                holdings_market_values[symbol] = mv
            
            total_net_value = stock_market_value + cash
            prev_capital = current_capital
            current_capital = total_net_value
            portfolio_return = (total_net_value / prev_capital - 1) if prev_capital > 0 else 0
            
            capital_curve.append({
                'date': date,
                'capital': total_net_value,
                'daily_return': portfolio_return,
                'holdings': list(current_holdings.keys()),
                'stock_market_value': stock_market_value,
                'cash': cash,
                'holdings_market_values': holdings_market_values,
                'current_period_days': current_period_days,
                'total_period_days': rebalance_days,
                'is_rebalance_day': is_rebalance_day
            })
        else:
            if verbose:
                print(f"{date}: 非调仓日且没有持仓，跳过记录")
        
        # 递增当前持仓天数（在记录后递增，确保调仓日记录为0）
        current_period_days += 1
    
    # 转换为DataFrame
    capital_df = pd.DataFrame(capital_curve)
    
    if not capital_df.empty:
        capital_df['cumulative_return'] = (capital_df['capital'] / config.initial_usdt - 1) * 100
        if verbose:
            print(f"\n回测完成，最终资金 {current_capital:.2f}")
            print(f"累计收益率 {capital_df['cumulative_return'].iloc[-1]:.2f}%")
    else:
        if verbose:
            print("回测完成，但没有生成资金曲线数据")
    
    if last_rebalance_info:
        logger.info("")
        logger.info(f"📅 最新调仓记录 ({last_rebalance_info['date']}):")
        logger.info(f"  可用资金: {last_rebalance_info['available_capital']:,.2f}")
        for stock_detail in last_rebalance_info['rebalance_detail']['stocks']:
            if stock_detail['status'] == '买入':
                logger.info(f"  {stock_detail['symbol']}: 取整 {stock_detail['actual_shares']}股 × {stock_detail['price']:.3f} = {stock_detail['cost']:,.2f}")
            elif stock_detail['status'] == '资金不足':
                logger.info(f"  {stock_detail['symbol']}: 理论可买 {stock_detail['theoretical_shares']:.1f}股 → 不足{min_shares}股，跳过")
        logger.info(f"  占用资金: {last_rebalance_info['actual_capital_used']:,.2f} | 买入手续费: {last_rebalance_info['buy_fee']:,.2f} | 剩余现金: {last_rebalance_info['idle_cash']:,.2f}")
        logger.info(f"  账户总净值: {last_rebalance_info['current_capital']:,.2f}")
        logger.info(f"  持仓基金: {', '.join([f['symbol'] for f in last_rebalance_info['selected_funds_list']])}")
    
    if not capital_df.empty:
        initial_capital = config.initial_usdt if hasattr(config, 'initial_usdt') else 10000
        final_capital = capital_df['capital'].iloc[-1]
        cumulative_return = (final_capital / initial_capital - 1) * 100
        
        peak = capital_df['capital'].cummax()
        drawdown = (capital_df['capital'] - peak) / peak
        max_drawdown = drawdown.min() * 100
        
        returns = capital_df['daily_return'].dropna()
        annual_return = cumulative_return * 252 / len(capital_df) if len(capital_df) > 0 else 0
        annual_volatility = returns.std() * (252 ** 0.5) * 100 if len(returns) > 0 else 0
        sharpe_ratio = annual_return / annual_volatility if annual_volatility > 0 else 0
        
        winning_periods = len(returns[returns > 0])
        losing_periods = len(returns[returns < 0])
        win_rate = (winning_periods / len(returns)) * 100 if len(returns) > 0 else 0
        
        avg_return = returns.mean() * 100 if len(returns) > 0 else 0
        avg_win = returns[returns > 0].mean() * 100 if winning_periods > 0 else 0
        avg_loss = returns[returns < 0].mean() * 100 if losing_periods > 0 else 0
        profit_loss_ratio = abs(avg_win / avg_loss) if avg_loss != 0 else 0
        
        logger.info("")
        logger.info("📊 绩效统计:")
        logger.info(f"  累计收益率: {cumulative_return:.2f}%")
        logger.info(f"  年化收益率: {annual_return:.2f}%")
        logger.info(f"  最大回撤: {abs(max_drawdown):.2f}%")
        logger.info(f"  夏普比率: {sharpe_ratio:.2f}")
        logger.info(f"  胜率: {win_rate:.2f}% ({winning_periods}胜/{losing_periods}负)")
        logger.info(f"  盈亏比: {profit_loss_ratio:.2f}")
        logger.info(f"  交易天数: {len(capital_df)}")
    
    return capital_df, last_rebalance_info

