"""
基金选择模块
按照持仓周期循环进行基金选择和收益计算"""

from typing import Any
import pandas as pd
import numpy as np
import os
import logging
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

def calculate_shares_with_min_limit(selected_symbols, fund_data, date, total_capital, min_shares=100, enable_min_shares=True):
    """
    根据A股真实交易规则计算实际持仓（严格100股取整）
    
    规则：
    1. 每只标的独立计算，理论可买数量向下取整至100的整数倍
    2. 不允许持有0~99零散股
    3. 剩余资金保留为现金，不跨标的合并凑手
    4. 返回详细计算过程
    
    Parameters:
    selected_symbols (list): 选中的股票代码列表
    fund_data (dict): 基金数据字典
    date: 调仓日期
    total_capital (float): 可用资金（总资金）
    min_shares (int): 最小交易单位（默认100股=1手）
    enable_min_shares (bool): 是否启用最小持仓股数限制（保留兼容，始终按100股取整）
    
    Returns:
    tuple: (holdings_dict, actual_capital_used, removed_symbols, rebalance_detail)
        - holdings_dict: {symbol: {'shares': 股数, 'value': 占用资金, 'price': 买入价, 'weight': 权重}}
        - actual_capital_used: 实际占用的资金
        - removed_symbols: 因资金不足被移除的股票列表
        - rebalance_detail: 调仓计算过程详情
    """
    holdings_dict = {}
    removed_symbols = []
    prices = {}
    rebalance_detail = {
        'total_capital': total_capital,
        'stocks': []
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
            actual_shares = int(theoretical_shares)
            actual_shares = (actual_shares // min_shares) * min_shares
            
            if actual_shares < min_shares:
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

def calculate_capital_growth(config, offset=0, notifier=None, alarm_mode=False):
    """
    根据选定的基金和调仓周期，计算资金曲线
    在每个调仓日重新选择基金

    Parameters:
    config (module): 配置信息模块
    offset (int): 调仓起始偏移天数
    notifier (WeChatNotifier): 企业微信通知器（可选）
    alarm_mode (bool): 是否为告警模式（True:只记录最新调仓, False:记录所有历史调仓）

    Returns:
    tuple: (pd.DataFrame: 资金曲线数据, dict: 最后一次调仓信息)
    """
    fund_path = config.data_config.get('fund_path')
    if config.data_config.get('use_bayesian_cache', False):
        fund_data_file = os.path.join(fund_path, 'cache', 'fund_data_with_factors_bayesian.h5')
        if not os.path.exists(fund_data_file):
            fund_data_file = os.path.join(fund_path, 'cache', 'fund_data_with_factors.h5')
    else:
        fund_data_file = os.path.join(fund_path, 'cache', 'fund_data_with_factors.h5')
    fund_data = load_from_hdf(fund_data_file)
    
    # 设置日志记录器
    log_dir = os.path.join(fund_path, '..', '..', 'data', 'logs')
    os.makedirs(log_dir, exist_ok=True)
    
    strategy_name = getattr(config, 'backtest_name', 'default')
    safe_name = ''.join(c for c in strategy_name if c.isalnum() or c in ('_', '-', '（', '）'))
    log_file = os.path.join(log_dir, f'{safe_name}.log')
    
    logger = logging.getLogger(f'rebalance_{offset}')
    logger.setLevel(logging.INFO)
    logger.handlers = []
    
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
    current_holdings = {}  # 当前持仓 {symbol: {'shares': N, 'buy_price': P}}
    current_capital = config.initial_usdt if hasattr(config, 'initial_usdt') else 100000  # 初始资金
    cash = current_capital  # 闲置现金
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
    min_shares = config.min_shares if hasattr(config, 'min_shares') else 100
    enable_min_shares = config.enable_min_shares if hasattr(config, 'enable_min_shares') else False
    keep_holding_on_empty = config.keep_holding_on_empty if hasattr(config, 'keep_holding_on_empty') else True
    
    print(f"🧮 配置参数 - 前置过滤: {len(pre_filter_factors)}, 后置过滤: {len(post_filter_factors)}, 筛选因子 {len(screening_factors)}, 最大持仓 {max_holding}")
    print(f"⚙️ 资金重新分配开启 {reallocate_funds}")
    print(f"⚙️ A股交易规则: 最低{min_shares}股/手，向下取整，闲置现金独立核算")
    print(f"⚙️ 选不出基金时: {'继续持有旧仓' if keep_holding_on_empty else '空仓转现金'}")
    
    # 循环处理每个交易日
    for date in tqdm(sorted_dates, desc="回测进度"):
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
                                logger.info(f"")
                                logger.info(f"📅 {date} 调仓计算过程:")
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
                
                current_date_idx = sorted_dates.index(date)
                if current_date_idx + rebalance_days < len(sorted_dates):
                    next_rebalance_date = sorted_dates[current_date_idx + rebalance_days]
            else:
                current_date_idx = sorted_dates.index(date)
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
            print(f"{date}:⚠️ 非调仓日且没有持仓，跳过记录")
        
        # 递增当前持仓天数（在记录后递增，确保调仓日记录为0）
        current_period_days += 1
    
    # 转换为DataFrame
    capital_df = pd.DataFrame(capital_curve)
    
    if not capital_df.empty:
        capital_df['cumulative_return'] = (capital_df['capital'] / config.initial_usdt - 1) * 100
        print(f"\n✅ 回测完成，最终资金 {current_capital:.2f}")
        print(f"累计收益率 {capital_df['cumulative_return'].iloc[-1]:.2f}%")
    else:
        print("❌ 回测完成，但没有生成资金曲线数据")
    
    if last_rebalance_info:
        logger.info(f"")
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
        
        logger.info(f"")
        logger.info(f"📊 绩效统计:")
        logger.info(f"  累计收益率: {cumulative_return:.2f}%")
        logger.info(f"  年化收益率: {annual_return:.2f}%")
        logger.info(f"  最大回撤: {abs(max_drawdown):.2f}%")
        logger.info(f"  夏普比率: {sharpe_ratio:.2f}")
        logger.info(f"  胜率: {win_rate:.2f}% ({winning_periods}胜/{losing_periods}负)")
        logger.info(f"  盈亏比: {profit_loss_ratio:.2f}")
        logger.info(f"  交易天数: {len(capital_df)}")
    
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

def select_funds(config, offset_list=None, notifier=None, alarm_mode=False):
    """
    选择基金主函数（兼容backtest.py的调用接口）

    Parameters:
    config (module): 配置信息模块
    offset_list (list): 调仓起始偏移天数列表，如果为None则使用config.offset_list
    notifier (WeChatNotifier): 企业微信通知器（可选）
    alarm_mode (bool): 是否为告警模式（True:只记录最新调仓, False:记录所有历史调仓）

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
        
        if len(offset_list) == 1:
            capital_df, last_rebalance_info = calculate_capital_growth(config, offset=offset_list[0], notifier=notifier, alarm_mode=alarm_mode)
        else:
            capital_df_list = []
            for offset in offset_list:
                print(f"\n{'='*80}")
                print(f"开始处理Offset {offset}")
                print(f"{'='*80}")
                
                capital_df_offset, offset_last_rebalance = calculate_capital_growth(config, offset=offset, notifier=notifier, alarm_mode=alarm_mode)
                capital_df_offset['offset'] = offset
                capital_df_list.append(capital_df_offset)
                
                last_rebalance_info = offset_last_rebalance
                
                print(f"✅ Offset {offset} 完成")
            
            valid_dfs = [df for df in capital_df_list if not df.empty and 'daily_return' in df.columns and 'date' in df.columns]
            if valid_dfs:
                merged_returns_list = []
                for df in valid_dfs:
                    df_copy = df[['date', 'daily_return']].copy()
                    df_copy['date'] = pd.to_datetime(df_copy['date'])
                    df_copy = df_copy.set_index('date')
                    df_copy.columns = [f'daily_return_offset{df["offset"].iloc[0]}']
                    merged_returns_list.append(df_copy)
                
                merged_df = merged_returns_list[0]
                for i in range(1, len(merged_returns_list)):
                    merged_df = merged_df.join(merged_returns_list[i], how='outer')
                
                return_cols = [c for c in merged_df.columns if c.startswith('daily_return_offset')]
                merged_df['daily_return'] = merged_df[return_cols].mean(axis=1)
                merged_df = merged_df.sort_index()
                
                initial_capital = config.initial_usdt if hasattr(config, 'initial_usdt') else 100000
                merged_df['capital'] = initial_capital * (1 + merged_df['daily_return']).cumprod()
                merged_df['cumulative_return'] = (merged_df['capital'] / initial_capital - 1) * 100
                merged_df['date'] = merged_df.index
                merged_df = merged_df.reset_index(drop=True)
                
                rebalance_days = config.holding_period
                merged_df['current_period_days'] = 0
                merged_df['total_period_days'] = rebalance_days
                merged_df['is_rebalance_day'] = False
                merged_df['holdings'] = [[] for _ in range(len(merged_df))]
                merged_df['stock_market_value'] = merged_df['capital']
                merged_df['cash'] = 0.0
                merged_df['holdings_market_values'] = [{} for _ in range(len(merged_df))]
                
                capital_df = merged_df[['date', 'capital', 'daily_return', 'cumulative_return', 'holdings', 'stock_market_value', 'cash', 'holdings_market_values', 'current_period_days', 'total_period_days', 'is_rebalance_day']].copy()
            else:
                capital_df = pd.DataFrame()
        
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
            holdings_mv = row.get('holdings_market_values', {})
            if isinstance(holdings, list) and len(holdings) > 0:
                for fund_code in holdings:
                    fund_name = fund_code
                    if fund_code in fund_data:
                        df = fund_data[fund_code]
                        if 'name' in df.columns and not df.empty:
                            fund_name = df['name'].iloc[-1]
                    
                    market_value = holdings_mv.get(fund_code, 0) if isinstance(holdings_mv, dict) else 0
                    
                    holdings_list.append({
                        'date': row['date'],
                        'fund_code': fund_code,
                        'fund_name': fund_name,
                        'market_value': market_value,
                        'weight': market_value / row['stock_market_value'] if row.get('stock_market_value', 0) > 0 else 0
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
        'last_rebalance_date': last_rebalance_info['date'] if last_rebalance_info else None,
        'last_rebalance_info': last_rebalance_info
    }