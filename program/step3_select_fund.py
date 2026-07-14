"""
基金选择模块
按照持仓周期循环进行基金选择和收益计算"""

import importlib.util
import pandas as pd
import os
from datetime import datetime

# 能力探测：检查 wechat_notifier 模块是否可用（不实际导入，避免副作用）
WECHAT_NOTIFIER_AVAILABLE = importlib.util.find_spec('program.utils.wechat_notifier') is not None
if not WECHAT_NOTIFIER_AVAILABLE:
    print("❌ 警告: 未找到 wechat_notifier 模块，将不发送企业微信通知")

# 修复 P2-07: 拆出 calculate_capital_growth / load_from_hdf 到 program/utils/capital_growth.py
# 保留 optimize_fund_data_index / build_slim_fund_data 的 re-export 以向后兼容下游引用
from program.utils.capital_growth import (
    calculate_capital_growth,
    load_from_hdf,
    optimize_fund_data_index,
    build_slim_fund_data,
)

# 显式声明 re-exports（pyflakes 据此不再标记为 unused import）
__all__ = [
    'calculate_capital_growth',
    'load_from_hdf',
    'optimize_fund_data_index',
    'build_slim_fund_data',
    'WECHAT_NOTIFIER_AVAILABLE',
]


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

def select_funds(config, offset_list=None, notifier=None, alarm_mode=False, fund_data=None):
    """
    选择基金主函数（兼容backtest.py的调用接口）

    Parameters:
    config (module): 配置信息模块
    offset_list (list): 调仓起始偏移天数列表，如果为None则使用config.offset_list
    notifier (WeChatNotifier): 企业微信通知器（可选）
    alarm_mode (bool): 是否为告警模式（True:只记录最新调仓, False:记录所有历史调仓）
    fund_data (dict): 预加载的基金数据字典（可选，传入时避免重复 HDF5 加载）

    Returns:
    dict: 包含资金增长率、持仓信息和基准数据的字典
    """
    print("🌀 开始基金轮动策略回测...")

    # 修复 P2-1: fund_data 为 None 时只加载一次并贯穿全流程，
    # 避免 calculate_capital_growth 与 holdings 构建各自 load_from_hdf 造成双重加载
    # （两次加载间缓存若被改写会导致资金曲线与持仓数据不一致）。
    if fund_data is None:
        fund_path = config.data_config.get('fund_path')
        fund_data_file = os.path.join(fund_path, 'cache', 'fund_data_with_factors.h5')
        fund_data = load_from_hdf(fund_data_file)

    benchmark_data1, benchmark_data2 = load_benchmark_data(config)

    # C3 修复: 将 offset_list 解析移到 if 块外，无论是否传入参数都执行回测
    # 原 bug: capital_df 和 last_rebalance_info 仅在 if offset_list is None 块内定义，
    # 当调用方传入 offset_list 参数时（非 None），跳过整个块，
    # 后续 `if not capital_df.empty` 和 `last_rebalance_info` 引用未定义变量 → NameError
    # 修复: 若传入 offset_list 则直接使用，否则从 config 读取
    if offset_list is None:
        offset_list = getattr(config, 'offset_list', [0])
    print(f"⚙️ Offset配置: {offset_list}")

    # 从config中读取reallocate_funds配置
    # reallocate_funds=True: 启用资金重新分配（剔除基金后资金平均分配到剩余基金）
    # reallocate_funds=False: 不启用资金重新分配（按原计划分配）
    reallocate_funds = config.reallocate_funds if hasattr(config, 'reallocate_funds') else True
    print(f"⚙️资金重新分配模式: {'启用（满仓）' if reallocate_funds else '禁用（部分仓位）'}")

    # 初始化last_rebalance_info
    last_rebalance_info = None

    # C6 修复（select_funds 内部）: 统一 initial_usdt 默认值，与 capital_growth.py 保持一致
    # 原 L196 默认值为 100000，与 capital_growth 默认值 10000 不一致；L223 直接访问 config.initial_usdt 无 hasattr 保护
    initial_capital_value = getattr(config, 'initial_usdt', 10000)

    if True:  # 原先的 if offset_list is None 已提升为无条件执行

        if len(offset_list) == 1:
            capital_df, last_rebalance_info = calculate_capital_growth(config, offset=offset_list[0], notifier=notifier, alarm_mode=alarm_mode, fund_data=fund_data)
        else:
            capital_df_list = []
            # M2-8 修复: 多 offset 合并时累积所有 offset 的调仓信息
            # 原 bug: 循环内 `last_rebalance_info = offset_last_rebalance` 每次覆盖，
            # 仅保留最后一个 offset 的信息，更早 offset 的调仓信息丢失
            all_rebalance_infos = []
            for offset in offset_list:
                print(f"\n{'='*80}")
                print(f"开始处理Offset {offset}")
                print(f"{'='*80}")

                capital_df_offset, offset_last_rebalance = calculate_capital_growth(config, offset=offset, notifier=notifier, alarm_mode=alarm_mode, fund_data=fund_data)
                capital_df_offset['offset'] = offset
                capital_df_list.append(capital_df_offset)

                last_rebalance_info = offset_last_rebalance  # 保留最后一个（向后兼容）
                if offset_last_rebalance is not None:
                    all_rebalance_infos.append({
                        'offset': offset,
                        **offset_last_rebalance,
                    })

                print(f"✅ Offset {offset} 完成")

            # 把所有 offset 的调仓信息附加到 last_rebalance_info 供下游使用
            if last_rebalance_info is not None:
                last_rebalance_info = dict(last_rebalance_info)
                last_rebalance_info['all_rebalance_infos'] = all_rebalance_infos
            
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
                
                initial_capital = initial_capital_value  # C6 修复: 使用函数开头统一获取的值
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
            print(f"初始资金: {initial_capital_value:.2f}")  # C6 修复: 使用 getattr 保护后的值
            print(f"最终资金 {capital_df['capital'].iloc[-1]:.2f}")
            print(f"累计收益率 {capital_df['cumulative_return'].iloc[-1]:.2f}%")
            print(f"交易天数: {len(capital_df)}")
            print("=" * 80)
    
    # 构建持仓DataFrame
    holdings_df = pd.DataFrame()
    if not capital_df.empty and 'holdings' in capital_df.columns:
        if fund_data is None:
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