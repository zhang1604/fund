"""
回测性能模拟和策略评估模块
"""

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt

# 设置中文字体
plt.rcParams['font.sans-serif'] = ['SimHei', 'Arial Unicode MS', 'DejaVu Sans']
plt.rcParams['axes.unicode_minus'] = False




from program.utils.plotly_chart import plot_detailed_capital_curve
def monthly_return(capital_curve):
    """
    计算每月收益率
    
    Parameters:
    capital_curve (pd.DataFrame): 资金曲线数据，包含'date'和'capital'列
    
    Returns:
    pd.DataFrame: 每月收益率数据，包含'date'和'monthly_return'列
    """
    if capital_curve.empty:
        return pd.DataFrame(columns=['date', 'monthly_return'])
    
    # 确保date列是datetime类型
    capital_curve_copy = capital_curve.copy()
    capital_curve_copy['date'] = pd.to_datetime(capital_curve_copy['date'])
    
    # 按月分组，取每月最后一个交易日的净值
    monthly_capital = capital_curve_copy.groupby(capital_curve_copy['date'].dt.to_period('M')).last()
    
    # 计算每月收益率
    monthly_returns = monthly_capital['capital'].pct_change()
    
    # 创建结果DataFrame
    result = pd.DataFrame({
        'date': monthly_capital['date'].values,
        'monthly_return': monthly_returns.values
    })
    
    # 移除第一行（因为没有前一个月的数据）
    result = result.dropna()
    
    return result


def evaluate_strategy_detailed(capital_curve, holdings_df=None, config=None, benchmark_data1=None, benchmark_data2=None, skip_chart=False):
    """
    对策略进行详细评价
    
    Parameters:
    capital_curve (pd.DataFrame): 资金曲线数据，包含'date'、'capital'和'daily_return'列
    holdings_df (pd.DataFrame): 持仓数据（可选）
    config (module): 配置信息模块（可选）
    benchmark_data1 (pd.DataFrame): 基准数据1（沪深300ETF）
    benchmark_data2 (pd.DataFrame): 基准数据2（创业板ETF）
    skip_chart (bool): 是否跳过图表生成（优化器批量调用时应设为True）
    
    Returns:
    dict: 包含评价结果的字典，包括'evaluation'、'monthly_returns'和'chart_path'
    """
    if capital_curve.empty or len(capital_curve) < 2:
        return {
            'evaluation': {},
            'monthly_returns': pd.DataFrame(),
            'chart_path': ""
        }
    
    # 计算累计收益率
    cumulative_return = (capital_curve['capital'].iloc[-1] / capital_curve['capital'].iloc[0]) - 1
    
    # 计算累积净值
    cumulative_net_value = capital_curve['capital'].iloc[-1] / capital_curve['capital'].iloc[0]
    
    # 计算年化收益率
    total_days = (capital_curve['date'].iloc[-1] - capital_curve['date'].iloc[0]).days
    # m31 修复: cumulative_return < -1 时 (1+cumulative_return) 为负数，
    # 负数的 fractional 幂产生 NaN/复数，年化收益应为 -100%（本金全损）
    if total_days > 0:
        base = 1 + cumulative_return
        if base <= 0:
            annual_return = -100.0  # 本金全损
        else:
            annual_return = (base ** (365 / total_days) - 1) * 100
    else:
        annual_return = 0
    
    # 计算日收益率序列
    daily_returns = capital_curve['daily_return']
    
    # 计算年化波动率
    annual_volatility = daily_returns.std() * np.sqrt(252)  # 假设一年252个交易日
    
    # 计算夏普比率（假设无风险利率为0）
    sharpe_ratio = annual_return / (annual_volatility * 100) if annual_volatility > 0 else 0
    
    # 计算最大回撤
    peak = capital_curve['capital'].expanding(min_periods=1).max()
    drawdown = (capital_curve['capital'] - peak) / peak
    max_drawdown = drawdown.min()
    # MC-1 修复: idxmin() 返回的是 index label，不能直接用 iloc（按位置取）。
    # 当 index 不是 RangeIndex（0,1,2,...）时，label 与位置不对应会错位取错行。
    # 改用 reset_index 后 idxmin() 取位置，或用 .loc 按 label 取
    # 这里 drawdown 的 index 来自 capital_curve，可能不是 RangeIndex（如 DatetimeIndex），
    # 统一用 reset_index 后取位置索引
    drawdown_reset = drawdown.reset_index(drop=True)
    max_drawdown_position = drawdown_reset.idxmin()  # 位置索引（0-based）
    max_drawdown_date = capital_curve['date'].iloc[max_drawdown_position] if max_drawdown_position < len(capital_curve) else None

    # 计算最大回撤开始和结束时间
    peak_before_max_drawdown = peak.iloc[:max_drawdown_position+1].idxmax() if max_drawdown_position > 0 else 0
    # peak_before_max_drawdown 是 label，需转换为位置
    if isinstance(peak_before_max_drawdown, (int, np.integer)):
        peak_position = int(peak_before_max_drawdown)
    else:
        # label 转 position
        peak_position = peak.index.get_loc(peak_before_max_drawdown)
    max_drawdown_start_date = capital_curve['date'].iloc[peak_position] if peak_position < len(capital_curve) else None
    max_drawdown_end_date = max_drawdown_date
    
    # 计算盈利和亏损周期数
    returns = capital_curve['daily_return']
    winning_periods = (returns > 0).sum()
    losing_periods = (returns < 0).sum()
    
    # 计算胜率
    win_rate = (winning_periods / len(returns)) * 100 if len(returns) > 0 else 0
    
    # 计算每周期平均收益
    avg_return = returns.mean() * 100
    
    # 计算盈亏收益比
    avg_win = returns[returns > 0].mean() if not returns[returns > 0].empty else 0
    avg_loss = returns[returns < 0].mean() if not returns[returns < 0].empty else 0
    profit_loss_ratio = abs(avg_win / avg_loss) if avg_loss != 0 else 0
    
    # 计算单周期最大盈利和最大亏损
    max_profit = returns.max() * 100
    max_loss = returns.min() * 100
    
    # 计算收益率标准差
    std_dev = returns.std() * 100
    
    # 计算每月收益
    monthly_returns = monthly_return(capital_curve)
    
    # 生成图表（skip_chart=True 时跳过，用于优化器批量调用场景）
    if skip_chart:
        chart_path = ""
    else:
        chart_path = plot_detailed_capital_curve(capital_curve, holdings_df, config, benchmark_data1, benchmark_data2)
    
    evaluation = {
        'cumulative_net_value': cumulative_net_value,
        'annual_return': annual_return,
        'max_drawdown': abs(max_drawdown) * 100,
        'max_drawdown_start': max_drawdown_start_date,
        'max_drawdown_end': max_drawdown_end_date,
        'winning_periods': winning_periods,
        'losing_periods': losing_periods,
        'win_rate': win_rate,
        'avg_return': avg_return,
        'profit_loss_ratio': profit_loss_ratio,
        'max_profit': max_profit,
        'max_loss': max_loss,
        'std_dev': std_dev,
        'sharpe_ratio': sharpe_ratio
    }
    
    return {
        'evaluation': evaluation,
        'monthly_returns': monthly_returns,
        'chart_path': chart_path
    }


def calculate_max_drawdown(capital_values):
    """
    计算最大回撤信息

    Parameters:
    capital_values (pd.Series): 资金净值序列

    Returns:
    dict: 包含最大回撤信息的字典；空输入返回 {}
    """
    # B6-4: 原实现仅计算 drawdown 局部变量但未返回（pyflakes 标记 dead local）。
    # 该函数在 step4_simulate_performance 中被 re-export 但当前未被调用，
    # 此处补全返回契约，与 docstring 一致。
    if capital_values is None or len(capital_values) == 0:
        return {}
    cummax = capital_values.cummax()
    drawdown = (capital_values - cummax) / cummax
    return {
        'max_drawdown': float(drawdown.min()),
        'max_drawdown_idx': int(drawdown.idxmin()),
    }


