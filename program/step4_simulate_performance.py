"""
回测性能模拟和策略评估模块
"""

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import os
from datetime import datetime, timedelta

# 设置中文字体
plt.rcParams['font.sans-serif'] = ['SimHei', 'Arial Unicode MS', 'DejaVu Sans']
plt.rcParams['axes.unicode_minus'] = False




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


def evaluate_strategy_detailed(capital_curve, holdings_df=None, config=None, benchmark_data1=None, benchmark_data2=None):
    """
    对策略进行详细评价
    
    Parameters:
    capital_curve (pd.DataFrame): 资金曲线数据，包含'date'、'capital'和'daily_return'列
    holdings_df (pd.DataFrame): 持仓数据（可选）
    config (module): 配置信息模块（可选）
    benchmark_data1 (pd.DataFrame): 基准数据1（沪深300ETF）
    benchmark_data2 (pd.DataFrame): 基准数据2（创业板ETF）
    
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
    annual_return = ((1 + cumulative_return) ** (365 / total_days) - 1) * 100 if total_days > 0 else 0
    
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
    max_drawdown_idx = drawdown.idxmin()
    max_drawdown_date = capital_curve['date'].iloc[max_drawdown_idx] if max_drawdown_idx < len(capital_curve) else None
    
    # 计算最大回撤开始和结束时间
    peak_before_max_drawdown = peak.iloc[:max_drawdown_idx+1].idxmax() if max_drawdown_idx > 0 else 0
    max_drawdown_start_date = capital_curve['date'].iloc[peak_before_max_drawdown] if peak_before_max_drawdown < len(capital_curve) else None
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
    
    # 生成图表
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
    dict: 包含最大回撤信息的字典
    """
    # 计算累计最高净值
    cummax = capital_values.cummax()
    
    # 计算回撤
    drawdown = (capital_values - cummax) / cummax


def plot_detailed_capital_curve(capital_curve, selected_funds=None, config=None, benchmark_data1=None, benchmark_data2=None):
    """
    绘制详细的资金曲线图，支持交互功能
    
    Parameters:
    capital_curve (pd.DataFrame): 资金曲线数据
    selected_funds (pd.DataFrame): 选定的基金列表（可为None）
    config (module): 配置信息模块
    benchmark_data1 (pd.DataFrame): 基准数据1（沪深300ETF）
    benchmark_data2 (pd.DataFrame): 基准数据2（创业板ETF）
    
    Returns:
    str: 生成的HTML文件路径
    """
    if capital_curve.empty:
        print("❌ 没有数据可以绘制")
        return ""
    
    try:
        import plotly.graph_objects as go
        import plotly.offline as pyo
        from plotly.subplots import make_subplots
    except ImportError:
        print("❌ Plotly未安装，尝试使用matplotlib绘制静态图表")
        return plot_capital_curve_static(capital_curve, config)
    
    # 准备数据
    capital_curve_copy = capital_curve.copy()
    capital_curve_copy['date'] = pd.to_datetime(capital_curve_copy['date'])
    
    # 计算净值（以初始资金为基准）
    initial_capital = capital_curve_copy['capital'].iloc[0]
    net_value = capital_curve_copy['capital'] / initial_capital
    
    # 计算最大回撤
    cummax = capital_curve_copy['capital'].cummax()
    drawdown = (capital_curve_copy['capital'] - cummax) / cummax * 100  # 转换为百分比
    
    # 获取持仓基金数量和名称
    holdings_count = []
    holdings_fund_names = []
    
    if selected_funds is not None and not selected_funds.empty:
        # 确保selected_funds的date列是datetime类型
        selected_funds_copy = selected_funds.copy()
        selected_funds_copy['date'] = pd.to_datetime(selected_funds_copy['date'])
        
        # 按日期分组获取每日持仓基金
        for date in capital_curve_copy['date']:
            daily_funds = selected_funds_copy[selected_funds_copy['date'] == date]
            
            # 过滤掉空持仓记录
            if 'fund_code' in daily_funds.columns:
                daily_funds = daily_funds[daily_funds['fund_code'] != '']
            
            if not daily_funds.empty:
                # 获取当日持仓基金代码和名称
                fund_codes = daily_funds['fund_code'].tolist()
                fund_names = daily_funds['fund_name'].tolist() if 'fund_name' in daily_funds.columns else fund_codes
                
                # 组合基金代码和名称
                fund_info = [f"{code}({name})" for code, name in zip(fund_codes, fund_names)]
                holdings_count.append(len(fund_codes))
                holdings_fund_names.append(fund_info)
            else:
                holdings_count.append(0)
                holdings_fund_names.append([])

    
    # 计算每日收益率（百分比）
    daily_returns = capital_curve_copy['daily_return'].fillna(0) * 100
    
    # 创建子图
    fig = make_subplots(
        rows=4, cols=1,
        shared_xaxes=True,
        vertical_spacing=0.06,
        subplot_titles=('净值曲线', '持仓基金数量', '日收益率', '资金构成'),
        row_heights=[0.3, 0.1, 0.15, 0.15],
        specs=[[{"secondary_y": True}], [{"secondary_y": False}], [{"secondary_y": False}], [{"secondary_y": True}]]
    )
    

    # 添加最大回撤柱状图（右侧Y轴，倒置）
    fig.add_trace(
        go.Bar(
            x=capital_curve_copy['date'],
            y=drawdown,
            name='最大回撤',
            marker=dict(color='#111111', opacity=0.7),  # 降低透明度，作为背景
            hovertemplate='日期: %{x}<br>回撤: %{y:.2f}%<extra></extra>'
        ),
        row=1, col=1, secondary_y=True
    )

    # 添加基准线1（沪深300ETF，如果有）
# 然后添加基准线（中间层）
    if benchmark_data1 is not None and not benchmark_data1.empty:
        benchmark_normalized = benchmark_data1['close'] / benchmark_data1['close'].iloc[0]
        fig.add_trace(
            go.Scatter(
                x=benchmark_data1['date'],
                y=benchmark_normalized,
                mode='lines',
                name='沪深300ETF',
                line=dict(color='#ff7f0e', width=1),
                hovertemplate='日期: %{x}<br>基准净值: %{y:.4f}<extra></extra>'
            ),
            row=1, col=1
        )

    if benchmark_data2 is not None and not benchmark_data2.empty:
        benchmark2_normalized = benchmark_data2['close'] / benchmark_data2['close'].iloc[0]
        fig.add_trace(
            go.Scatter(
                x=benchmark_data2['date'],
                y=benchmark2_normalized,
                mode='lines',
                name='创业板ETF',
                line=dict(color='#FF4500', width=1),
                hovertemplate='日期: %{x}<br>基准净值: %{y:.4f}<extra></extra>'
            ),
            row=1, col=1
        )

    # 添加净值曲线（策略净值）
    fig.add_trace(
        go.Scatter(
            x=capital_curve_copy['date'],
            y=net_value,
            mode='lines',
            name='策略净值',
            line=dict(color='#1f77b4', width=2),
            hovertemplate='日期: %{x}<br>净值: %{y:.4f}<extra></extra>'
        ),
        row=1, col=1
    )
    
    # 在净值曲线终点添加数值标注
    if len(net_value) > 0:
        last_date = capital_curve_copy['date'].iloc[-1]
        last_net_value = net_value.iloc[-1]
        fig.add_trace(
            go.Scatter(
                x=[last_date],
                y=[last_net_value],
                mode='markers+text',
                name='最终净值',
                marker=dict(color='#1f77b4', size=8, symbol='circle'),
                text=[f'{last_net_value:.2f}'],
                textposition='middle right',
                textfont=dict(color='#1f77b4', size=12, family='SimHei, Microsoft YaHei, Arial Unicode MS, sans-serif'),
                hoverinfo='skip',
                showlegend=False
            ),
            row=1, col=1
        )
    
    # 在基准线终点添加数值标注
    if benchmark_data1 is not None and not benchmark_data1.empty:
        benchmark_normalized = benchmark_data1['close'] / benchmark_data1['close'].iloc[0]
        if len(benchmark_normalized) > 0:
            b1_last_date = benchmark_data1['date'].iloc[-1]
            b1_last_value = benchmark_normalized.iloc[-1]
            fig.add_trace(
                go.Scatter(
                    x=[b1_last_date],
                    y=[b1_last_value],
                    mode='markers+text',
                    name='沪深300终值',
                    marker=dict(color='#ff7f0e', size=6, symbol='circle'),
                    text=[f'{b1_last_value:.2f}'],
                    textposition='middle right',
                    textfont=dict(color='#ff7f0e', size=10, family='SimHei, Microsoft YaHei, Arial Unicode MS, sans-serif'),
                    hoverinfo='skip',
                    showlegend=False
                ),
                row=1, col=1
            )

    if benchmark_data2 is not None and not benchmark_data2.empty:
        benchmark2_normalized = benchmark_data2['close'] / benchmark_data2['close'].iloc[0]
        if len(benchmark2_normalized) > 0:
            b2_last_date = benchmark_data2['date'].iloc[-1]
            b2_last_value = benchmark2_normalized.iloc[-1]
            fig.add_trace(
                go.Scatter(
                    x=[b2_last_date],
                    y=[b2_last_value],
                    mode='markers+text',
                    name='创业板终值',
                    marker=dict(color='#FF4500', size=6, symbol='circle'),
                    text=[f'{b2_last_value:.2f}'],
                    textposition='middle right',
                    textfont=dict(color='#FF4500', size=10, family='SimHei, Microsoft YaHei, Arial Unicode MS, sans-serif'),
                    hoverinfo='skip',
                    showlegend=False
                ),
                row=1, col=1
            )
    
    # 添加持仓基金数量柱状图
    # 创建自定义的hover文本，包含基金名称和数量
    hover_text = []
    for i, count in enumerate(holdings_count):
        if count > 0 and holdings_fund_names[i]:
            fund_list = holdings_fund_names[i]
            fund_str = '<br>'.join(fund_list)
            hover_text.append(f'日期: {capital_curve_copy["date"].iloc[i]}<br>持仓数量: {count}<br>持仓基金:<br>{fund_str}')
        else:
            hover_text.append(f'日期: {capital_curve_copy["date"].iloc[i]}<br>持仓数量: 0<br>无持仓')
    
    fig.add_trace(
        go.Bar(
            x=capital_curve_copy['date'],
            y=holdings_count,
            name='持仓数量',
            marker=dict(color='#2ca02c', opacity=1.0, line=dict(width=0)),
            hovertemplate='%{text}<extra></extra>',
            text=hover_text,
            hoverinfo='text'
        ),
        row=2, col=1
    )
    
    # 添加日收益率柱状图
    # 绘制日收益率
    daily_returns = capital_curve['daily_return'] * 100
    colors = ['#dc2626' if x < 0 else '#16a34a' for x in daily_returns]  # 使用更鲜艳的颜色
    fig.add_trace(
        go.Bar(
            x=capital_curve_copy['date'],
            y=daily_returns,
            name='日收益率',
            marker=dict(color=colors, opacity=1.0, line=dict(width=0)),
            hovertemplate='日期: %{x}<br>收益率: %{y:.2f}%<extra></extra>'
        ),
        row=3, col=1
    )
    
    # 添加资金构成图（股票市值 + 现金，合计）
    # 闲置现金在左侧Y轴，股票市值在右侧Y轴，合计在右侧Y轴
    if 'stock_market_value' in capital_curve_copy.columns and 'cash' in capital_curve_copy.columns:
        stock_value = capital_curve_copy['stock_market_value'].fillna(0)
        cash_value = capital_curve_copy['cash'].fillna(0)
        total_value = stock_value + cash_value
    elif 'stock_ratio' in capital_curve_copy.columns:
        stock_ratio = capital_curve_copy['stock_ratio'].fillna(0)
        stock_value = capital_curve_copy['capital'] * stock_ratio
        cash_value = capital_curve_copy['capital'] * (1 - stock_ratio)
        total_value = capital_curve_copy['capital']
    else:
        stock_value = capital_curve_copy['capital'].copy()
        cash_value = pd.Series([0] * len(capital_curve_copy), index=capital_curve_copy.index)
        total_value = capital_curve_copy['capital']
    
    # 闲置现金（左侧Y轴，折线）
    fig.add_trace(
        go.Scatter(
            x=capital_curve_copy['date'],
            y=cash_value,
            mode='lines',
            name='闲置现金',
            line=dict(color='#2ca02c', width=1.5),
            hovertemplate='日期: %{x}<br>闲置现金: %{y:,.0f}<extra></extra>'
        ),
        row=4, col=1,
        secondary_y=False
    )
    # 股票市值（右侧Y轴，柱状）
    fig.add_trace(
        go.Bar(
            x=capital_curve_copy['date'],
            y=stock_value,
            name='股票市值',
            marker=dict(color='#1f77b4', opacity=0.7),
            hovertemplate='日期: %{x}<br>股票市值: %{y:,.0f}<extra></extra>'
        ),
        row=4, col=1,
        secondary_y=True
    )
    # 账户净值（右侧Y轴，折线）
    fig.add_trace(
        go.Scatter(
            x=capital_curve_copy['date'],
            y=total_value,
            mode='lines',
            name='账户净值',
            line=dict(color='#d62728', width=1.5),
            hovertemplate='日期: %{x}<br>账户净值: %{y:,.0f}<extra></extra>'
        ),
        row=4, col=1,
        secondary_y=True
    )


    # 更新布局
    fig.update_layout(
        title=dict(
            text='策略资金曲线分析',
            font=dict(family='SimHei, Microsoft YaHei, Arial Unicode MS, sans-serif', size=18)
        ),
        height=1400,
        showlegend=True,
        hovermode='x unified',  # 使用x unified模式，显示所有子图在同一X轴位置的Y轴值
        font=dict(
            family='SimHei, Microsoft YaHei, Arial Unicode MS, sans-serif'
        ),
        margin=dict(l=60, r=60, t=60, b=60)
    )

    # 更新x轴
    fig.update_xaxes(
        title_text="日期",
        row=4, col=1,
        title_font=dict(family='SimHei, Microsoft YaHei, Arial Unicode MS, sans-serif', size=14),
        tickfont=dict(family='SimHei, Microsoft YaHei, Arial Unicode MS, sans-serif', size=10)
    )
    
    # 更新y轴
    fig.update_yaxes(
        title_text="净值", 
        row=1, col=1,
        title_font=dict(family='SimHei, Microsoft YaHei, Arial Unicode MS, sans-serif', size=12),
        tickfont=dict(family='SimHei, Microsoft YaHei, Arial Unicode MS, sans-serif', size=10)
    )
    fig.update_yaxes(
        title_text="回撤(%)", 
        row=1, col=1,
        secondary_y=True,
        title_font=dict(family='SimHei, Microsoft YaHei, Arial Unicode MS, sans-serif', size=12),
        tickfont=dict(family='SimHei, Microsoft YaHei, Arial Unicode MS, sans-serif', size=10)
    )
    fig.update_yaxes(
        title_text="持仓数量", 
        row=2, col=1,
        title_font=dict(family='SimHei, Microsoft YaHei, Arial Unicode MS, sans-serif', size=12),
        tickfont=dict(family='SimHei, Microsoft YaHei, Arial Unicode MS, sans-serif', size=10),
        dtick=1
    )
    fig.update_yaxes(
        title_text="收益率(%)", 
        row=3, col=1,
        title_font=dict(family='SimHei, Microsoft YaHei, Arial Unicode MS, sans-serif', size=12),
        tickfont=dict(family='SimHei, Microsoft YaHei, Arial Unicode MS, sans-serif', size=10)
    )
    fig.update_yaxes(
        title_text="闲置现金(左)",
        row=4, col=1,
        secondary_y=False,
        title_font=dict(family='SimHei, Microsoft YaHei, Arial Unicode MS, sans-serif', size=12),
        tickfont=dict(family='SimHei, Microsoft YaHei, Arial Unicode MS, sans-serif', size=10)
    )
    fig.update_yaxes(
        title_text="股票/净值(右)",
        row=4, col=1,
        secondary_y=True,
        title_font=dict(family='SimHei, Microsoft YaHei, Arial Unicode MS, sans-serif', size=12),
        tickfont=dict(family='SimHei, Microsoft YaHei, Arial Unicode MS, sans-serif', size=10)
    )

    # 更新子图标题字体
    for annotation in fig['layout']['annotations']:
        annotation['font'] = dict(family='SimHei, Microsoft YaHei, Arial Unicode MS, sans-serif', size=14)
    
    # 确保输出目录存在
    output_dir = config.output_path if hasattr(config, 'output_path') else 'data/回测结果'
    os.makedirs(output_dir, exist_ok=True)
    
    # 生成HTML文件
    chart_path = os.path.join(output_dir, 'capital_curve.html')
    
    # 使用plotly的HTML生成
    fig.write_html(
        chart_path,
        include_plotlyjs=True,
        full_html=True,
        config={
            'displayModeBar': True,
            'scrollZoom': False,  # 禁用鼠标滑轮缩放
            'responsive': True,
            'modeBarButtonsToAdd': ['zoom2d', 'pan2d', 'select2d', 'lasso2d', 'zoomIn2d', 'zoomOut2d', 'autoScale2d', 'resetScale2d']
        }
    )
    
    # 读取生成的HTML并添加字体样式
    with open(chart_path, 'rb') as f:
        html_bytes = f.read()
    
    # 尝试用UTF-8解码，如果失败则用GBK
    try:
        html_content = html_bytes.decode('utf-8')
    except UnicodeDecodeError:
        html_content = html_bytes.decode('gbk', errors='replace')
    
    # 添加字体样式和UTF-8编码声明
    font_style = """
    <style>
        body { font-family: 'SimHei', 'Microsoft YaHei', 'Arial Unicode MS', sans-serif !important; }
        .plotly-graph-div { font-family: 'SimHei', 'Microsoft YaHei', 'Arial Unicode MS', sans-serif !important; }
        .plotly .main-svg { font-family: 'SimHei', 'Microsoft YaHei', 'Arial Unicode MS', sans-serif !important; }
        .plotly text { font-family: 'SimHei', 'Microsoft YaHei', 'Arial Unicode MS', sans-serif !important; }
        .gtitle, .xtitle, .ytitle { font-family: 'SimHei', 'Microsoft YaHei', 'Arial Unicode MS', sans-serif !important; }
        .legendtext { font-family: 'SimHei', 'Microsoft YaHei', 'Arial Unicode MS', sans-serif !important; }
        .hovertext { font-family: 'SimHei', 'Microsoft YaHei', 'Arial Unicode MS', sans-serif !important; }
        .hoverlayer text { font-family: 'SimHei', 'Microsoft YaHei', 'Arial Unicode MS', sans-serif !important; }
    </style>
    <meta charset="utf-8" />
    """
    
    # 在<head>后插入样式和编码声明
    html_content = html_content.replace('<head>', '<head>' + font_style)
    
    # 覆盖写入，使用UTF-8编码
    with open(chart_path, 'w', encoding='utf-8') as f:
        f.write(html_content)
    
    print(f"✅ 资金曲线图已保存至: {chart_path}")
    return chart_path


def save_backtest_results_to_excel(evaluation_results, config, holdings_df=None):
    """
    将回测结果保存到Excel文件中
    
    Parameters:
    evaluation_results (dict): 评估结果字典
    config (module): 配置模块
    holdings_df (pd.DataFrame): 持仓数据（可选）
    
    Returns:
    str: Excel文件路径
    """
    # Excel文件路径
    excel_path = r'D:\TraeCode\基金轮动\data\回测结果\回测结果汇总.xlsx'
    
    # 获取当前时间
    current_time = datetime.now().strftime('%Y-%m-%d %H:%M:%S')
    
    # 提取评估结果
    eval_result = evaluation_results['evaluation']
    
    # 准备保存的数据
    result_data = {
        '运行时间': current_time,
        '回测名称': getattr(config, 'backtest_name', '未命名'),
        '开始日期': getattr(config, 'start_date', ''),
        '结束日期': getattr(config, 'end_date', ''),
        '初始资金': getattr(config, 'initial_usdt', 0),
        '持仓周期': getattr(config, 'holding_period', 0),
        '最大持仓数': getattr(config, 'max_holding_count', 0),
        '资金重新分配': getattr(config, 'reallocate_funds', False),
        '前置过滤因子': str(getattr(config, 'pre_filter_factors', [])),
        '筛选因子': str(getattr(config, 'screening_factors', [])),
        '后置过滤因子': str(getattr(config, 'post_filter_factors', [])),
        '累计净值': eval_result['cumulative_net_value'],
        '年化收益率(%)': eval_result['annual_return'],
        '最大回撤(%)': eval_result['max_drawdown'],
        '最大回撤开始时间': eval_result['max_drawdown_start'],
        '最大回撤结束时间': eval_result['max_drawdown_end'],
        '年化收益/回撤比': eval_result['annual_return']/abs(eval_result['max_drawdown']) if eval_result['max_drawdown'] != 0 else None,
        '夏普比率': eval_result.get('sharpe_ratio', 0),
        '盈利周期数': eval_result['winning_periods'],
        '亏损周期数': eval_result['losing_periods'],
        '胜率(%)': eval_result['win_rate'],
        '每周期平均收益(%)': eval_result['avg_return'],
        '盈亏收益比': eval_result['profit_loss_ratio'],
        '单周期最大盈利(%)': eval_result['max_profit'],
        '单周期最大亏损(%)': eval_result['max_loss'],
        '收益率标准差(%)': eval_result['std_dev'],
    }
    
    # 如果有持仓数据，添加调仓次数
    if holdings_df is not None and not holdings_df.empty:
        # 计算调仓次数（非空持仓记录数）
        non_empty_holdings = holdings_df[holdings_df['fund_code'] != '']
        result_data['调仓次数'] = len(non_empty_holdings)
    else:
        result_data['调仓次数'] = 0
    
    # 转换为DataFrame
    result_df = pd.DataFrame([result_data])
    
    # 检查文件是否存在
    if os.path.exists(excel_path):
        # 读取现有数据
        try:
            existing_df = pd.read_excel(excel_path)
            # 追加新数据
            combined_df = pd.concat([existing_df, result_df], ignore_index=True)
        except Exception as e:
            print(f"❌ 读取现有Excel文件失败: {e}，将创建新文件")
            combined_df = result_df
    else:
        # 创建新文件
        combined_df = result_df
    
    # 保存到Excel
    try:
        combined_df.to_excel(excel_path, index=False, engine='openpyxl')
        print(f"✅ 回测结果已保存到: {excel_path}")
        return excel_path
    except Exception as e:
        print(f"❌ 保存Excel文件失败: {e}")
        return None


def plot_capital_curve_static(capital_curve, config):
    """
    使用matplotlib绘制静态资金曲线图（备用方案）
    
    Parameters:
    capital_curve (pd.DataFrame): 资金曲线数据
    config (module): 配置信息模块
    
    Returns:
    str: 生成的图片文件路径
    """
    if capital_curve.empty:
        print("❌ 没有数据可以绘制")
        return ""
    
    # 创建图形
    fig, (ax1, ax2, ax3) = plt.subplots(3, 1, figsize=(12, 14), gridspec_kw={'height_ratios': [3, 2, 3]})
    
    # 绘制资金曲线
    ax1.plot(capital_curve['date'], capital_curve['capital'], linewidth=2, label='策略收益')
    
    # 绘制基准（如果有）
    if hasattr(config, 'benchmark_data') and config.benchmark_data is not None and not config.benchmark_data.empty:
        benchmark = config.benchmark_data
        # 标准化基准数据，使其起始值为1
        benchmark_normalized = benchmark['close'] / benchmark['close'].iloc[0]
        ax1.plot(benchmark['date'], benchmark_normalized, linewidth=2, label='基准指数')
    
    # 设置标题和标签
    ax1.set_title('资金曲线', fontsize=16, fontfamily='SimHei')
    ax1.set_ylabel('净值', fontsize=12, fontfamily='SimHei')
    ax1.grid(True, alpha=0.3)
    ax1.legend(prop={'family': 'SimHei'})
    
    # 绘制持仓基金数量（使用模拟数据）
    holdings_count = [5] * len(capital_curve)
    ax2.plot(capital_curve['date'], holdings_count, linewidth=2, marker='o', markersize=4, label='持仓数量')
    ax2.set_title('持仓基金数量', fontsize=14, fontfamily='SimHei')
    ax2.set_ylabel('数量', fontsize=12, fontfamily='SimHei')
    ax2.grid(True, alpha=0.3)
    ax2.legend(prop={'family': 'SimHei'})
    
    # 绘制日收益率
    daily_returns = capital_curve['return'] * 100
    colors = ['#d62728' if x < 0 else '#2ca02c' for x in daily_returns]
    ax3.bar(capital_curve['date'], daily_returns, color=colors, linewidth=2)
    ax3.set_title('日收益率', fontsize=14, fontfamily='SimHei')
    ax3.set_ylabel('收益率(%)', fontsize=12, fontfamily='SimHei')
    ax3.set_xlabel('日期', fontsize=12, fontfamily='SimHei')
    ax3.grid(True, alpha=0.5)
    ax3.axhline(y=0, color='black', linestyle='-', linewidth=0.5)
    
    # 自动调整日期格式
    fig.autofmt_xdate()
    
    # 确保输出目录存在
    output_dir = config.output_path if hasattr(config, 'output_path') else 'data/回测结果'
    os.makedirs(output_dir, exist_ok=True)
    
    # 保存图片
    chart_path = os.path.join(output_dir, f'capital_curve.png')
    plt.savefig(chart_path, dpi=300, bbox_inches='tight')
    plt.close()
    
    print(f"✅ 资金曲线图已保存至: {chart_path}")
    return chart_path











