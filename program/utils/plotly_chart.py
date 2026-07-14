# -*- coding: utf-8 -*-
"""回测结果可视化模块（matplotlib 图表）

绘制资金曲线、持仓分布、收益分布等图表，
供 step3_select_fund 与各 tool 的结果展示调用。
"""

import pandas as pd
import matplotlib.pyplot as plt
import os

# 设置中文字体
plt.rcParams['font.sans-serif'] = ['SimHei', 'Arial Unicode MS', 'DejaVu Sans']
plt.rcParams['axes.unicode_minus'] = False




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
        # m28 修复: 基准归一化前检查首值是否为 0，避免除零产生 inf
        first_close_1 = benchmark_data1['close'].iloc[0]
        if first_close_1 != 0 and not pd.isna(first_close_1):
            benchmark_normalized = benchmark_data1['close'] / first_close_1
        else:
            benchmark_normalized = benchmark_data1['close'] * 1.0  # 不归一化，原值展示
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
        # m28 修复: 基准2 归一化同样检查首值
        first_close_2 = benchmark_data2['close'].iloc[0]
        if first_close_2 != 0 and not pd.isna(first_close_2):
            benchmark2_normalized = benchmark_data2['close'] / first_close_2
        else:
            benchmark2_normalized = benchmark_data2['close'] * 1.0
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
        # m28 修复: 终点标注同样检查首值
        first_close_1b = benchmark_data1['close'].iloc[0]
        if first_close_1b != 0 and not pd.isna(first_close_1b):
            benchmark_normalized = benchmark_data1['close'] / first_close_1b
        else:
            benchmark_normalized = benchmark_data1['close'] * 1.0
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
    # MC-2 修复: 与 line 88 保持一致，使用 capital_curve_copy + fillna(0)
    # 原 bug: L245 用 capital_curve（非 copy）+ 无 fillna，与 L88 数据源不一致，
    # 且 NaN 值会导致 plotly 渲染异常或 colors 列表长度不匹配
    daily_returns = capital_curve_copy['daily_return'].fillna(0) * 100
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
        # m28 修复: 检查首值是否为 0，避免除零
        first_close_b = benchmark['close'].iloc[0]
        if first_close_b != 0 and not pd.isna(first_close_b):
            benchmark_normalized = benchmark['close'] / first_close_b
        else:
            benchmark_normalized = benchmark['close'] * 1.0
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
    chart_path = os.path.join(output_dir, 'capital_curve.png')
    plt.savefig(chart_path, dpi=300, bbox_inches='tight')
    plt.close()
    
    print(f"✅ 资金曲线图已保存至: {chart_path}")
    return chart_path











