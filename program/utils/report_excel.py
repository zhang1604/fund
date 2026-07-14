# -*- coding: utf-8 -*-
"""回测结果 Excel 报表生成模块

将回测的资金曲线、持仓记录、收益统计导出为 Excel 文件，
供 step3_select_fund 与各 tool 的结果输出调用。
"""

import pandas as pd
import matplotlib.pyplot as plt
import os
from datetime import datetime

# 设置中文字体
plt.rcParams['font.sans-serif'] = ['SimHei', 'Arial Unicode MS', 'DejaVu Sans']
plt.rcParams['axes.unicode_minus'] = False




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
    # 修复 P0-03: 改为基于 __file__ 的相对路径, 兼容 Windows/Linux/macOS
    # 修复 P2-3: 改用 config.output_path，与 plotly_chart 图表输出同目录（回测结果），
    # 不再硬编码 backtest_results，避免 Excel 与图表分散到两个目录。
    from pathlib import Path as _Path
    _output = getattr(config, 'output_path', 'data/回测结果')
    _p = _Path(_output)
    _BASE = _p if _p.is_absolute() else _Path(__file__).resolve().parent.parent.parent / _output
    _BASE.mkdir(parents=True, exist_ok=True)
    excel_path = str(_BASE / 'backtest_summary.xlsx')
    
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


