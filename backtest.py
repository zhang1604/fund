"""
回测主程序
"""

import warnings
import os
import argparse
import logging
import sys
from pathlib import Path
from datetime import datetime
import webbrowser

import pandas as pd
import openpyxl
from tqdm import tqdm

import config
from program.step1_prepare_data import prepare_data
from program.step2_calculate_factors import calc_factors
from program.step3_select_fund import select_funds
from program.step4_simulate_performance import evaluate_strategy_detailed, save_backtest_results_to_excel
from program.utils.wechat_notifier import WeChatNotifier

# 修复 P0-03 / P2-3: 跨平台目录准备。
# 仅创建回测自身输出目录，与 config.output_path / plotly_chart / report_excel 一致。
# tool1/2/3/4 的输出目录（参数搜索结果/参数调优结果/因子分析结果）由各工具自行 mkdir，
# 不再在此预创建空英文目录，避免与实际写入路径不一致造成误导。
BASE_DIR = Path(__file__).parent.resolve()
DATA_DIR = BASE_DIR / 'data'
_output = getattr(config, 'output_path', 'data/回测结果')
_output_p = Path(_output)
OUTPUT_DIR = _output_p if _output_p.is_absolute() else (BASE_DIR / _output)
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

# 修复 P2-03: 提供 logger, 默认仅打 INFO; --verbose 切换为 DEBUG
logger = logging.getLogger('fund_rotation.backtest')
if not logger.handlers:
    handler = logging.StreamHandler()
    handler.setFormatter(logging.Formatter('[%(levelname)s] %(message)s'))
    logger.addHandler(handler)
logger.setLevel(logging.INFO)


def _vprint(verbose: bool, *args, **kwargs) -> None:
    """verbose=True 时打印到 stdout; 否则仅写 debug 日志."""
    if verbose:
        print(*args, **kwargs)
    else:
        logger.debug(' '.join(str(a) for a in args))


def run_backtest(verbose: bool = False, open_html: bool = True) -> int:
    """
    修复 P2-03: 把 backtest 主流程抽成函数, 支持 verbose 控制.

    Parameters
    ----------
    verbose : 是否打印全部诊断信息 (默认 False, 仅打印关键 KPI)
    open_html : 回测完成后是否自动打开 HTML 报告
    """
    print('回测系统启动中，稍等...')

    webhook_url = config.notification_config.get('webhook_url', '')
    notifier = WeChatNotifier(webhook_url)

    # 1. 数据准备
    _vprint(verbose, '\n[1/4] 数据准备...')
    fund_data = prepare_data(config)
    _vprint(verbose, f'  - 基金数: {len(fund_data) if fund_data else 0}')

    # 2. 因子计算
    _vprint(verbose, '\n[2/4] 因子计算...')
    fund_data = calc_factors(config, fund_data=fund_data)
    if not fund_data:
        print("\n❌ calc_factors 返回空数据，请检查因子配置或数据源")
        return 1

    # 3. 选基 + 资金曲线
    _vprint(verbose, '\n[3/4] 选基与资金曲线...')
    selection_results = select_funds(config, notifier=notifier, fund_data=fund_data)
    if not (selection_results and "capital_growth" in selection_results and selection_results["capital_growth"] is not None):
        print("\n❌ 未能获取资金曲线数据，无法进行策略评价")
        return 1

    capital_growth = selection_results["capital_growth"]
    holdings_df = selection_results.get("holdings", None)
    benchmark_data1 = selection_results.get("benchmark_data1", None)
    benchmark_data2 = selection_results.get("benchmark_data2", None)

    if verbose:
        print(f"  - capital_growth: shape={getattr(capital_growth, 'shape', 'N/A')}")
        if holdings_df is not None:
            print(f"  - holdings_df:    shape={holdings_df.shape}")

    # 4. 评估
    _vprint(verbose, '\n[4/4] 评估与报表...')
    performance_results = {'capital_curve': capital_growth}
    evaluation_results = evaluate_strategy_detailed(
        performance_results['capital_curve'], holdings_df, config,
        benchmark_data1, benchmark_data2,
    )

    # ============ 关键 KPI (始终打印) ============
    eval_result = evaluation_results['evaluation']
    print("\n策略评价================")
    print(f"累积净值                  {eval_result['cumulative_net_value']:.2f}")
    print(f"年化收益                  {eval_result['annual_return']:.2f}%")
    print(f"最大回撤                  {eval_result['max_drawdown']:.2f}%")
    if eval_result['max_drawdown'] != 0:
        print(f"年化收益/回撤比            {eval_result['annual_return']/abs(eval_result['max_drawdown']):.2f}")
    else:
        print("年化收益/回撤比            N/A")
    print(f"夏普比率                  {eval_result.get('sharpe_ratio', 0):.2f}")
    print(f"胜率                      {eval_result['win_rate']:.2f}%")
    print(f"盈亏收益比                {eval_result['profit_loss_ratio']:.2f}")
    print(f"图表已保存至              {evaluation_results['chart_path']}")

    # 详细诊断 (仅 verbose)
    if verbose:
        monthly_returns = evaluation_results['monthly_returns']
        print("\n分月收益率================")
        for _, row in monthly_returns.tail(10).iterrows():
            print(f"  {row['date']}          {row['monthly_return']*100:.2f}%")
        print(f"最大回撤区间              {eval_result['max_drawdown_start']} ~ {eval_result['max_drawdown_end']}")
        print(f"盈利周期数                {eval_result['winning_periods']}")
        print(f"亏损周期数                {eval_result['losing_periods']}")
        print(f"每周期平均收益            {eval_result['avg_return']:.2f}%")
        print(f"单周期最大盈利            {eval_result['max_profit']:.2f}%")
        print(f"单周期最大亏损            {eval_result['max_loss']:.2f}%")
        print(f"收益率标准差              {eval_result['std_dev']:.2f}%")

    # 保存 Excel
    print("\n[4.5] 保存回测结果到 Excel...")
    excel_path = save_backtest_results_to_excel(evaluation_results, config, holdings_df)
    print(f"  - {excel_path}")

    # 自动打开 HTML
    if open_html:
        html_path = evaluation_results.get('chart_path', None)
        if html_path and os.path.exists(html_path):
            abs_html_path = os.path.abspath(html_path)
            print(f"\n[4.6] 打开 HTML 报告: {abs_html_path}")
            try:
                webbrowser.open(f'file:///{abs_html_path}')
            except Exception as e:
                logger.warning('打开 HTML 失败: %s', e)
        else:
            print("\n[4.6] 未找到 HTML 文件路径, 跳过")

    # 5. 通知
    print("\n[5/5] 发送企业微信通知...")
    last_rebalance_date = selection_results.get('last_rebalance_date', None)
    last_rebalance_info = selection_results.get('last_rebalance_info', None)
    notifier.send_backtest_notification(
        evaluation_results, holdings_df, config, capital_growth,
        last_rebalance_date, last_rebalance_info, fund_data=fund_data,
    )

    return 0


if __name__ == '__main__':
    # 修复 P2-03: 支持 --verbose / --no-open 命令行开关
    parser = argparse.ArgumentParser(description='基金轮动回测')
    parser.add_argument('--verbose', '-v', action='store_true', help='打印全部诊断信息')
    parser.add_argument('--no-open', action='store_true', help='回测完成后不自动打开 HTML')
    args = parser.parse_args()
    if args.verbose:
        logger.setLevel(logging.DEBUG)
    sys.exit(run_backtest(verbose=args.verbose, open_html=not args.no_open))