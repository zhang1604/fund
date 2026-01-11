"""
回测主程序
"""

import warnings
import os
import pandas as pd
from tqdm import tqdm
from datetime import datetime
import openpyxl
import schedule
import time

# 创建必要的目录
os.makedirs(r'D:\TraeCode\基金轮动\data\回测结果', exist_ok=True)
os.makedirs(r'D:\TraeCode\基金轮动\data\参数搜索结果', exist_ok=True)
os.makedirs(r'D:\TraeCode\基金轮动\data\参数调优结果', exist_ok=True)
os.makedirs(r'D:\TraeCode\基金轮动\data\logs', exist_ok=True)

# 导入回测结果路径、配置模型、日志记录器
import config
import os
import pandas as pd
# 导入数据准备、因子计算、选币模块、回测模块的主要函数
from program.step1_prepare_data import prepare_data
from program.step2_calculate_factors import calc_factors
from program.step3_select_fund import select_funds
from program.step4_simulate_performance import evaluate_strategy_detailed
from program.utils.wechat_notifier import WeChatNotifier
from program.utils.get_fund_in_data import main as get_fund_in_data_main

def run_backtest():
    """
    运行回测主程序
    """
    try:
        print('=' * 60)
        print(f"基金轮动系统 - 开始运行")
        print(f"开始时间: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")
        print('=' * 60)
        print('')
        
        # 回测主程序逻辑
        print('回测系统启动中，稍等...')
        
        # 初始化企业微信通知器
        webhook_url = config.notification_config.get('webhook_url', '')
        notifier = WeChatNotifier(webhook_url)

        # ====================================================================================================
        # 1. 数据准备
        # ====================================================================================================
        # 检查是否存在缓存的市场数据HDF文件
        get_fund_in_data_main()
        fund_data = prepare_data(config)

        # ====================================================================================================
        # 2. 因子计算
        # ====================================================================================================
        # 检查是否存在缓存的带因子数据HDF文件
        fund_data_with_factors = calc_factors(config)

        # ====================================================================================================
        # 3. 选基金并计算资金曲线
        # ====================================================================================================
        # 使用计算得到的因子来选基金，并计算资金曲线
        print("\n开始调用select_funds函数...")
        selection_results = select_funds(config, notifier=notifier)
        print(f"select_funds函数返回结果类型: {type(selection_results)}")
        print(f"selection_results keys: {selection_results.keys() if isinstance(selection_results, dict) else 'N/A'}")
        
        # 检查是否成功获取资金曲线
        if selection_results and "capital_growth" in selection_results and selection_results["capital_growth"] is not None:
            capital_growth = selection_results["capital_growth"]
            holdings_df = selection_results.get("holdings", None)
            benchmark_data1 = selection_results.get("benchmark_data1", None)
            benchmark_data2 = selection_results.get("benchmark_data2", None)
            
            print(f"\n成功获取资金曲线数据")
            print(f"capital_growth type: {type(capital_growth)}")
            print(f"capital_growth is None: {capital_growth is None}")
            if capital_growth is not None and hasattr(capital_growth, 'shape'):
                print(f"capital_growth shape: {capital_growth.shape}")
                print(f"capital_growth columns: {capital_growth.columns.tolist()}")
            print(f"holdings_df is None: {holdings_df is None}")
            if holdings_df is not None:
                print(f"holdings_df shape: {holdings_df.shape}")
                print(f"holdings_df columns: {holdings_df.columns.tolist()}")
                print(f"holdings_df head:\n{holdings_df.head(10)}")
                # 检查非空持仓记录
                non_empty_holdings = holdings_df[holdings_df['fund_code'] != '']
                print(f"非空持仓记录数: {len(non_empty_holdings)}")
                if not non_empty_holdings.empty:
                    print(f"非空持仓前10行:\n{non_empty_holdings.head(10)}")
            
            # ====================================================================================================
            # 4. 基于资金曲线评估策略表现
            # ====================================================================================================
            # 根据资金曲线评估策略表现
            performance_results = {'capital_curve': capital_growth}

            # 评估策略表现
            evaluation_results = evaluate_strategy_detailed(performance_results['capital_curve'], holdings_df, config, benchmark_data1, benchmark_data2)
            
            # 输出评估结果
            eval_result = evaluation_results['evaluation']
            print("\n策略评价================")
            print(f"累积净值                           {eval_result['cumulative_net_value']:.2f}")
            print(f"年化收益                        {eval_result['annual_return']:.2f}%")
            print(f"最大回撤                        {eval_result['max_drawdown']:.2f}%")
            print(f"最大回撤开始时间    {eval_result['max_drawdown_start']}")
            print(f"最大回撤结束时间    {eval_result['max_drawdown_end']}")
            print(f"年化收益/回撤比                   {eval_result['annual_return']/abs(eval_result['max_drawdown']):.2f}" if eval_result['max_drawdown'] != 0 else "年化收益/回撤比                   N/A")
            print(f"夏普比率                          {eval_result.get('sharpe_ratio', 0):.2f}")
            print(f"盈利周期数                        {eval_result['winning_periods']}")
            print(f"亏损周期数                        {eval_result['losing_periods']}")
            print(f"胜率                             {eval_result['win_rate']:.2f}%")
            print(f"每周期平均收益                   {eval_result['avg_return']:.2f}%")
            print(f"盈亏收益比                         {eval_result['profit_loss_ratio']:.2f}")
            print(f"单周期最大盈利                    {eval_result['max_profit']:.2f}%")
            print(f"单周期最大亏损                     {eval_result['max_loss']:.2f}%")
            print(f"收益率标准差                      {eval_result['std_dev']:.2f}%")
            
            # 输出每月收益率
            monthly_returns = evaluation_results['monthly_returns']
            print("\n分月收益率================")
            for _, row in monthly_returns.tail(10).iterrows():  # 显示最近10个月
                print(f"{row['date']}          {row['monthly_return']*100:.2f}%")
            
            print(f"\n资金曲线图已保存至: {evaluation_results['chart_path']}")
            
            # ====================================================================================================
            # 4.5. 保存回测结果到Excel
            # ====================================================================================================
            
            # ====================================================================================================
            # 5. 发送企业微信通知
            # ====================================================================================================
            print("\n开始发送企业微信通知...")
            # 传递 capital_curve 和 last_rebalance_date 给 send_backtest_notification 方法
            last_rebalance_date = selection_results.get('last_rebalance_date', None)
            notifier.send_backtest_notification(evaluation_results, holdings_df, config, capital_growth, last_rebalance_date)
            print("企业微信通知发送完成")
            
        else:
            print("\n策略评价================")
            print("未能获取资金曲线数据，无法进行策略评价")
            print("请检查数据准备和因子计算步骤是否正常完成")
            
        print('')
        print('=' * 60)
        print(f"基金轮动系统 - 运行结束")
        print(f"结束时间: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")
        print('=' * 60)
        
    except Exception as e:
        print(f"\n运行过程中发生错误: {str(e)}")
        import traceback
        traceback.print_exc()

def schedule_task():
    """
    定时任务函数，每天8:20运行回测
    """
    print("\n" + "=" * 60)
    print("基金轮动系统 - 定时任务开始运行")
    print(f"当前时间: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")
    print("=" * 60)
    print("定时任务配置:")
    print("- 执行时间: 每天 08:20")
    print("- 执行函数: run_backtest()")
    print("- 程序将持续运行，按 Ctrl+C 停止")
    print("=" * 60)
    
    # 设置每天8:20运行回测
    schedule.every().monday.at("08:20").do(run_backtest)
    schedule.every().tuesday.at("08:20").do(run_backtest)
    schedule.every().wednesday.at("08:20").do(run_backtest)
    schedule.every().thursday.at("08:20").do(run_backtest)
    schedule.every().friday.at("08:20").do(run_backtest)
    # 立即运行一次，测试程序
    
    print("\n立即运行一次回测程序，测试功能...")
    run_backtest()
    
    # 运行定时任务循环
    try:
        while True:
            schedule.run_pending()
            time.sleep(60)  # 每分钟检查一次
    except KeyboardInterrupt:
        print("\n" + "=" * 60)
        print("基金轮动系统 - 定时任务已停止")
        print("=" * 60)
    except Exception as e:
        print(f"\n定时任务发生错误: {str(e)}")


# ====================================================================================================
# ** 脚本运行前配置 **
# 设定一些配置，并处理初始问题，确保回测主程序正常运行
# ====================================================================================================
warnings.filterwarnings('ignore')  # 忽略不必要的警告，保持输出界面简洁

# 设置 pandas 的显示选项，使较大数据框在控制台中更易阅读
pd.set_option('expand_frame_repr', False)  # 避免列太多时换行
pd.set_option('display.unicode.ambiguous_as_wide', True)  # 改善命令行输出时的列对齐
pd.set_option('display.unicode.east_asian_width', True)

if __name__ == '__main__':
    """
    ** 回测主程序 **
    脚本主要流程包括以下步骤：
    0. 初始准备
    1. 准备回测所需数据。
    2. 计算选币因子（指标）。
    3. 根据因子结果选币。
    4. 基于选币结果模拟投资组合表现。
    5. 发送企业微信通知
    
    现在添加了定时功能，每天8:20自动运行
    """
    
    # 启动定时任务
    schedule_task()