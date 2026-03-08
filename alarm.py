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
import importlib
import sys
import glob
import importlib.util

# 创建必要的目录
os.makedirs(r'D:\TraeCode\基金轮动\data\回测结果', exist_ok=True)
os.makedirs(r'D:\TraeCode\基金轮动\data\参数搜索结果', exist_ok=True)
os.makedirs(r'D:\TraeCode\基金轮动\data\参数调优结果', exist_ok=True)
os.makedirs(r'D:\TraeCode\基金轮动\data\logs', exist_ok=True)

# 配置文件列表
CONFIG_FILES = [
    # 'config',  # 默认配置文件
    'strategy.config_ADX_RSI_ATR',
    # 'strategy.config_Vr_CciBiasRatioStd_Ema7Slope',
    'strategy.ER_BearishCompositeSingle_MAAMT',
]

# 获取所有配置文件
def get_all_config_files():
    """获取所有配置文件路径"""
    config_files = []
    
    # 不添加默认配置文件，只使用strategy目录下的配置文件
    # 添加strategy目录下的配置文件
    strategy_dir = os.path.join(os.path.dirname(__file__), 'strategy')
    if os.path.exists(strategy_dir):
        for file_path in glob.glob(os.path.join(strategy_dir, 'config_*.py')):
            # 获取模块名（不包含.py扩展名）
            module_name = os.path.basename(file_path)[:-3]
            config_files.append((module_name, file_path))
    
    return config_files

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

def run_backtest(config_module=None, config_name=None, preloaded_data=None):
    """
    运行回测主程序
    Args:
        config_module: 配置模块对象，如果为None则使用默认的config模块
        config_name: 配置名称，用于标识不同的配置
        preloaded_data: 预加载的数据，如果提供则跳过数据准备步骤
    """
    # 使用提供的配置模块或默认的config模块
    current_config = config_module if config_module is not None else config
    current_config_name = config_name if config_name is not None else "默认配置"
    try:
        print('=' * 60)
        print(f"基金轮动系统 - 开始运行 ({current_config_name})")
        print(f"开始时间: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")
        print('=' * 60)
        print('')
        
        # 回测主程序逻辑
        print('回测系统启动中，稍等...')
        
        # 初始化企业微信通知器
        webhook_url = current_config.notification_config.get('webhook_url', '')
        notifier = WeChatNotifier(webhook_url)

        # ====================================================================================================
        # 1. 数据准备
        # ====================================================================================================
        # 检查是否存在预加载的数据，如果没有则获取数据
        if preloaded_data is not None:
            print("使用预加载的数据，跳过数据准备步骤")
            fund_data = preloaded_data
        else:
            # 检查是否存在缓存的市场数据HDF文件
            get_fund_in_data_main()
            fund_data = prepare_data(current_config)

        # ====================================================================================================
        # 2. 因子计算
        # ====================================================================================================
        # 检查是否存在缓存的带因子数据HDF文件
        fund_data_with_factors = calc_factors(current_config)

        # ====================================================================================================
        # 3. 选基金并计算资金曲线
        # ====================================================================================================
        # 使用计算得到的因子来选基金，并计算资金曲线
        print("\n开始调用select_funds函数...")
        selection_results = select_funds(current_config, notifier=notifier)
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
            evaluation_results = evaluate_strategy_detailed(performance_results['capital_curve'], holdings_df, current_config, benchmark_data1, benchmark_data2)
            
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
            notifier.send_backtest_notification(evaluation_results, holdings_df, current_config, capital_growth, last_rebalance_date)
            print("企业微信通知发送完成")
            
        else:
            print("\n策略评价================")
            print("未能获取资金曲线数据，无法进行策略评价")
            print("请检查数据准备和因子计算步骤是否正常完成")
            
        print('')
        print('=' * 60)
        print(f"基金轮动系统 - 运行结束 ({current_config_name})")
        print(f"结束时间: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")
        print('=' * 60)
        
        # 返回评估结果，用于多配置汇总
        if selection_results and "capital_growth" in selection_results and selection_results["capital_growth"] is not None:
            return {
                'config_name': current_config_name,
                'evaluation': evaluation_results['evaluation'] if 'evaluation' in evaluation_results else None,
                'monthly_returns': evaluation_results['monthly_returns'] if 'monthly_returns' in evaluation_results else None,
                'chart_path': evaluation_results['chart_path'] if 'chart_path' in evaluation_results else None,
                'holdings': holdings_df,
                'fund_data': fund_data,  # 返回数据供后续配置使用
                'success': True
            }
        else:
            return {
                'config_name': current_config_name,
                'success': False,
                'error': '未能获取资金曲线数据'
            }
        
    except Exception as e:
        print(f"\n运行过程中发生错误: {str(e)}")
        import traceback
        traceback.print_exc()
        return {
            'config_name': current_config_name,
            'success': False,
            'error': str(e)
        }

def load_config_module(config_name, config_path):
    """
    动态加载配置模块
    Args:
        config_name: 配置模块名称
        config_path: 配置文件路径
    Returns:
        配置模块对象
    """
    try:
        # 如果是默认配置文件，直接返回已导入的config模块
        if config_name == 'config':
            return config
        
        # 添加strategy目录到Python路径（如果尚未添加）
        strategy_dir = os.path.dirname(config_path)
        if strategy_dir not in sys.path:
            sys.path.insert(0, strategy_dir)
        
        # 动态导入配置模块
        spec = importlib.util.spec_from_file_location(config_name, config_path)
        module = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(module)
        
        return module
    except Exception as e:
        print(f"加载配置模块 {config_name} 失败: {str(e)}")
        return None

def run_multiple_configs(config_files=None):
    """
    依次运行多个配置的回测
    Args:
        config_files: 配置文件列表，如果为None则使用CONFIG_FILES获取所有配置
    Returns:
        所有配置的运行结果列表
    """
    if config_files is None:
        # 使用CONFIG_FILES变量中的配置
        config_files = []
        for config_name in CONFIG_FILES:
            # 检查是否是strategy目录下的配置
            if config_name.startswith('strategy.'):
                # 获取配置文件名（去掉'strategy.'前缀）
                config_file_name = config_name.replace('strategy.', '')
                # 构建配置文件路径
                config_path = os.path.join(os.path.dirname(__file__), 'strategy', f'{config_file_name}.py')
                if os.path.exists(config_path):
                    config_files.append((config_name, config_path))
            else:
                # 对于默认配置，使用当前目录下的config.py
                config_path = os.path.join(os.path.dirname(__file__), f'{config_name}.py')
                if os.path.exists(config_path):
                    config_files.append((config_name, config_path))
    
    all_results = []
    shared_data = None  # 用于在多个配置之间共享数据
    
    print("=" * 80)
    print(f"开始运行多配置回测，共 {len(config_files)} 个配置")
    print("=" * 80)
    
    for idx, (config_name, config_path) in enumerate(config_files):
        print(f"\n正在加载配置: {config_name}")
        print(f"配置文件路径: {config_path}")
        
        # 加载配置模块
        config_module = load_config_module(config_name, config_path)
        if config_module is None:
            print(f"跳过配置 {config_name}，加载失败")
            all_results.append({
                'config_name': config_name,
                'success': False,
                'error': '配置加载失败'
            })
            continue
        
        # 运行回测
        print(f"开始运行配置 {config_name} 的回测...")
        
        # 第一个配置需要获取数据，后续配置复用数据
        if idx == 0:
            print("这是第一个配置，将获取数据供后续配置复用")
            result = run_backtest(config_module, config_name, preloaded_data=None)
            # 获取数据供后续配置使用
            if result.get('success', False):
                print(f"配置 {config_name} 运行成功，数据将用于后续配置")
                shared_data = result.get('fund_data')
            else:
                print(f"配置 {config_name} 运行失败，不共享数据")
                shared_data = None
        else:
            if shared_data is not None:
                print(f"复用第一个配置的数据")
                result = run_backtest(config_module, config_name, preloaded_data=shared_data)
            else:
                print(f"第一个配置未成功运行，无法复用数据，重新获取数据")
                result = run_backtest(config_module, config_name, preloaded_data=None)
        
        all_results.append(result)
        
        # 打印分隔线
        print("\n" + "=" * 80)
    
    # 汇总所有配置的结果
    print("\n" + "=" * 80)
    print("多配置回测结果汇总")
    print("=" * 80)
    
    successful_results = [r for r in all_results if r.get('success', False)]
    failed_results = [r for r in all_results if not r.get('success', False)]
    
    print(f"总配置数: {len(all_results)}")
    print(f"成功运行: {len(successful_results)}")
    print(f"运行失败: {len(failed_results)}")
    
    if successful_results:
        print("\n成功运行的配置结果:")
        for result in successful_results:
            eval_result = result.get('evaluation', {})
            if eval_result:
                print(f"  {result['config_name']}: "
                      f"累积净值={eval_result.get('cumulative_net_value', 0):.2f}, "
                      f"年化收益={eval_result.get('annual_return', 0):.2f}%, "
                      f"最大回撤={eval_result.get('max_drawdown', 0):.2f}%")
            else:
                print(f"  {result['config_name']}: 运行成功但无评估结果")
    
    if failed_results:
        print("\n运行失败的配置:")
        for result in failed_results:
            print(f"  {result['config_name']}: {result.get('error', '未知错误')}")
    
    # 发送多配置结果汇总通知
    print("\n发送多配置结果汇总通知...")
    try:
        # 使用第一个成功配置的通知器发送汇总通知
        if successful_results:
            # 获取第一个成功配置的通知器
            first_config_name = successful_results[0]['config_name']
            first_config_path = None
            
            # 找到对应的配置文件路径
            for config_name, config_path in config_files:
                if config_name == first_config_name:
                    first_config_path = config_path
                    break
            
            if first_config_path:
                # 加载配置模块获取webhook_url
                config_module = load_config_module(first_config_name, first_config_path)
                if config_module:
                    webhook_url = config_module.notification_config.get('webhook_url', '')
                    notifier = WeChatNotifier(webhook_url)
                    notifier.send_multiple_configs_summary(all_results)
                    print("多配置汇总通知发送完成")
    except Exception as e:
        print(f"发送多配置汇总通知时出错: {str(e)}")
    
    return all_results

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
    print("- 执行函数: run_multiple_configs()")
    print("- 程序将持续运行，按 Ctrl+C 停止")
    print("=" * 60)
    
    # 设置每天8:20运行回测
    schedule.every().monday.at("08:20").do(run_multiple_configs)
    schedule.every().tuesday.at("08:20").do(run_multiple_configs)
    schedule.every().wednesday.at("08:20").do(run_multiple_configs)
    schedule.every().thursday.at("08:20").do(run_multiple_configs)
    schedule.every().friday.at("08:20").do(run_multiple_configs)
    
    # 立即运行一次，测试程序
    print("\n立即运行一次多配置回测程序，测试功能...")
    run_multiple_configs()
    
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
    
    现在支持多配置依次运行，每天8:20自动运行
    """
    
    # 启动定时任务（运行多个配置）
    schedule_task()