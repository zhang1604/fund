"""
Alarm 主程序
每天定时获取数据、计算选基、发送通知
"""

# 修复 P1-03: 全部 import 集中到文件顶部，移除函数内部 import 与重复 import
from pathlib import Path
import warnings
import os
import sys
import glob
import time as time_module
import importlib
import importlib.util
from datetime import datetime
import pandas as pd
import schedule

import config
from program.step1_prepare_data import prepare_data
from program.step2_calculate_factors import calc_factors
from program.step3_select_fund import select_funds
from program.utils.wechat_notifier import WeChatNotifier
from program.utils.get_fund_in_data_ths import main as get_fund_in_data_main
import program.utils.get_fund_in_data_ths as get_fund_in_data_module

# 修复 P0-03: 跨平台目录准备
# 旧实现硬编码 `D:\TraeCode\基金轮动\data\logs`，Linux 部署必然 FileNotFoundError。
# 改为基于 __file__ 的相对路径，兼容 Windows / macOS / Linux。
BASE_DIR = Path(__file__).parent.resolve()
LOG_DIR = BASE_DIR / 'data' / 'logs'
LOG_DIR.mkdir(parents=True, exist_ok=True)

TEST_MODE = False  # True: 测试模式，只获取少量数据；False: 正常模式，获取全部数据
TEST_FUND_COUNT = 1  # 测试模式下的基金数量

CONFIG_FILES = [
    'strategy.Alpha_076_ER_BreakoutPct',
    'strategy.Alpha_074_ER_RSI_QuoteVolumeVar',
    'strategy.TMV_ER_KDJJ_多头止盈',
    'strategy.SVWapBias_CciBiasDiff_ATR',
    'strategy.ATR_AO_NATR_Pct',
]

def get_all_config_files():
    config_files = []
    strategy_dir = os.path.join(os.path.dirname(__file__), 'strategy')
    if os.path.exists(strategy_dir):
        for file_path in glob.glob(os.path.join(strategy_dir, 'config_*.py')):
            module_name = os.path.basename(file_path)[:-3]
            config_files.append((module_name, file_path))
    return config_files

def set_test_mode():
    """设置测试模式到数据获取模块"""
    if TEST_MODE:
        get_fund_in_data_module.symbol_list = get_fund_in_data_module.symbol_list[:TEST_FUND_COUNT]
        print(f"⚠️ 测试模式: 只获取前 {TEST_FUND_COUNT} 个基金进行测试")

def load_config_module(config_name, config_path):
    try:
        if config_name == 'config':
            return config
        strategy_dir = os.path.dirname(config_path)
        if strategy_dir not in sys.path:
            sys.path.insert(0, strategy_dir)
        spec = importlib.util.spec_from_file_location(config_name, config_path)
        module = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(module)
        return module
    except Exception as e:
        print(f"加载配置模块 {config_name} 失败: {str(e)}")
        return None

def run_alarm(config_module, config_name):
    """
    运行 Alarm 流程：获取数据 → 计算因子 → 选基 → 发送通知
    """
    try:
        print('=' * 60)
        print(f"Alarm 系统 - 开始运行 ({config_name})")
        print(f"开始时间: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")
        print('=' * 60)

        webhook_url = config_module.notification_config.get('webhook_url', '')
        notifier = WeChatNotifier(webhook_url)

        print('步骤1: 获取最新数据...')
        get_fund_in_data_main()

        print('步骤2: 准备数据...')
        fund_data = prepare_data(config_module)

        print('步骤3: 计算因子...')
        fund_data = calc_factors(config_module, fund_data=fund_data)
        if not fund_data:
            print("❌ calc_factors 返回空数据，跳过此策略")
            return False

        print('步骤4: 选基并计算资金曲线...')
        selection_results = select_funds(config_module, notifier=notifier, alarm_mode=True, fund_data=fund_data)

        if selection_results and "capital_growth" in selection_results and selection_results["capital_growth"] is not None:
            capital_growth = selection_results["capital_growth"]
            holdings_df = selection_results.get("holdings", None)

            print(f"成功获取资金曲线和持仓数据")
            if holdings_df is not None and not holdings_df.empty:
                latest_date = holdings_df['date'].max()
                latest_holdings = holdings_df[holdings_df['date'] == latest_date]
                latest_holdings = latest_holdings[latest_holdings['fund_code'] != '']
                if not latest_holdings.empty:
                    print(f"\n最新持仓日期: {latest_date}")
                    print(f"持仓基金数量: {len(latest_holdings)}")
                    for _, row in latest_holdings.iterrows():
                        print(f"  {row['fund_code']} - {row['fund_name']}")

            last_rebalance_date = selection_results.get('last_rebalance_date', None)

            print('\n步骤5: 发送通知...')
            notifier.send_alarm_notification(
                selection_results=selection_results,
                config=config_module,
                capital_growth=capital_growth,
                holdings_df=holdings_df,
                fund_data=fund_data,
            )
            print("通知发送完成")
        else:
            print("未能获取资金曲线数据，跳过通知")

        print('=' * 60)
        print(f"Alarm 系统 - 运行结束 ({config_name})")
        print(f"结束时间: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")
        print('=' * 60)

        return True

    except Exception as e:
        print(f"\n运行过程中发生错误: {str(e)}")
        import traceback
        traceback.print_exc()
        return False

def run_all_alarms():
    """
    运行所有配置的通知
    数据获取只进行一次，后续策略复用已有数据
    """
    print("\n" + "=" * 80)
    print("开始运行 Alarm 通知流程")
    print("=" * 80)

    config_files = []
    for config_name in CONFIG_FILES:
        if config_name.startswith('strategy.'):
            config_file_name = config_name.replace('strategy.', '')
            config_path = os.path.join(os.path.dirname(__file__), 'strategy', f'{config_file_name}.py')
            if os.path.exists(config_path):
                config_files.append((config_name, config_path))

    if not config_files:
        print("未找到任何策略配置文件")
        return

    all_config_modules = []
    for config_name, config_path in config_files:
        config_module = load_config_module(config_name, config_path)
        if config_module is not None:
            all_config_modules.append((config_name, config_module))
        else:
            print(f"跳过配置 {config_name}，加载失败")

    if not all_config_modules:
        print("所有配置加载失败")
        return

    print("\n" + "-" * 60)
    print("步骤1: 获取最新数据... (仅执行一次)")
    print("-" * 60)
    set_test_mode()
    get_fund_in_data_main()

    for i, (config_name, config_module) in enumerate(all_config_modules):
        print(f"\n{'=' * 60}")
        print(f"处理策略 {i+1}/{len(all_config_modules)}: {config_name}")
        print(f"{'=' * 60}")

        try:
            webhook_url = config_module.notification_config.get('webhook_url', '')
            notifier = WeChatNotifier(webhook_url)

            print("\n步骤2: 准备数据...")
            fund_data = prepare_data(config_module)

            print("步骤3: 计算因子...")
            fund_data = calc_factors(config_module, fund_data=fund_data)
            if not fund_data:
                print("❌ calc_factors 返回空数据，跳过此策略")
                continue

            print("步骤4: 选基并计算资金曲线...")
            selection_results = select_funds(config_module, notifier=notifier, alarm_mode=True, fund_data=fund_data)

            if selection_results and "capital_growth" in selection_results and selection_results["capital_growth"] is not None:
                capital_growth = selection_results["capital_growth"]
                holdings_df = selection_results.get("holdings", None)

                print(f"成功获取资金曲线和持仓数据")
                if holdings_df is not None and not holdings_df.empty:
                    latest_date = holdings_df['date'].max()
                    latest_holdings = holdings_df[holdings_df['date'] == latest_date]
                    latest_holdings = latest_holdings[latest_holdings['fund_code'] != '']
                    if not latest_holdings.empty:
                        print(f"\n最新持仓日期: {latest_date}")
                        print(f"持仓基金数量: {len(latest_holdings)}")
                        for _, row in latest_holdings.iterrows():
                            print(f"  {row['fund_code']} - {row['fund_name']}")

                print("\n步骤5: 发送通知...")
                notifier.send_alarm_notification(
                    selection_results=selection_results,
                    config=config_module,
                    capital_growth=capital_growth,
                    holdings_df=holdings_df,
                    fund_data=fund_data,
                )
                print("通知发送完成")
            else:
                print("未能获取资金曲线数据，跳过通知")

        except Exception as e:
            print(f"\n处理配置 {config_name} 时发生错误: {str(e)}")
            import traceback
            traceback.print_exc()

        if i < len(config_files) - 1:
            print("\n等待5秒后处理下一个策略...")
            time_module.sleep(5)

    print("\n" + "=" * 80)
    print("Alarm 通知流程完成")
    print("=" * 80)

def schedule_task():
    """
    定时任务函数，每天指定时间运行
    """
    print("\n" + "=" * 60)
    print("基金轮动系统 - Alarm 定时任务")
    print(f"当前时间: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")
    print("=" * 60)
    print("定时任务配置:")
    print("- 执行时间: 每天 08:20")
    print("- 执行函数: run_all_alarms()")
    print("- 程序将持续运行，按 Ctrl+C 停止")
    print("=" * 60)

    schedule.every().day.at("08:20").do(run_all_alarms)

    run_all_alarms()

    try:
        while True:
            schedule.run_pending()
            time_module.sleep(60)
    except KeyboardInterrupt:
        print("\n" + "=" * 60)
        print("基金轮动系统 - Alarm 定时任务已停止")
        print("=" * 60)
    except Exception as e:
        print(f"\n定时任务发生错误: {str(e)}")

warnings.filterwarnings('ignore')

pd.set_option('expand_frame_repr', False)
pd.set_option('display.unicode.ambiguous_as_wide', True)
pd.set_option('display.unicode.east_asian_width', True)

if __name__ == '__main__':
    schedule_task()
