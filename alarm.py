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
    # 'strategy.TMV_ER_KDJJ_多头止盈',
    'strategy.SVWapBias_CciBiasDiff_ATR',
    # 'strategy.ATR_AO_NATR_Pct',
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

            print("成功获取资金曲线和持仓数据")
            if holdings_df is not None and not holdings_df.empty:
                latest_date = holdings_df['date'].max()
                latest_holdings = holdings_df[holdings_df['date'] == latest_date]
                latest_holdings = latest_holdings[latest_holdings['fund_code'] != '']
                if not latest_holdings.empty:
                    print(f"\n最新持仓日期: {latest_date}")
                    print(f"持仓基金数量: {len(latest_holdings)}")
                    for _, row in latest_holdings.iterrows():
                        print(f"  {row['fund_code']} - {row['fund_name']}")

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

def _extract_strategy_summary(strategy_result, config_name, config_module, capital_growth, holdings_df, selection_results, fund_data=None):
    """
    从单个策略的执行结果中抽取汇总字段，写入 strategy_result 字典。

    抽取字段（简洁版：每策略 3 个信息 + 1 个策略名）：
    - short_name: 策略简称（去掉 strategy. 前缀）
    - latest_rebalance_date: 最近一次调仓日期
    - next_rebalance_in: 距下次调仓天数（持仓周期内 current_period_days / total_period_days）
    - holdings_funds: 持仓基金列表 [(code, name), ...]
    - total_return_pct: 累计收益率（百分比）
    """
    strategy_result['config_name'] = config_name
    strategy_result['short_name'] = config_name.replace('strategy.', '')
    strategy_result['fund_data'] = fund_data  # 保存用于推算持仓天数

    # 最近调仓日期
    last_rebalance = selection_results.get('last_rebalance_date') if selection_results else None
    strategy_result['latest_rebalance_date'] = last_rebalance

    # 累计收益率 + 距下次调仓天数（从资金曲线末行读取）
    if capital_growth is not None and not capital_growth.empty and 'capital' in capital_growth.columns:
        latest_cap = float(capital_growth['capital'].iloc[-1])
        first_cap = float(capital_growth['capital'].iloc[0])
        strategy_result['total_return_pct'] = (
            (latest_cap / first_cap - 1.0) * 100.0 if first_cap > 0 else 0.0
        )
        # 距下次调仓天数 = total_period_days - current_period_days
        # current_period_days 是从最近一次调仓起已持仓天数
        if 'total_period_days' in capital_growth.columns and 'current_period_days' in capital_growth.columns:
            total_pd = int(capital_growth['total_period_days'].iloc[-1])

            # 修复: 优先用 last_rebalance_date 和回测最后一天的日期来计算实际持仓天数。
            # 原因: 多 offset 合并时 current_period_days 被硬编码为 0（step3_select_fund L221），
            #       单 offset 路径虽然正确，但回测最后一天恰好是调仓日时也会显示 0，
            #       用实际日期差重新计算更可靠。
            # 另外：当回测数据截止日期早于今天时，需要用 fund_data 中的交易日来推算到今天的持仓天数，
            #       并对 total_period_days 取模（与 wechat_notifier.py 保持一致）。
            cur_pd = int(capital_growth['current_period_days'].iloc[-1])  # 回退值
            if last_rebalance is not None and 'date' in capital_growth.columns:
                try:
                    last_date = capital_growth['date'].iloc[-1]
                    # 统计 capital_growth 中 date > last_rebalance 的行数（交易日数）
                    after_rebalance = (capital_growth['date'] > last_rebalance).sum()
                    if after_rebalance >= 0:
                        cur_pd = int(after_rebalance)

                    # 如果回测数据截止日期早于今天，用 fund_data 中的交易日推算到今天
                    today = pd.Timestamp(datetime.now().date())
                    last_date_ts = pd.Timestamp(last_date)
                    if last_date_ts < today:
                        # 从 fund_data 中收集所有交易日
                        trading_dates = set()
                        if 'fund_data' in strategy_result and strategy_result['fund_data']:
                            for symbol, df in strategy_result['fund_data'].items():
                                if 'date' in df.columns:
                                    trading_dates.update(df['date'].tolist())
                        trading_dates = sorted(trading_dates)
                        last_rebalance_ts = pd.Timestamp(last_rebalance)
                        # 统计从上次调仓到今天的交易日数
                        days_since_rebalance = len([
                            d for d in trading_dates 
                            if last_rebalance_ts < pd.Timestamp(d) <= today
                        ])
                        # 取模：超过持仓周期后重置（与 wechat_notifier.py 保持一致）
                        if days_since_rebalance >= total_pd:
                            days_since_rebalance = days_since_rebalance % total_pd
                        cur_pd = int(days_since_rebalance)

                except Exception:
                    pass  # 类型不匹配等异常时回退到 current_period_days

            remaining = max(total_pd - cur_pd, 0)
            strategy_result['next_rebalance_in'] = remaining
            strategy_result['holding_period'] = total_pd
        else:
            strategy_result['next_rebalance_in'] = None
            strategy_result['holding_period'] = None

    # 持仓信息（简化为代码列表，截断过长）
    # 优先检查 capital_growth 最后一天是否空仓
    is_empty_position = False
    if capital_growth is not None and not capital_growth.empty and 'holdings' in capital_growth.columns:
        last_holdings = capital_growth['holdings'].iloc[-1]
        if isinstance(last_holdings, list) and len(last_holdings) == 0:
            is_empty_position = True

    if is_empty_position:
        strategy_result['holdings_funds'] = []
        strategy_result['is_empty_position'] = True
    elif holdings_df is not None and not holdings_df.empty:
        try:
            latest_date = holdings_df['date'].max()
            latest_holdings = holdings_df[holdings_df['date'] == latest_date]
            latest_holdings = latest_holdings[latest_holdings['fund_code'].astype(str) != '']
            holdings_list = []
            for _, row in latest_holdings.iterrows():
                code = str(row.get('fund_code', ''))
                if code:
                    holdings_list.append(code)
            strategy_result['holdings_funds'] = holdings_list
            strategy_result['is_empty_position'] = False
        except Exception:
            strategy_result['holdings_funds'] = []
            strategy_result['is_empty_position'] = False
    else:
        strategy_result['holdings_funds'] = []
        strategy_result['is_empty_position'] = False


def _make_progress_bar(current, total, width=12):
    """
    生成 Unicode 进度条字符串。

    Parameters:
        current: 当前进度（>=0）
        total: 总进度（>0）
        width: 进度条字符宽度，默认 12

    Returns:
        str: 进度条字符串（filled 部分 + empty 部分 + 数字 + 百分比）
    """
    if total is None or total <= 0:
        total = 1
    cur = max(0, min(int(current or 0), int(total)))
    pct = cur / total
    filled = round(pct * width)
    empty = width - filled
    return f"{'▓' * filled}{'░' * empty} {cur}/{int(total)} ({pct*100:.0f}%)"


def build_summary_markdown(summary_results, run_time=None):
    """
    把所有策略的执行结果汇总为一条简洁的 Markdown 消息（每信息单独一行）。

    格式（每策略 4 行）：
        ## 基金轮动汇总 (2026-07-14 16:30) · 成功 2 / 失败 1 / 共 3
        ✅ **Alpha_076_ER_BreakoutPct**
           ⏰ 距下次调仓: 6天
           📊 持仓进度: ▓▓▓▓▓▓▓▓░░░░░░ 8/14 (57%)
           📈 累计收益: +23.46%
        ✅ **TMV_ER_KDJJ_多头止盈**
           ...

    Parameters:
        summary_results: list of dict
        run_time: datetime.datetime

    Returns:
        str: Markdown 文本
    """
    if run_time is None:
        run_time = datetime.now()

    success_count = sum(
        1 for r in summary_results
        if r.get('total_return_pct') is not None or r.get('holdings_funds')
    )
    failed_count = sum(1 for r in summary_results if r.get('error'))
    total_count = len(summary_results)

    lines = []
    lines.append(
        f"## 基金轮动汇总 ({run_time.strftime('%Y-%m-%d %H:%M')}) "
        f"· 成功 {success_count} / 失败 {failed_count} / 共 {total_count}"
    )
    lines.append("")

    if not summary_results:
        lines.append("_本次未执行任何策略_")
        return "\n".join(lines)

    for r in summary_results:
        short = r.get('short_name') or r.get('config_name', '?')
        if r.get('error'):
            lines.append(f"❌ **{short}** · 失败: {r['error']}")
            lines.append("")
            continue

        # 1) 标题
        lines.append(f"✅ **{short}**")

        # 2) 距下次调仓
        nri = r.get('next_rebalance_in')
        if nri is not None:
            lines.append(f"   ⏰ 距下次调仓: {nri}天")
        else:
            lines.append("   ⏰ 距下次调仓: N/A")

        # 3) 持仓进度（进度条 + 持仓基金）
        nri = r.get('next_rebalance_in') or 0
        period = r.get('holding_period')
        if period:
            cur_days = max(int(period) - int(nri), 0)
            bar = _make_progress_bar(cur_days, int(period))
        else:
            bar = _make_progress_bar(0, 1)
        holdings = r.get('holdings_funds') or []
        is_empty = r.get('is_empty_position', False)
        if holdings:
            shown = holdings[:6]
            code_str = ','.join(shown)
            if len(holdings) > 6:
                code_str += f' ...+{len(holdings) - 6}'
        elif is_empty:
            code_str = '⚠️ 空仓'
        else:
            code_str = '空仓'
        lines.append(f"   📊 持仓进度: `{bar}`  {code_str}")

        # 4) 累计收益
        ret_pct = r.get('total_return_pct')
        if ret_pct is not None:
            sign = '+' if ret_pct >= 0 else ''
            ret_str = f"{sign}{ret_pct:.2f}%"
        else:
            ret_str = 'N/A'
        lines.append(f"   📈 累计收益: {ret_str}")
        lines.append("")

    return "\n".join(lines)


def send_summary_notification(summary_results, fallback_webhook='', run_time=None):
    """
    把所有策略的执行结果汇总为一条 Markdown 消息，发送到企业微信。

    webhook 优先级（避免在多策略下 webhook 为空时无法发送）：
    1. 函数参数 fallback_webhook（通常是第一个策略的 webhook）
    2. config.notification_config['webhook_url']（全局配置）
    3. WECHAT_WEBHOOK_URL 环境变量

    Parameters:
        summary_results: list of dict，每项由 _extract_strategy_summary 填充
        fallback_webhook: 备用 webhook URL
        run_time: datetime.datetime，汇总时间

    Returns:
        bool: 是否成功发送
    """
    # webhook 解析顺序：参数 > config > 环境变量
    webhook = fallback_webhook or ''
    if not webhook:
        try:
            webhook = config.notification_config.get('webhook_url', '')
        except Exception:
            webhook = ''
    if not webhook:
        webhook = os.environ.get('WECHAT_WEBHOOK_URL', '')

    markdown = build_summary_markdown(summary_results, run_time=run_time)

    print("=" * 60)
    print("汇总通知 Markdown 预览:")
    print("=" * 60)
    print(markdown)
    print("=" * 60)

    if not webhook:
        print("⚠️ 未配置 WECHAT_WEBHOOK_URL，汇总通知仅打印到控制台，未发送")
        return False

    notifier = WeChatNotifier(webhook)
    ok = notifier.send_markdown_message(markdown)
    if ok:
        print("✅ 汇总通知发送成功")
    else:
        print("❌ 汇总通知发送失败")
    return ok


def send_test_summary(webhook=None, send_real=True):
    """
    发送一条测试用的汇总通知，用于验证 Markdown 排版和 webhook 联通性。

    不会真的运行任何策略，构造一个假数据示例消息。
    如果 send_real=False 则只打印 Markdown 不发送（用于离线预览）。

    Parameters:
        webhook: 自定义 webhook URL（默认从 config / env 读取）
        send_real: True 真的发送，False 仅打印

    Returns:
        tuple: (markdown_text, send_ok)
    """
    fake_results = [
        {
            'config_name': 'strategy.Alpha_076_ER_BreakoutPct',
            'short_name': 'Alpha_076_ER_BreakoutPct',
            'error': None,
            'latest_rebalance_date': '2026-07-12',
            'next_rebalance_in': 8,
            'holding_period': 14,
            'holdings_funds': ['159919', '510500', '512100'],
            'total_return_pct': 23.46,
        },
        {
            'config_name': 'strategy.TMV_ER_KDJJ_多头止盈',
            'short_name': 'TMV_ER_KDJJ_多头止盈',
            'error': None,
            'latest_rebalance_date': '2026-07-12',
            'next_rebalance_in': 5,
            'holding_period': 14,
            'holdings_funds': ['512880', '159995'],
            'total_return_pct': -1.23,
        },
        {
            'config_name': 'strategy.ATR_AO_NATR_Pct',
            'short_name': 'ATR_AO_NATR_Pct',
            'error': 'calc_factors 返回空数据',
            'holdings_funds': [],
        },
    ]

    markdown = build_summary_markdown(fake_results, run_time=datetime.now())
    print("=" * 60)
    print("测试汇总通知 Markdown:")
    print("=" * 60)
    print(markdown)
    print("=" * 60)

    if not send_real:
        return markdown, False

    target_webhook = webhook or config.notification_config.get('webhook_url', '') or os.environ.get('WECHAT_WEBHOOK_URL', '')
    if not target_webhook:
        print("⚠️ 未配置 webhook，测试通知仅打印，未发送")
        return markdown, False

    notifier = WeChatNotifier(target_webhook)
    ok = notifier.send_markdown_message(markdown)
    if ok:
        print("✅ 测试汇总通知发送成功")
    else:
        print("❌ 测试汇总通知发送失败")
    return markdown, ok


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

    # 汇总所有策略的执行结果，循环结束后统一发送汇总通知
    summary_results = []

    for i, (config_name, config_module) in enumerate(all_config_modules):
        print(f"\n{'=' * 60}")
        print(f"处理策略 {i+1}/{len(all_config_modules)}: {config_name}")
        print(f"{'=' * 60}")

        strategy_result = {
            'config_name': config_name,
            'success': False,
            'error': None,
            'latest_rebalance_date': None,
            'latest_capital': None,
            'initial_capital': None,
            'total_return_pct': None,
            'holdings_count': 0,
            'holdings_funds': [],
        }

        try:
            webhook_url = config_module.notification_config.get('webhook_url', '')
            notifier = WeChatNotifier(webhook_url)

            print("\n步骤2: 准备数据...")
            fund_data = prepare_data(config_module)

            print("步骤3: 计算因子...")
            fund_data = calc_factors(config_module, fund_data=fund_data)
            if not fund_data:
                print("❌ calc_factors 返回空数据，跳过此策略")
                strategy_result['error'] = 'calc_factors 返回空数据'
                summary_results.append(strategy_result)
                continue

            print("步骤4: 选基并计算资金曲线...")
            selection_results = select_funds(config_module, notifier=notifier, alarm_mode=True, fund_data=fund_data)

            if selection_results and "capital_growth" in selection_results and selection_results["capital_growth"] is not None:
                capital_growth = selection_results["capital_growth"]
                holdings_df = selection_results.get("holdings", None)

                # 提取汇总信息
                _extract_strategy_summary(
                    strategy_result, config_name, config_module,
                    capital_growth, holdings_df, selection_results,
                    fund_data=fund_data
                )

                print("成功获取资金曲线和持仓数据")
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
                strategy_result['success'] = True
            else:
                print("未能获取资金曲线数据，跳过通知")
                strategy_result['error'] = '未能获取资金曲线数据'

        except Exception as e:
            print(f"\n处理配置 {config_name} 时发生错误: {str(e)}")
            import traceback
            traceback.print_exc()
            strategy_result['error'] = str(e)

        summary_results.append(strategy_result)

        if i < len(all_config_modules) - 1:
            print("\n等待5秒后处理下一个策略...")
            time_module.sleep(5)

    # 全部策略处理完毕后，发送汇总通知
    print("\n" + "=" * 80)
    print("发送汇总通知到企业微信...")
    print("=" * 80)
    try:
        # 优先使用第一个策略的 webhook（与原行为一致）；
        # 失败时回退到环境变量 / config 中配置的 webhook
        fallback_webhook = (
            all_config_modules[0][1].notification_config.get('webhook_url', '')
            if all_config_modules else ''
        )
        send_summary_notification(summary_results, fallback_webhook=fallback_webhook)
    except Exception as e:
        print(f"发送汇总通知失败: {e}")
        import traceback
        traceback.print_exc()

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
    print("- 执行时间: 每周一至周五 08:20")
    print("- 执行函数: run_all_alarms()")
    print("- 程序将持续运行，按 Ctrl+C 停止")
    print("=" * 60)

    schedule.every().monday.at("08:20", "Asia/Shanghai").do(run_all_alarms)
    schedule.every().tuesday.at("08:20", "Asia/Shanghai").do(run_all_alarms)
    schedule.every().wednesday.at("08:20", "Asia/Shanghai").do(run_all_alarms)
    schedule.every().thursday.at("08:20", "Asia/Shanghai").do(run_all_alarms)
    schedule.every().friday.at("08:20", "Asia/Shanghai").do(run_all_alarms)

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
        # C13 修复: 调度循环异常后不应退出，否则所有定时任务永久停止
        # 原 bug: except 后 fall-through 退出 while 循环，生产环境将导致后续所有定时任务永久停止
        import logging
        logging.getLogger('alarm').exception(f"调度循环异常，将在 60 秒后恢复运行: {e}")
        time_module.sleep(60)
        # 递归重启调度循环（而非 fall-through 退出）
        schedule_task()

def cleanup_downloaded_data():
    """
    清理下载的基金数据和缓存，释放磁盘空间。

    清理范围：
    - {fund_path}/*.csv：每只基金的原始 K 线数据
    - {fund_path}/cache/：prepare_data / calc_factors 生成的 HDF5 缓存

    保留：
    - data/logs/：运行日志
    - data/tool4结果/：tool4 优化结果（与 alarm 流程无关）
    - strategy/、program/ 等代码目录

    Returns:
        tuple: (cleaned_files, cleaned_size_mb, errors)
    """
    import shutil

    fund_path = config.data_config.get('fund_path', 'data/fund-in-candle-csv')
    fund_path_abs = Path(fund_path).resolve() if not Path(fund_path).is_absolute() else Path(fund_path)

    cleaned_files = 0
    cleaned_size = 0
    errors = []

    # 1. 清理 CSV 文件（保留目录结构）
    csv_files = glob.glob(str(fund_path_abs / '*.csv'))
    for csv_file in csv_files:
        try:
            size = os.path.getsize(csv_file)
            os.remove(csv_file)
            cleaned_files += 1
            cleaned_size += size
        except Exception as e:
            errors.append(f"删除 {csv_file} 失败: {e}")

    # 2. 清理 cache 目录（整体删除后重建空目录，下次运行可正常写入）
    cache_dir = fund_path_abs / 'cache'
    if cache_dir.exists():
        try:
            # 先统计大小
            for item in cache_dir.rglob('*'):
                if item.is_file():
                    cleaned_size += item.stat().st_size
                    cleaned_files += 1
            shutil.rmtree(cache_dir)
            cache_dir.mkdir(parents=True, exist_ok=True)
        except Exception as e:
            errors.append(f"清理 cache 目录失败: {e}")

    cleaned_size_mb = cleaned_size / (1024 * 1024)
    print(f"\n🧹 数据清理完成: 删除 {cleaned_files} 个文件, 释放 {cleaned_size_mb:.1f} MB 磁盘空间")
    if errors:
        print(f"⚠️ 清理过程中有 {len(errors)} 个错误:")
        for err in errors:
            print(f"   - {err}")

    return cleaned_files, cleaned_size_mb, errors


def run_once():
    """
    云端一次性运行模式：运行所有策略并发送通知，完成后清理下载的数据。

    适用于云端 CI/Serverless 环境：
    - 运行 run_all_alarms()（获取数据 → 计算因子 → 选基 → 发送通知）
    - 无论成功或失败，都清理下载的数据和缓存，释放磁盘空间
    - 程序退出，不进入定时调度循环

    触发方式：
    - 命令行参数: python alarm.py --once
    - 环境变量:   ALARM_RUN_ONCE=1 python alarm.py
    """
    print("\n" + "=" * 80)
    print("☁️ 云端一次性运行模式")
    print(f"开始时间: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")
    print("=" * 80)

    success = False
    try:
        run_all_alarms()
        success = True
    except Exception as e:
        print(f"\n❌ 运行过程中发生错误: {e}")
        import traceback
        traceback.print_exc()
    finally:
        # 无论成功或失败，都清理下载的数据
        print("\n" + "-" * 60)
        print("开始清理下载的数据...")
        print("-" * 60)
        try:
            cleanup_downloaded_data()
        except Exception as e:
            print(f"⚠️ 清理数据失败: {e}")

        print("\n" + "=" * 80)
        print(f"☁️ 一次性运行结束 ({'成功' if success else '失败'})")
        print(f"结束时间: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")
        print("=" * 80)


warnings.filterwarnings('ignore')

pd.set_option('expand_frame_repr', False)
pd.set_option('display.unicode.ambiguous_as_wide', True)
pd.set_option('display.unicode.east_asian_width', True)

if __name__ == '__main__':
    # 云端一次性运行模式：--once 参数 或 ALARM_RUN_ONCE=1 环境变量
    if '--once' in sys.argv or os.environ.get('ALARM_RUN_ONCE', '') == '1':
        run_once()
    else:
        schedule_task()
