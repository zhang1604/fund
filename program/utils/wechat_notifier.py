# -*- coding: utf-8 -*-
"""企业微信通知模块

通过 webhook 向企业微信群发送文本/Markdown 消息，
用于回测完成、异常告警等关键事件的通知。
"""

import os
import logging
import requests
import json
import pandas as pd
from datetime import datetime

# 修复 P1-02: 用 logging.exception 替代 try/except: pass
# 全局 logger 名空间与项目内其他模块保持一致: fund_rotation
# MC-10 修复: 通知发送结果改用 logger 而非 print，便于生产环境日志收集
logger = logging.getLogger('fund_rotation')


class WeChatNotifier:
    def __init__(self, webhook_url):
        self.webhook_url = webhook_url
    
    def send_text_message(self, content):
        """
        发送文本消息到企业微信
        
        Parameters:
        content (str): 消息内容
        
        Returns:
        bool: 是否发送成功
        """
        data = {
            "msgtype": "text",
            "text": {
                "content": content
            }
        }
        
        try:
            response = requests.post(
                self.webhook_url,
                data=json.dumps(data),
                headers={'Content-Type': 'application/json'},
                timeout=10
            )
            result = response.json()

            if result.get('errcode') == 0:
                logger.info("企业微信消息发送成功")
                return True
            else:
                logger.error(f"企业微信消息发送失败: {result.get('errmsg')}")
                return False
        except Exception as e:
            logger.error(f"发送企业微信消息时出错: {e}")
            return False

    def send_markdown_message(self, content):
        """
        发送Markdown消息到企业微信
        
        Parameters:
        content (str): Markdown格式的内容
        
        Returns:
        bool: 是否发送成功
        """
        data = {
            "msgtype": "markdown",
            "markdown": {
                "content": content
            }
        }
        
        try:
            response = requests.post(
                self.webhook_url,
                data=json.dumps(data),
                headers={'Content-Type': 'application/json'},
                timeout=10
            )
            result = response.json()

            if result.get('errcode') == 0:
                logger.info("企业微信消息发送成功")
                return True
            else:
                logger.error(f"企业微信消息发送失败: {result.get('errmsg')}")
                return False
        except Exception as e:
            logger.error(f"发送企业微信消息时出错: {e}")
            return False

    def send_backtest_notification(self, evaluation_results, holdings_df=None, config=None, capital_curve=None, last_rebalance_date=None, last_rebalance_info=None, fund_data=None):
        """
        发送回测结果通知到企业微信（整合alarm风格）

        Parameters:
        evaluation_results (dict): 评估结果
        holdings_df (pd.DataFrame): 持仓数据
        config (module): 配置信息
        capital_curve (pd.DataFrame): 资金曲线数据
        last_rebalance_date (datetime): 上次调仓日期
        fund_data (dict): 预加载的基金数据（可选，传入时跳过 HDF5 加载）

        Returns:
        bool: 是否发送成功
        """
        try:
            eval_result = evaluation_results['evaluation']
            backtest_name = getattr(config, 'backtest_name', '基金轮动策略')
            holding_period = getattr(config, 'holding_period', 10)
            max_holding_count = getattr(config, 'max_holding_count', 5)
            initial_capital = getattr(config, 'initial_usdt', 10000)

            if fund_data is None:
                fund_data = {}
                if config is not None:
                    fund_path = config.data_config.get('fund_path', 'data/fund-in-candle-csv')
                    fund_data_file = os.path.join(fund_path, 'cache', 'fund_data_with_factors.h5')
                    if os.path.exists(fund_data_file):
                        try:
                            with pd.HDFStore(fund_data_file, mode='r') as store:
                                for key in store.keys():
                                    fund_code = key.strip('/')
                                    fund_data[fund_code] = store[key]
                        except Exception as e:
                            print(f"读取基金数据文件失败: {str(e)}")

            last_rebalance_info_data = last_rebalance_info if last_rebalance_info is not None else {}
            holdings_detail = last_rebalance_info_data.get('holdings_detail', {})

            content = f"""## {backtest_name} - 回测结果通知

**通知时间**: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}

---
"""

            # 检查当前是否空仓：capital_curve 最后一天的 holdings 为空列表
            is_empty_position = False
            if capital_curve is not None and not capital_curve.empty and 'holdings' in capital_curve.columns:
                last_holdings = capital_curve['holdings'].iloc[-1]
                if isinstance(last_holdings, list) and len(last_holdings) == 0:
                    is_empty_position = True
                    last_data_date_ts = pd.Timestamp(capital_curve['date'].iloc[-1]) if 'date' in capital_curve.columns else None
                    content += f"""### ⚠️ 当前空仓

**空仓日期**: {last_data_date_ts.strftime('%Y-%m-%d') if last_data_date_ts is not None else '未知'}

> 选基条件未筛选出符合条件的基金，当前已清仓转为现金。
> 下次调仓日将重新选基。

"""
                elif holdings_df is not None and not holdings_df.empty:
                    latest_date = holdings_df['date'].max()
                    latest_holdings = holdings_df[holdings_df['date'] == latest_date]
                    latest_holdings = latest_holdings[latest_holdings['fund_code'] != '']

                    if not latest_holdings.empty:
                        content += f"""### 🏦 当前持仓

**持仓日期**: {pd.Timestamp(latest_date).strftime('%Y-%m-%d') if hasattr(latest_date, 'strftime') else str(latest_date)}

| 基金代码 | 基金名称 | 收盘价 | 持仓股数 | 前日涨跌幅 |
|----------|----------|--------|----------|------------|
"""

                        for _, row in latest_holdings.iterrows():
                            fund_code = row['fund_code']
                            fund_name = row.get('fund_name', fund_code)

                            close_price_str = '-'
                            daily_change = '-'
                            shares = '-'

                            if fund_code in fund_data:
                                df = fund_data[fund_code]
                                if not df.empty and 'close' in df.columns and 'date' in df.columns:
                                    df_sorted = df.sort_values('date').reset_index(drop=True)
                                    last_idx = len(df_sorted) - 1
                                    close_price = df_sorted['close'].iloc[last_idx]
                                    close_price_str = f"{close_price:.3f}"
                                    if last_idx >= 1:
                                        prev_close = df_sorted['close'].iloc[last_idx - 1]
                                        if prev_close > 0:
                                            daily_change = f"{(close_price / prev_close - 1) * 100:.2f}%"

                            if fund_code in holdings_detail:
                                detail = holdings_detail[fund_code]
                                shares = int(detail.get('shares', 0)) if detail.get('shares') else '-'

                            content += f"| {fund_code} | {fund_name} | {close_price_str} | {shares} | {daily_change} |\n"
            elif holdings_df is not None and not holdings_df.empty:
                latest_date = holdings_df['date'].max()
                latest_holdings = holdings_df[holdings_df['date'] == latest_date]
                latest_holdings = latest_holdings[latest_holdings['fund_code'] != '']

                if not latest_holdings.empty:
                    content += f"""### 🏦 当前持仓

**持仓日期**: {pd.Timestamp(latest_date).strftime('%Y-%m-%d') if hasattr(latest_date, 'strftime') else str(latest_date)}

| 基金代码 | 基金名称 | 收盘价 | 持仓股数 | 前日涨跌幅 |
|----------|----------|--------|----------|------------|
"""

                    for _, row in latest_holdings.iterrows():
                        fund_code = row['fund_code']
                        fund_name = row.get('fund_name', fund_code)

                        close_price_str = '-'
                        daily_change = '-'
                        shares = '-'

                        if fund_code in fund_data:
                            df = fund_data[fund_code]
                            if not df.empty and 'close' in df.columns and 'date' in df.columns:
                                df_sorted = df.sort_values('date').reset_index(drop=True)
                                last_idx = len(df_sorted) - 1
                                close_price = df_sorted['close'].iloc[last_idx]
                                close_price_str = f"{close_price:.3f}"
                                if last_idx >= 1:
                                    prev_close = df_sorted['close'].iloc[last_idx - 1]
                                    if prev_close > 0:
                                        daily_change = f"{(close_price / prev_close - 1) * 100:.2f}%"

                        if fund_code in holdings_detail:
                            detail = holdings_detail[fund_code]
                            shares = int(detail.get('shares', 0)) if detail.get('shares') else '-'

                        content += f"| {fund_code} | {fund_name} | {close_price_str} | {shares} | {daily_change} |\n"

            content += f"""
---

### 📊 策略表现

| 指标 | 数值 |
|------|------|
| 累积净值 | {eval_result['cumulative_net_value']:.2f} |
| 年化收益率 | {eval_result['annual_return']:.2f}% |
| 最大回撤 | {eval_result['max_drawdown']:.2f}% |
| 年化收益/回撤比 | {(eval_result['annual_return']/abs(eval_result['max_drawdown']) if abs(eval_result.get('max_drawdown', 0)) > 1e-10 else 0):.2f} |
| 夏普比率 | {eval_result.get('sharpe_ratio', 0):.2f} |
| 胜率 | {eval_result['win_rate']:.2f}% |
| 盈亏收益比 | {eval_result['profit_loss_ratio']:.2f} |
| 单周期最大盈利 | {eval_result['max_profit']:.2f}% |
| 单周期最大亏损 | {eval_result['max_loss']:.2f}% |
"""

            if capital_curve is not None and not capital_curve.empty and 'capital' in capital_curve.columns:
                current_capital = capital_curve['capital'].iloc[-1]
                cumulative_return = capital_curve['cumulative_return'].iloc[-1] if 'cumulative_return' in capital_curve.columns else (eval_result['cumulative_net_value'] - 1) * 100

                content += f"""
---

### 💰 资金信息

- **当前资金**: ¥{current_capital:,.2f}
- **累计收益率**: {cumulative_return:.2f}%
"""

                if len(capital_curve) >= 2 and 'daily_return' in capital_curve.columns:
                    last_daily_return = capital_curve['daily_return'].iloc[-1]
                    if not pd.isna(last_daily_return):
                        content += f"- **前日涨跌幅**: {last_daily_return * 100:.2f}%\n"

                if len(capital_curve) >= 5:
                    # m30 修复: 外层 if 已保证 len>=5，三元条件冗余
                    weekly_change = capital_curve['capital'].iloc[-1] / capital_curve['capital'].iloc[-min(5, len(capital_curve))] - 1
                    content += f"- **周涨跌幅**: {weekly_change*100:.2f}%\n"

                if len(capital_curve) >= 20:
                    # m30 修复: 外层 if 已保证 len>=20，三元条件冗余
                    monthly_change = capital_curve['capital'].iloc[-1] / capital_curve['capital'].iloc[-min(20, len(capital_curve))] - 1
                    content += f"- **月涨跌幅**: {monthly_change*100:.2f}%\n"

            content += f"""
---

### 📅 回撤信息

- 最大回撤开始时间: {eval_result['max_drawdown_start']}
- 最大回撤结束时间: {eval_result['max_drawdown_end']}
"""

            if last_rebalance_date:
                if hasattr(last_rebalance_date, 'strftime'):
                    last_rebalance_str = last_rebalance_date.strftime('%Y-%m-%d')
                else:
                    last_rebalance_str = str(last_rebalance_date)

                # MC-6 修复: 显式初始化 last_data_date，避免用 dir() 检查变量存在性（反模式）
                last_data_date = None

                if capital_curve is not None and not capital_curve.empty and 'current_period_days' in capital_curve.columns and 'total_period_days' in capital_curve.columns:
                    total_period_days = int(capital_curve['total_period_days'].iloc[-1])
                    last_data_date = pd.Timestamp(capital_curve['date'].iloc[-1])
                    last_rebalance_ts = pd.Timestamp(last_rebalance_date)
                    today = pd.Timestamp(datetime.now().date())

                    if last_data_date >= today:
                        days_since_rebalance = int(capital_curve['current_period_days'].iloc[-1])
                    else:
                        trading_dates = set()
                        for symbol, df in fund_data.items():
                            if 'date' in df.columns:
                                trading_dates.update(df['date'].tolist())
                        trading_dates = sorted(trading_dates)
                        days_since_rebalance = len([d for d in trading_dates if last_rebalance_ts < pd.Timestamp(d) <= today])
                        days_since_rebalance = days_since_rebalance % total_period_days if days_since_rebalance >= total_period_days else days_since_rebalance
                else:
                    total_period_days = holding_period
                    try:
                        last_rebalance_ts = pd.Timestamp(last_rebalance_date)
                        today = pd.Timestamp(datetime.now().date())
                        trading_dates = set()
                        for symbol, df in fund_data.items():
                            if 'date' in df.columns:
                                trading_dates.update(df['date'].tolist())
                        trading_dates = sorted(trading_dates)
                        days_since_rebalance = len([d for d in trading_dates if last_rebalance_ts < pd.Timestamp(d) <= today])
                    except:
                        days_since_rebalance = 0

                days_until_rebalance = max(0, total_period_days - days_since_rebalance)

                data_date_str = last_data_date.strftime('%Y-%m-%d') if last_data_date else last_rebalance_str
                data_stale = last_data_date is not None and last_data_date < today

                content += f"""
---

### 📊 调仓状态

- **上次调仓日期**: {last_rebalance_str}
- **已持仓天数**: {days_since_rebalance} 个交易日
- **持仓周期**: {total_period_days} 个交易日
- **距下次调仓**: {days_until_rebalance} 个交易日
- **数据截止日期**: {data_date_str}{" ⚠️ 数据可能未更新" if data_stale else ""}
"""

                # C12 修复: total_period_days 可能为 0（holding_period=0 配置错误），避免除零
                progress = min(100, days_since_rebalance / total_period_days * 100) if total_period_days else 0
                progress_bar_length = 15
                filled_length = int(round(progress_bar_length * progress / 100))
                progress_bar = '█' * filled_length + '░' * (progress_bar_length - filled_length)

                content += f"""
### 📈 持仓进度

**进度条**: {progress_bar} {progress:.1f}%
"""

            content += f"""
---

### 🔢 交易统计

- 盈利周期数: {eval_result['winning_periods']}
- 亏损周期数: {eval_result['losing_periods']}
- 每周期平均收益: {eval_result['avg_return']:.2f}%
- 收益率标准差: {eval_result['std_dev']:.2f}%

---

### ⚙️ 策略配置

- 持仓周期: {holding_period} 天
- 最大持仓数量: {max_holding_count} 只
- 初始资金: ¥{initial_capital:,.0f}
"""

            if config is not None:
                start_date = getattr(config, 'start_date', None)
                end_date = getattr(config, 'end_date', None)
                if start_date:
                    content += f"- 回测起始日期: {start_date}\n"
                if end_date:
                    content += f"- 回测结束日期: {end_date}\n"

            return self.send_markdown_message(content)

        except Exception as e:
            print(f"构建回测通知消息时出错: {str(e)}")
            import traceback
            traceback.print_exc()
            return False
    
    def send_multiple_configs_summary(self, all_results):
        """
        发送多配置回测结果汇总通知到企业微信
        
        Parameters:
        all_results (list): 所有配置的运行结果列表
        
        Returns:
        bool: 是否发送成功
        """
        try:
            content = f"""## 📊 基金轮动多配置策略回测结果汇总
            
**汇总时间**: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}

---

### 📈 总体统计

| 指标 | 数值 |
|------|------|
| 总配置数 | {len(all_results)} |
| 成功运行 | {len([r for r in all_results if r.get('success', False)])} |
| 运行失败 | {len([r for r in all_results if not r.get('success', False)])} |

---

### 🏆 策略表现排名

| 排名 | 配置 | 累积净值 | 年化收益 | 最大回撤 | 年化/回撤比 | 夏普比率 | 距调仓 |
|------|------|----------|----------|----------|-------------|----------|--------|
"""
            
            # 筛选成功的结果并按年化收益排序
            successful_results = [r for r in all_results if r.get('success', False) and r.get('evaluation')]

            # 按年化收益降序排序
            successful_results.sort(key=lambda x: x['evaluation'].get('annual_return', 0), reverse=True)

            # 添加排名信息
            for i, result in enumerate(successful_results, 1):
                eval_result = result['evaluation']
                config_name = result['config_name']

                # 计算年化收益/回撤比
                annual_return = eval_result.get('annual_return', 0)
                max_drawdown = eval_result.get('max_drawdown', 0)
                # m21 修复: 浮点数直接比较 != 0 不可靠，改用容差比较
                profit_drawdown_ratio = annual_return / abs(max_drawdown) if abs(max_drawdown) > 1e-10 else 0

                # 计算距离调仓天数
                last_rebalance_date = result.get('last_rebalance_date')
                holding_period = result.get('holding_period')
                days_until_rebalance = '--'
                if last_rebalance_date and holding_period:
                    if isinstance(last_rebalance_date, str):
                        last_rebalance_date = datetime.strptime(last_rebalance_date, '%Y-%m-%d')
                    days_since_rebalance = (datetime.now() - last_rebalance_date).days
                    days_until_rebalance = max(0, holding_period - days_since_rebalance)

                # 只保留config_name的最后5个字符
                short_config_name = config_name[-5:] if len(config_name) >= 5 else config_name
                content += f"| {i} | {short_config_name} | {eval_result.get('cumulative_net_value', 0):.2f} | {annual_return:.2f}% | {max_drawdown:.2f}% | {profit_drawdown_ratio:.2f} | {eval_result.get('sharpe_ratio', 0):.2f} | {days_until_rebalance} |\n"
            
            # 添加失败配置信息
            failed_results = [r for r in all_results if not r.get('success', False)]
            if failed_results:
                content += "\n---\n\n### ❌ 运行失败的配置\n\n"
                for result in failed_results:
                    content += f"- **{result['config_name']}**: {result.get('error', '未知错误')}\n"
            
        
            
            # 发送消息
            return self.send_markdown_message(content)
            
        except Exception as e:
            print(f"构建多配置汇总通知消息时出错: {str(e)}")
            return False

    def send_alarm_notification(self, selection_results, config, capital_growth=None, holdings_df=None, fund_data=None):
        """
        发送 Alarm 通知（实盘持仓和调仓建议）

        Parameters:
        selection_results (dict): 选基结果
        config (module): 配置信息
        capital_growth (pd.DataFrame): 资金曲线数据
        holdings_df (pd.DataFrame): 持仓数据
        fund_data (dict): 预加载的基金数据（可选，传入时跳过 HDF5 加载）

        Returns:
        bool: 是否发送成功
        """
        try:
            backtest_name = getattr(config, 'backtest_name', '基金轮动策略')
            holding_period = getattr(config, 'holding_period', 10)
            max_holding_count = getattr(config, 'max_holding_count', 5)
            initial_usdt = getattr(config, 'initial_usdt', 10000)

            if fund_data is None:
                fund_data = {}
                fund_path = config.data_config.get('fund_path', 'data/fund-in-candle-csv')
                fund_data_file = os.path.join(fund_path, 'cache', 'fund_data_with_factors.h5')
                if os.path.exists(fund_data_file):
                    try:
                        with pd.HDFStore(fund_data_file, mode='r') as store:
                            for key in store.keys():
                                fund_code = key.strip('/')
                                fund_data[fund_code] = store[key]
                    except Exception as e:
                        print(f"读取基金数据文件失败: {str(e)}")

            content = f"""## {backtest_name} - 实盘信号通知

**通知时间**: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}

---
"""

            last_rebalance_info = selection_results.get('last_rebalance_info', {})
            holdings_detail = last_rebalance_info.get('holdings_detail', {})

            # 检查当前是否空仓：capital_growth 最后一天的 holdings 为空列表
            is_empty_position = False
            if capital_growth is not None and not capital_growth.empty and 'holdings' in capital_growth.columns:
                last_holdings = capital_growth['holdings'].iloc[-1]
                if isinstance(last_holdings, list) and len(last_holdings) == 0:
                    is_empty_position = True
                    last_data_date_ts = pd.Timestamp(capital_growth['date'].iloc[-1]) if 'date' in capital_growth.columns else None
                    content += f"""### ⚠️ 当前空仓

**空仓日期**: {last_data_date_ts.strftime('%Y-%m-%d') if last_data_date_ts is not None else '未知'}

> 选基条件未筛选出符合条件的基金，当前已清仓转为现金。
> 下次调仓日将重新选基。

"""
                elif holdings_df is not None and not holdings_df.empty:
                    latest_date = holdings_df['date'].max()
                    latest_holdings = holdings_df[holdings_df['date'] == latest_date]
                    latest_holdings = latest_holdings[latest_holdings['fund_code'] != '']

                    if not latest_holdings.empty:
                        content += f"""### 🏦 当前持仓

**持仓日期**: {pd.Timestamp(latest_date).strftime('%Y-%m-%d') if hasattr(latest_date, 'strftime') else str(latest_date)}

| 基金代码 | 基金名称 | 收盘价 | 持仓股数 | 前日涨跌幅 |
|----------|----------|--------|----------|------------|
"""

                        for _, row in latest_holdings.iterrows():
                            fund_code = row['fund_code']
                            fund_name = row.get('fund_name', fund_code)

                            close_price_str = '-'
                            daily_change = '-'
                            shares = '-'
                            
                            if fund_code in fund_data:
                                df = fund_data[fund_code]
                                if not df.empty and 'close' in df.columns and 'date' in df.columns:
                                    df_sorted = df.sort_values('date').reset_index(drop=True)
                                    last_idx = len(df_sorted) - 1
                                    close_price = df_sorted['close'].iloc[last_idx]
                                    close_price_str = f"{close_price:.3f}"
                                    if last_idx >= 1:
                                        prev_close = df_sorted['close'].iloc[last_idx - 1]
                                        if prev_close > 0:
                                            daily_change = f"{(close_price / prev_close - 1) * 100:.2f}%"

                            if fund_code in holdings_detail:
                                detail = holdings_detail[fund_code]
                                shares = int(detail.get('shares', 0)) if detail.get('shares') else '-'

                            content += f"| {fund_code} | {fund_name} | {close_price_str} | {shares} | {daily_change} |\n"
            elif holdings_df is not None and not holdings_df.empty:
                latest_date = holdings_df['date'].max()
                latest_holdings = holdings_df[holdings_df['date'] == latest_date]
                latest_holdings = latest_holdings[latest_holdings['fund_code'] != '']

                if not latest_holdings.empty:
                    content += f"""### 🏦 当前持仓

**持仓日期**: {pd.Timestamp(latest_date).strftime('%Y-%m-%d') if hasattr(latest_date, 'strftime') else str(latest_date)}

| 基金代码 | 基金名称 | 收盘价 | 持仓股数 | 前日涨跌幅 |
|----------|----------|--------|----------|------------|
"""

                    for _, row in latest_holdings.iterrows():
                        fund_code = row['fund_code']
                        fund_name = row.get('fund_name', fund_code)

                        close_price_str = '-'
                        daily_change = '-'
                        shares = '-'
                        
                        if fund_code in fund_data:
                            df = fund_data[fund_code]
                            if not df.empty and 'close' in df.columns and 'date' in df.columns:
                                df_sorted = df.sort_values('date').reset_index(drop=True)
                                last_idx = len(df_sorted) - 1
                                close_price = df_sorted['close'].iloc[last_idx]
                                close_price_str = f"{close_price:.3f}"
                                if last_idx >= 1:
                                    prev_close = df_sorted['close'].iloc[last_idx - 1]
                                    if prev_close > 0:
                                        daily_change = f"{(close_price / prev_close - 1) * 100:.2f}%"

                        if fund_code in holdings_detail:
                            detail = holdings_detail[fund_code]
                            shares = int(detail.get('shares', 0)) if detail.get('shares') else '-'

                        content += f"| {fund_code} | {fund_name} | {close_price_str} | {shares} | {daily_change} |\n"

            last_rebalance_date = selection_results.get('last_rebalance_date', None)
            if last_rebalance_date:
                if hasattr(last_rebalance_date, 'strftime'):
                    last_rebalance_str = last_rebalance_date.strftime('%Y-%m-%d')
                else:
                    last_rebalance_str = str(last_rebalance_date)

                total_period_days = holding_period

                # MC-6 修复: 显式初始化 last_data_date，避免用 dir() 检查变量存在性（反模式）
                last_data_date = None

                last_rebalance_ts = pd.Timestamp(last_rebalance_date)
                today = pd.Timestamp(datetime.now().date())

                if capital_growth is not None and not capital_growth.empty and 'current_period_days' in capital_growth.columns and 'total_period_days' in capital_growth.columns:
                    total_period_days = int(capital_growth['total_period_days'].iloc[-1])
                    last_data_date = pd.Timestamp(capital_growth['date'].iloc[-1])

                    if last_data_date >= today:
                        days_since_rebalance = int(capital_growth['current_period_days'].iloc[-1])
                    else:
                        trading_dates = set()
                        for symbol, df in fund_data.items():
                            if 'date' in df.columns:
                                trading_dates.update(df['date'].tolist())
                        trading_dates = sorted(trading_dates)
                        days_since_rebalance = len([d for d in trading_dates if last_rebalance_ts < pd.Timestamp(d) <= today])
                        days_since_rebalance = days_since_rebalance % total_period_days if days_since_rebalance >= total_period_days else days_since_rebalance
                else:
                    try:
                        trading_dates = set()
                        for symbol, df in fund_data.items():
                            if 'date' in df.columns:
                                trading_dates.update(df['date'].tolist())
                        trading_dates = sorted(trading_dates)
                        days_since_rebalance = len([d for d in trading_dates if last_rebalance_ts < pd.Timestamp(d) <= today])
                    except:
                        days_since_rebalance = 0

                days_until_rebalance = max(0, total_period_days - days_since_rebalance)

                data_date_str = last_data_date.strftime('%Y-%m-%d') if last_data_date else last_rebalance_str
                data_stale = last_data_date is not None and last_data_date < today

                content += f"""
---

### 📊 调仓状态

- **上次调仓日期**: {last_rebalance_str}
- **已持仓天数**: {days_since_rebalance} 个交易日
- **持仓周期**: {total_period_days} 个交易日
- **距下次调仓**: {days_until_rebalance} 个交易日
- **数据截止日期**: {data_date_str}{" ⚠️ 数据可能未更新" if data_stale else ""}
"""

                # C12 修复: total_period_days 可能为 0（holding_period=0 配置错误），避免除零
                progress = min(100, days_since_rebalance / total_period_days * 100) if total_period_days else 0
                progress_bar_length = 15
                filled_length = int(round(progress_bar_length * progress / 100))
                progress_bar = '█' * filled_length + '░' * (progress_bar_length - filled_length)

                content += f"""
### 📈 持仓进度

**进度条**: {progress_bar} {progress:.1f}%
"""

            if capital_growth is not None and not capital_growth.empty:
                if 'capital' in capital_growth.columns:
                    current_capital = capital_growth['capital'].iloc[-1]
                    cumulative_return = capital_growth['cumulative_return'].iloc[-1] if 'cumulative_return' in capital_growth.columns else 0

                    content += f"""

### 💰 资金信息

- **当前资金**: ¥{current_capital:,.2f}
- **累计收益率**: {cumulative_return:.2f}%
"""

                    if len(capital_growth) >= 2 and 'daily_return' in capital_growth.columns:
                        last_daily_return = capital_growth['daily_return'].iloc[-1]
                        if not pd.isna(last_daily_return):
                            content += f"- **前日涨跌幅**: {last_daily_return * 100:.2f}%\n"

                    start_date = getattr(config, 'start_date', None)
                    if start_date:
                        try:
                            if isinstance(start_date, str):
                                start_dt = datetime.strptime(start_date, '%Y-%m-%d')
                            else:
                                start_dt = pd.Timestamp(start_date).to_pydatetime()
                            days_total = (datetime.now() - start_dt).days
                            if days_total > 0 and cumulative_return != 0:
                                annual_return = (1 + cumulative_return / 100) ** (365 / days_total) - 1
                                content += f"- **年化收益率**: {annual_return * 100:.2f}%\n"
                        except Exception as e:  # 修复 P1-02
                            logger.exception("计算年化收益率失败: %s", e)

                    if len(capital_growth) >= 5:
                        weekly_change = capital_growth['capital'].iloc[-1] / capital_growth['capital'].iloc[-min(5, len(capital_growth))] - 1 if len(capital_growth) >= 5 else 0
                        content += f"- **周涨跌幅**: {weekly_change*100:.2f}%\n"
                    
                    if len(capital_growth) >= 20:
                        monthly_change = capital_growth['capital'].iloc[-1] / capital_growth['capital'].iloc[-min(20, len(capital_growth))] - 1 if len(capital_growth) >= 20 else 0
                        content += f"- **月涨跌幅**: {monthly_change*100:.2f}%\n"

                    if len(capital_growth) > holding_period:
                        rolling_max = capital_growth['capital'].cummax()
                        drawdown = (capital_growth['capital'] - rolling_max) / rolling_max * 100
                        max_drawdown = drawdown.min()
                        content += f"- **最大回撤**: {max_drawdown:.2f}%\n"

            content += f"""

---
### ⚙️ 策略配置

- 持仓周期: {holding_period} 天
- 最大持仓数量: {max_holding_count} 只
- 初始资金: ¥{initial_usdt:,.0f}
"""

            return self.send_markdown_message(content)

        except Exception as e:
            print(f"构建Alarm通知消息时出错: {str(e)}")
            import traceback
            traceback.print_exc()
            return False
