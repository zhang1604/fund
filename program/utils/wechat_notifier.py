import requests
import json
from datetime import datetime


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
                print("✅ 企业微信消息发送成功")
                return True
            else:
                print(f"❌ 企业微信消息发送失败: {result.get('errmsg')}")
                return False
        except Exception as e:
            print(f"❌ 发送企业微信消息时出错: {str(e)}")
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
                print("✅ 企业微信消息发送成功")
                return True
            else:
                print(f"❌ 企业微信消息发送失败: {result.get('errmsg')}")
                return False
        except Exception as e:
            print(f"❌ 发送企业微信消息时出错: {str(e)}")
            return False
    
    def send_backtest_notification(self, evaluation_results, holdings_df=None, config=None, capital_curve=None, last_rebalance_date=None):
        """
        发送回测结果通知到企业微信
        
        Parameters:
        evaluation_results (dict): 评估结果
        holdings_df (pd.DataFrame): 持仓数据
        config (module): 配置信息
        capital_curve (pd.DataFrame): 资金曲线数据，包含当前调仓周期和持仓天数信息
        last_rebalance_date (datetime): 上次调仓日期
        
        Returns:
        bool: 是否发送成功
        """
        try:
            eval_result = evaluation_results['evaluation']
            
            # 计算策略前一日的涨跌幅
            prev_day_change = '--'
            if capital_curve is not None and not capital_curve.empty and len(capital_curve) >= 2:
                prev_capital = capital_curve['capital'].iloc[-2]
                curr_capital = capital_curve['capital'].iloc[-1]
                if prev_capital != 0:
                    prev_day_change = f"{(curr_capital - prev_capital) / prev_capital * 100:.2f}%"
            
            # 获取backtest_name
            backtest_name = "基金轮动策略"  # 默认值
            if config is not None and hasattr(config, 'backtest_name'):
                backtest_name = config.backtest_name
            
            # 构建消息内容
            content = f"""## {backtest_name}回测结果通知
            
**回测时间**: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}

---

### 📊 策略表现

| 指标 | 数值 |
|------|------|
| 累积净值 | {eval_result['cumulative_net_value']:.2f} |
| 年化收益 | {eval_result['annual_return']:.2f}% |
| 最大回撤 | {eval_result['max_drawdown']:.2f}% |
| 年化收益/回撤比 | {eval_result['annual_return']/abs(eval_result['max_drawdown']):.2f} |
| 夏普比率 | {eval_result['sharpe_ratio']:.2f} |
| 胜率 | {eval_result['win_rate']:.2f}% |
| 盈亏收益比 | {eval_result['profit_loss_ratio']:.2f} |
| 单周期最大盈利 | {eval_result['max_profit']:.2f}% |
| 单周期最大亏损 | {eval_result['max_loss']:.2f}% |

---

### 📅 回撤信息

- 最大回撤开始时间: {eval_result['max_drawdown_start']}
- 最大回撤结束时间: {eval_result['max_drawdown_end']}

---

### 📈 交易统计
- 目前总资金: ¥{capital_curve['capital'].iloc[-1]:,.2f}
- 前日涨跌幅: {prev_day_change}
- 盈利周期数: {eval_result['winning_periods']}
- 亏损周期数: {eval_result['losing_periods']}
- 每周期平均收益: {eval_result['avg_return']:.2f}%
- 收益率标准差: {eval_result['std_dev']:.2f}%
"""
            
            # 添加最新持仓信息
            if holdings_df is not None and not holdings_df.empty:
                # 获取最新日期的持仓
                latest_date = holdings_df['date'].max()
                latest_holdings = holdings_df[holdings_df['date'] == latest_date]
                latest_holdings = latest_holdings[latest_holdings['fund_code'] != '']
                
                if not latest_holdings.empty:
                    content += "\n---\n\n### 🏦 最新持仓信息\n\n"
                    content += f"**持仓日期**: {latest_date.strftime('%Y-%m-%d')}\n\n"
                    content += "| 基金代码 | 基金名称 | 仓位 |\n"
                    content += "|----------|----------|------|\n"
                    
                    for _, row in latest_holdings.iterrows():
                        fund_code = row['fund_code']
                        fund_name = row.get('fund_name', fund_code)
                        weight = row['weight']
                        content += f"| {fund_code} | {fund_name} | {weight*100:.2f}% |\n"
            
            # 添加策略配置信息
            if config is not None:
                content += "\n---\n\n### ⚙️ 策略配置\n\n"
                content += f"- 持仓周期: {getattr(config, 'holding_period', 'N/A')}\n"
                content += f"- 最大持仓数量: {getattr(config, 'max_holding_count', 'N/A')}\n"
                content += f"- 资金重新分配: {'启用' if getattr(config, 'reallocate_funds', False) else '禁用'}\n"
                content += f"- 回测起始日期: {getattr(config, 'start_date', 'N/A')}\n"
                content += f"- 回测结束日期: {getattr(config, 'end_date', 'N/A')}\n"
            
            # 添加当前调仓周期和持仓天数信息
            if holdings_df is not None and not holdings_df.empty and capital_curve is not None and not capital_curve.empty:
                # 获取最新日期
                latest_date = holdings_df['date'].max()
                
                # 检查capital_curve是否包含周期信息
                if 'current_period_days' in capital_curve.columns and 'total_period_days' in capital_curve.columns:
                    # 获取最新的周期数据
                    latest_curve = capital_curve.iloc[-1]
                    current_period_days = latest_curve.get('current_period_days', 0) + 1
                    total_period_days = latest_curve.get('total_period_days', 1)
                    
                    # 计算进度百分比
                    progress = min(100, (current_period_days) / (total_period_days) * 100) if total_period_days > 0 else 0
                    
                    # 生成进度条（使用企业微信支持的Markdown格式）
                    progress_bar_length = 15
                    filled_length = int(round(progress_bar_length * progress / 100)) 
                    progress_bar = '█' * filled_length + '░' * (progress_bar_length - filled_length)
                    
                    content += f"\n---\n\n### 📊 当前调仓周期\n\n"
                    content += f"**当前日期**: {latest_date.strftime('%Y-%m-%d')}\n"
                    content += f"**上次调仓日期**: {last_rebalance_date.strftime('%Y-%m-%d') if last_rebalance_date else 'N/A'}\n"
                    content += f"**当前持仓{current_period_days}天/总持仓天数{total_period_days}天**\n"
                    content += f"**持仓进度**: {progress:.1f}%\n"
                    content += f"**进度条**: {progress_bar}\n"
            
            # 发送消息
            return self.send_markdown_message(content)
            
        except Exception as e:
            print(f"构建回测通知消息时出错: {str(e)}")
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

| 排名 | 配置名称 | 累积净值 | 年化收益 | 最大回撤 | 年化收益/回撤比 | 夏普比率 |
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
                profit_drawdown_ratio = annual_return / abs(max_drawdown) if max_drawdown != 0 else 0
                
                # 只保留config_name的最后5个字符
                short_config_name = config_name[-5:] if len(config_name) >= 5 else config_name
                content += f"| {i} | {short_config_name} | {eval_result.get('cumulative_net_value', 0):.2f} | {annual_return:.2f}% | {max_drawdown:.2f}% | {profit_drawdown_ratio:.2f} | {eval_result.get('sharpe_ratio', 0):.2f} |\n"
            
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
