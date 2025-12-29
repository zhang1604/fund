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
                print("企业微信消息发送成功")
                return True
            else:
                print(f"企业微信消息发送失败: {result.get('errmsg')}")
                return False
        except Exception as e:
            print(f"发送企业微信消息时出错: {str(e)}")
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
                print("企业微信消息发送成功")
                return True
            else:
                print(f"企业微信消息发送失败: {result.get('errmsg')}")
                return False
        except Exception as e:
            print(f"发送企业微信消息时出错: {str(e)}")
            return False
    
    def send_backtest_notification(self, evaluation_results, holdings_df=None, config=None):
        """
        发送回测结果通知到企业微信
        
        Parameters:
        evaluation_results (dict): 评估结果
        holdings_df (pd.DataFrame): 持仓数据
        config (module): 配置信息
        
        Returns:
        bool: 是否发送成功
        """
        try:
            eval_result = evaluation_results['evaluation']
            
            # 构建消息内容
            content = f"""## 基金轮动策略回测结果通知
            
**回测时间**: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}

---

### 📊 策略表现

| 指标 | 数值 |
|------|------|
| 累积净值 | {eval_result['cumulative_net_value']:.2f} |
| 年化收益 | {eval_result['annual_return']:.2f}% |
| 最大回撤 | {eval_result['max_drawdown']:.2f}% |
| 年化收益/回撤比 | {eval_result['annual_return']/abs(eval_result['max_drawdown']):.2f if eval_result['max_drawdown'] != 0 else 'N/A'}  |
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
            
            # 发送消息
            return self.send_markdown_message(content)
            
        except Exception as e:
            print(f"构建回测通知消息时出错: {str(e)}")
            return False
    
    def send_rebalance_notification(self, rebalance_date, selected_funds, total_capital, config=None):
        """
        发送调仓通知到企业微信
        
        Parameters:
        rebalance_date: 调仓日期
        selected_funds (list): 选中的基金列表，格式为 [{'symbol': 'xxx', 'name': 'xxx', 'weight': 0.1}, ...]
        total_capital (float): 总资金
        config (module): 配置信息
        
        Returns:
        bool: 是否发送成功
        """
        try:
            content = f"""## 基金轮动策略调仓通知
            
**调仓时间**: {rebalance_date.strftime('%Y-%m-%d %H:%M:%S')}

---

### 💰 资金信息

- 总资金: ¥{total_capital:,.2f}

---

### 🏦 调仓后的持仓

| 基金代码 | 基金名称 | 仓位 | 金额 |
|----------|----------|------|------|
"""
            
            for fund in selected_funds:
                fund_code = fund.get('symbol', 'N/A')
                fund_name = fund.get('name', fund_code)
                weight = fund.get('weight', 0)
                amount = total_capital * weight
                content += f"| {fund_code} | {fund_name} | {weight*100:.2f}% | ¥{amount:,.2f} |\n"
            
            content += f"\n**持仓数量**: {len(selected_funds)} 只基金\n"
            
            # 添加策略配置信息
            if config is not None:
                content += "\n---\n\n### ⚙️ 策略配置\n\n"
                content += f"- 持仓周期: {getattr(config, 'holding_period', 'N/A')}\n"
                content += f"- 最大持仓数量: {getattr(config, 'max_holding_count', 'N/A')}\n"
                content += f"- 资金重新分配: {'启用' if getattr(config, 'reallocate_funds', False) else '禁用'}\n"
            
            # 发送消息
            return self.send_markdown_message(content)
            
        except Exception as e:
            print(f"构建调仓通知消息时出错: {str(e)}")
            return False
