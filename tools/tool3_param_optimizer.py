"""
参数迭代搜索程序
对holding_config参数和因子过滤规律进行单独迭代搜索，寻找最优参数组合
"""

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import matplotlib
import os
import sys
from datetime import datetime
from pathlib import Path
import warnings

from pandas.core.missing import F

warnings.filterwarnings('ignore')

# 添加项目根目录到Python路径
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

# 设置中文字体
matplotlib.rcParams['font.sans-serif'] = ['SimHei', 'Microsoft YaHei']
matplotlib.rcParams['axes.unicode_minus'] = False

# 导入必要的模块
import config
from program.step2_calculate_factors import calc_factors
from program.step3_select_fund import load_from_hdf, calculate_capital_growth
from program.step4_simulate_performance import evaluate_strategy_detailed

# ====================================================================================================
# 优化参数配置
# ====================================================================================================

# 1. 优化持仓周期
OPT_HOLDING_PERIOD = False
HOLDING_PERIOD_RANGE = range(3, 20, 1)

# 2. 优化最大持仓数量
OPT_MAX_HOLDING_COUNT = False
MAX_HOLDING_COUNT_RANGE = range(3, 11, 1)

# 3. 优化资金重新分配
OPT_REALLOCATE_FUNDS = False

# 4. 优化偏移天数
OPT_OFFSET_LIST = True
OFFSET_RANGE = range(0, 10, 1)

# 5. 优化前置过滤因子
OPT_PRE_FILTER = False
PRE_FILTER_CONFIG = {
    'factor_name': 'Vr',
    'param_range': [20],
    'rule_range': ['pct:<10', 'pct:<30', 'pct:<40', 'pct:<50', 'pct:<60', 'pct:<70', 'pct:<80'],
    'keep_condition_range': [False]
}

# 6. 优化筛选因子
OPT_SCREENING_FACTOR = False
SCREENING_FACTOR_CONFIG = {
    'factor_name': 'PctChange',
    'param_range': [1, 3, 5, 10],
    'weight_range': [0.1, 0.2, 0.3, 0.5, 0.8]
}

# 7. 优化后置过滤因子
OPT_POST_FILTER = False
POST_FILTER_CONFIG = {
    'factor_name': 'Bias',
    'param_range': [35],
    'rule_range': ['rank:<3', 'rank:<4', 'rank:<6', 'rank:<7', 'rank:<8'],
    'keep_condition_range': [False]
}

# ====================================================================================================

# 创建输出目录
program_name = 'test'
output_dir = f'data\参数调优结果\{program_name}'
os.makedirs(output_dir, exist_ok=True)

# ====================================================================================================


class ParameterOptimizer:
    """参数优化器"""
    
    def __init__(self, base_config):
        """
        初始化参数优化器
        
        Parameters:
        base_config (module): 基础配置模块
        """
        self.base_config = base_config
        self.results = []
        self.fund_data = None
        self.load_fund_data()
    
    def load_fund_data(self):
        """加载基金数据（从step3计算好的因子数据）"""
        fund_path = getattr(self.base_config, 'fund_path', 'data/fund-in-candle-csv')
        fund_data_file = os.path.join(fund_path, 'cache', 'fund_data_with_factors.h5')
        print(f"正在加载基金数据: {fund_data_file}")
        self.fund_data = load_from_hdf(fund_data_file)
        print(f"成功加载 {len(self.fund_data)} 只基金的数据")
    
    def _create_temp_config(self):
        """
        创建临时配置对象（避免使用deepcopy）
        
        Returns:
        TempConfig: 临时配置对象
        """
        class TempConfig:
            pass
        
        temp_config = TempConfig()

        # 复制基础配置的所有属性
        temp_config.holding_period = self.base_config.holding_period
        temp_config.max_holding_count = self.base_config.max_holding_count
        temp_config.reallocate_funds = self.base_config.reallocate_funds
        temp_config.offset_list = self.base_config.offset_list.copy() if hasattr(self.base_config, 'offset_list') else [0]
        temp_config.factor_config = {
            'screening_factors': self.base_config.factor_config.get('screening_factors', []).copy(),
            'pre_filter_factors': self.base_config.factor_config.get('pre_filter_factors', []).copy(),
            'post_filter_factors': self.base_config.factor_config.get('post_filter_factors', []).copy(),
        }
        temp_config.initial_usdt = self.base_config.initial_usdt
        temp_config.spot_c_rate = self.base_config.spot_c_rate
        temp_config.fund_path = getattr(self.base_config, 'fund_path', 'data/fund-in-candle-csv')
        temp_config.data_config = getattr(self.base_config, 'data_config', {'fund_path': temp_config.fund_path})
        temp_config.backtest_time_config = getattr(self.base_config, 'backtest_time_config', {})
        temp_config.min_shares = getattr(self.base_config, 'min_shares', 100)
        temp_config.enable_min_shares = getattr(self.base_config, 'enable_min_shares', True)
        temp_config.keep_holding_on_empty = getattr(self.base_config, 'keep_holding_on_empty', True)
        temp_config.backtest_name = getattr(self.base_config, 'backtest_name', '参数优化')

        return temp_config
    
    def run_backtest(self, config_params):
        """
        运行单次回测
        
        Parameters:
        config_params (dict): 配置参数
        
        Returns:
        dict: 回测结果
        """
        # 创建临时配置对象（不使用deepcopy，避免模块对象无法序列化的问题）
        temp_config = self._create_temp_config()
        
        # 更新配置参数
        for key, value in config_params.items():
            setattr(temp_config, key, value)
        
        # 运行回测
        try:
            capital_result = calculate_capital_growth(temp_config, offset=config_params.get('offset', 0))
            
            # 从元组中提取资金曲线DataFrame
            capital_df = capital_result[0] if isinstance(capital_result, tuple) else capital_result
            
            if capital_df.empty:
                return None
            
            # 评估策略表现
            performance_results = {'capital_curve': capital_df}
            evaluation_results = evaluate_strategy_detailed(performance_results['capital_curve'], None, temp_config, None, None)
            eval_result = evaluation_results['evaluation']
            
            # 提取关键指标
            result = {
                'config': config_params,
                'capital_curve': capital_df,
                'cumulative_net_value': eval_result['cumulative_net_value'],
                'annual_return': eval_result['annual_return'],
                'max_drawdown': eval_result['max_drawdown'],
                'sharpe_ratio': eval_result.get('sharpe_ratio', 0),
                'win_rate': eval_result['win_rate'],
                'profit_loss_ratio': eval_result['profit_loss_ratio'],
                'winning_periods': eval_result['winning_periods'],
                'losing_periods': eval_result['losing_periods'],
            }
            
            # 计算综合评分（年化收益/回撤比）
            if eval_result['max_drawdown'] != 0:
                result['score'] = eval_result['annual_return'] / abs(eval_result['max_drawdown'])
            else:
                result['score'] = eval_result['annual_return']
            
            return result
            
        except Exception as e:
            print(f"回测失败: {str(e)}")
            return None
    
    def optimize_holding_period(self, period_range):
        """
        优化持仓周期参数
        
        Parameters:
        period_range (list): 持仓周期范围，如 [3, 5, 7, 10, 15, 20]
        """
        print(f"\n{'='*80}")
        print(f"开始优化持仓周期参数 (holding_period)")
        print(f"搜索范围: {period_range}")
        print(f"{'='*80}")
        
        results = []
        
        for period in period_range:
            print(f"\n测试持仓周期: {period} 天")
            
            config_params = {
                'holding_period': period,
                'max_holding_count': self.base_config.max_holding_count,
                'reallocate_funds': self.base_config.reallocate_funds,
                'offset': self.base_config.offset_list[0] if self.base_config.offset_list else 0,
            }
            
            result = self.run_backtest(config_params)
            
            if result:
                results.append(result)
                print(f"  累计净值: {result['cumulative_net_value']:.2f}, "
                      f"年化收益: {result['annual_return']:.2f}%, "
                      f"最大回撤: {result['max_drawdown']:.2f}%, "
                      f"综合评分: {result['score']:.2f}")
        
        # 保存结果
        self.results.extend(results)
        
        # 绘制结果
        self._plot_holding_period_results(results)
        
        # 返回最优参数
        if results:
            best_result = max(results, key=lambda x: x['score'])
            print(f"\n最优持仓周期: {best_result['config']['holding_period']} 天")
            print(f"综合评分: {best_result['score']:.2f}")
            return best_result
        
        return None
    
    def optimize_max_holding_count(self, count_range):
        """
        优化最大持仓基金数量参数
        
        Parameters:
        count_range (list): 最大持仓数量范围，如 [3, 5, 8, 10, 15, 20]
        """
        print(f"\n{'='*80}")
        print(f"开始优化最大持仓基金数量参数 (max_holding_count)")
        print(f"搜索范围: {count_range}")
        print(f"{'='*80}")
        
        results = []
        
        for count in count_range:
            print(f"\n测试最大持仓数量: {count}")
            
            config_params = {
                'holding_period': self.base_config.holding_period,
                'max_holding_count': count,
                'reallocate_funds': self.base_config.reallocate_funds,
                'offset': self.base_config.offset_list[0] if self.base_config.offset_list else 0,
            }
            
            result = self.run_backtest(config_params)
            
            if result:
                results.append(result)
                print(f"  累计净值: {result['cumulative_net_value']:.2f}, "
                      f"年化收益: {result['annual_return']:.2f}%, "
                      f"最大回撤: {result['max_drawdown']:.2f}%, "
                      f"综合评分: {result['score']:.2f}")
        
        # 保存结果
        self.results.extend(results)
        
        # 绘制结果
        self._plot_max_holding_count_results(results)
        
        # 返回最优参数
        if results:
            best_result = max(results, key=lambda x: x['score'])
            print(f"\n最优最大持仓数量: {best_result['config']['max_holding_count']}")
            print(f"综合评分: {best_result['score']:.2f}")
            return best_result
        
        return None
    
    def optimize_reallocate_funds(self):
        """
        优化资金重新分配参数
        """
        print(f"\n{'='*80}")
        print(f"开始优化资金重新分配参数 (reallocate_funds)")
        print(f"{'='*80}")
        
        results = []
        
        for reallocate in [True, False]:
            print(f"\n测试资金重新分配: {'启用（满仓）' if reallocate else '禁用（部分仓位）'}")
            
            config_params = {
                'holding_period': self.base_config.holding_period,
                'max_holding_count': self.base_config.max_holding_count,
                'reallocate_funds': reallocate,
                'offset': self.base_config.offset_list[0] if self.base_config.offset_list else 0,
            }
            
            result = self.run_backtest(config_params)
            
            if result:
                results.append(result)
                print(f"  累计净值: {result['cumulative_net_value']:.2f}, "
                      f"年化收益: {result['annual_return']:.2f}%, "
                      f"最大回撤: {result['max_drawdown']:.2f}%, "
                      f"综合评分: {result['score']:.2f}")
        
        # 保存结果
        self.results.extend(results)
        
        # 绘制结果
        self._plot_reallocate_funds_results(results)
        
        # 返回最优参数
        if results:
            best_result = max(results, key=lambda x: x['score'])
            print(f"\n最优资金重新分配: {'启用（满仓）' if best_result['config']['reallocate_funds'] else '禁用（部分仓位）'}")
            print(f"综合评分: {best_result['score']:.2f}")
            return best_result
        
        return None
    
    def optimize_offset_list(self, offset_range):
        """
        优化调仓起始偏移天数参数
        
        Parameters:
        offset_range (list): 偏移天数范围，如 [0, 1, 2, 3, 4]
        """
        print(f"\n{'='*80}")
        print(f"开始优化调仓起始偏移天数参数 (offset_list)")
        print(f"搜索范围: {offset_range}")
        print(f"{'='*80}")
        
        results = []
        
        for offset in offset_range:
            print(f"\n测试偏移天数: {offset}")
            
            config_params = {
                'holding_period': self.base_config.holding_period,
                'max_holding_count': self.base_config.max_holding_count,
                'reallocate_funds': self.base_config.reallocate_funds,
                'offset': offset,
            }
            
            result = self.run_backtest(config_params)
            
            if result:
                results.append(result)
                print(f"  累计净值: {result['cumulative_net_value']:.2f}, "
                      f"年化收益: {result['annual_return']:.2f}%, "
                      f"最大回撤: {result['max_drawdown']:.2f}%, "
                      f"综合评分: {result['score']:.2f}")
        
        # 保存结果
        self.results.extend(results)
        
        # 绘制结果
        self._plot_offset_list_results(results)
        
        # 返回最优参数
        if results:
            best_result = max(results, key=lambda x: x['score'])
            print(f"\n最优偏移天数: {best_result['config']['offset']}")
            print(f"综合评分: {best_result['score']:.2f}")
            return best_result
        
        return None
    
    def optimize_pre_filter_factor(self, factor_name, param_range, rule_range, keep_condition_range):
        """
        优化前置过滤因子参数
        
        Parameters:
        factor_name (str): 因子名称
        param_range (list): 因子参数范围
        rule_range (list): 过滤规则范围
        keep_condition_range (list): keep_condition范围
        """
        print(f"\n{'='*80}")
        print(f"开始优化前置过滤因子: {factor_name}")
        print(f"参数范围: {param_range}")
        print(f"规则范围: {rule_range}")
        print(f"Keep条件范围: {keep_condition_range}")
        print(f"{'='*80}")
        
        results = []
        
        for param in param_range:
            for rule in rule_range:
                for keep_condition in keep_condition_range:
                    print(f"\n测试参数组合: param={param}, rule={rule}, keep={keep_condition}")
                    
                    # 更新前置过滤因子配置
                    temp_config = self._create_temp_config()
                    temp_config.factor_config['pre_filter_factors'] = [
                        (factor_name, param, rule, keep_condition)
                    ]
                    
                    config_params = {
                        'holding_period': temp_config.holding_period,
                        'max_holding_count': temp_config.max_holding_count,
                        'reallocate_funds': temp_config.reallocate_funds,
                        'offset': temp_config.offset_list[0] if temp_config.offset_list else 0,
                        'factor_config': temp_config.factor_config,
                    }
                    
                    result = self.run_backtest(config_params)
                    
                    if result:
                        results.append(result)
                        print(f"  累计净值: {result['cumulative_net_value']:.2f}, "
                              f"年化收益: {result['annual_return']:.2f}%, "
                              f"最大回撤: {result['max_drawdown']:.2f}%, "
                              f"综合评分: {result['score']:.2f}")
        
        # 保存结果
        self.results.extend(results)
        
        # 绘制结果
        self._plot_pre_filter_results(results, factor_name)
        
        # 返回最优参数
        if results:
            best_result = max(results, key=lambda x: x['score'])
            print(f"\n最优前置过滤因子参数: {factor_name}")
            print(f"综合评分: {best_result['score']:.2f}")
            return best_result
        
        return None
    
    def optimize_screening_factor(self, factor_name, param_range, weight_range):
        """
        优化筛选因子参数
        
        Parameters:
        factor_name (str): 因子名称
        param_range (list): 因子参数范围
        weight_range (list): 因子权重范围
        """
        print(f"\n{'='*80}")
        print(f"开始优化筛选因子: {factor_name}")
        print(f"参数范围: {param_range}")
        print(f"权重范围: {weight_range}")
        print(f"{'='*80}")
        
        results = []
        
        for param in param_range:
            for weight in weight_range:
                print(f"\n测试参数组合: param={param}, weight={weight}")
                
                # 更新筛选因子配置
                temp_config = self._create_temp_config()
                temp_config.factor_config['screening_factors'] = [
                    (factor_name, False, param, weight)
                ]
                
                config_params = {
                    'holding_period': temp_config.holding_period,
                    'max_holding_count': temp_config.max_holding_count,
                    'reallocate_funds': temp_config.reallocate_funds,
                    'offset': temp_config.offset_list[0] if temp_config.offset_list else 0,
                    'factor_config': temp_config.factor_config,
                }
                
                result = self.run_backtest(config_params)
                
                if result:
                    results.append(result)
                    print(f"  累计净值: {result['cumulative_net_value']:.2f}, "
                          f"年化收益: {result['annual_return']:.2f}%, "
                          f"最大回撤: {result['max_drawdown']:.2f}%, "
                          f"综合评分: {result['score']:.2f}")
        
        # 保存结果
        self.results.extend(results)
        
        # 绘制结果
        self._plot_screening_factor_results(results, factor_name)
        
        # 返回最优参数
        if results:
            best_result = max(results, key=lambda x: x['score'])
            print(f"\n最优筛选因子参数: {factor_name}")
            print(f"综合评分: {best_result['score']:.2f}")
            return best_result
        
        return None
    
    def optimize_post_filter_factor(self, factor_name, param_range, rule_range, keep_condition_range):
        """
        优化后置过滤因子参数
        
        Parameters:
        factor_name (str): 因子名称
        param_range (list): 因子参数范围
        rule_range (list): 过滤规则范围
        keep_condition_range (list): keep_condition范围
        """
        print(f"\n{'='*80}")
        print(f"开始优化后置过滤因子: {factor_name}")
        print(f"参数范围: {param_range}")
        print(f"规则范围: {rule_range}")
        print(f"Keep条件范围: {keep_condition_range}")
        print(f"{'='*80}")
        
        results = []
        
        for param in param_range:
            for rule in rule_range:
                for keep_condition in keep_condition_range:
                    print(f"\n测试参数组合: param={param}, rule={rule}, keep={keep_condition}")
                    
                    # 更新后置过滤因子配置
                    temp_config = self._create_temp_config()
                    temp_config.factor_config['post_filter_factors'] = [
                        (factor_name, param, rule, keep_condition)
                    ]
                    
                    config_params = {
                        'holding_period': temp_config.holding_period,
                        'max_holding_count': temp_config.max_holding_count,
                        'reallocate_funds': temp_config.reallocate_funds,
                        'offset': temp_config.offset_list[0] if temp_config.offset_list else 0,
                        'factor_config': temp_config.factor_config,
                    }
                    
                    result = self.run_backtest(config_params)
                    
                    if result:
                        results.append(result)
                        print(f"  累计净值: {result['cumulative_net_value']:.2f}, "
                              f"年化收益: {result['annual_return']:.2f}%, "
                              f"最大回撤: {result['max_drawdown']:.2f}%, "
                              f"综合评分: {result['score']:.2f}")
        
        # 保存结果
        self.results.extend(results)
        
        # 绘制结果
        self._plot_post_filter_results(results, factor_name)
        
        # 返回最优参数
        if results:
            best_result = max(results, key=lambda x: x['score'])
            print(f"\n最优后置过滤因子参数: {factor_name}")
            print(f"综合评分: {best_result['score']:.2f}")
            return best_result
        
        return None
    
    def _plot_holding_period_results(self, results):
        """绘制持仓周期优化结果"""
        if not results:
            return
        
        periods = [r['config']['holding_period'] for r in results]
        scores = [r['score'] for r in results]
        annual_returns = [r['annual_return'] for r in results]
        max_drawdowns = [abs(r['max_drawdown']) for r in results]
        
        fig = plt.figure(figsize=(18, 12))
        gs = fig.add_gridspec(3, 2, height_ratios=[1, 1, 1.5])
        fig.suptitle('持仓周期优化结果', fontsize=16, fontweight='bold')
        
        # 综合评分
        ax1 = fig.add_subplot(gs[0, 0])
        ax1.bar(periods, scores, color='steelblue', alpha=0.7)
        ax1.set_xlabel('持仓周期（天）')
        ax1.set_ylabel('综合评分')
        ax1.set_title('综合评分 vs 持仓周期')
        ax1.grid(True, alpha=0.3)
        
        # 年化收益率
        ax2 = fig.add_subplot(gs[0, 1])
        ax2.bar(periods, annual_returns, color='green', alpha=0.7)
        ax2.set_xlabel('持仓周期（天）')
        ax2.set_ylabel('年化收益率 (%)')
        ax2.set_title('年化收益率 vs 持仓周期')
        ax2.grid(True, alpha=0.3)
        
        # 最大回撤
        ax3 = fig.add_subplot(gs[1, 0])
        ax3.bar(periods, max_drawdowns, color='red', alpha=0.7)
        ax3.set_xlabel('持仓周期（天）')
        ax3.set_ylabel('最大回撤 (%)')
        ax3.set_title('最大回撤 vs 持仓周期')
        ax3.grid(True, alpha=0.3)
        
        # 收益回撤比
        profit_drawdown_ratio = [r['annual_return'] / abs(r['max_drawdown']) if r['max_drawdown'] != 0 else 0 for r in results]
        ax4 = fig.add_subplot(gs[1, 1])
        ax4.bar(periods, profit_drawdown_ratio, color='purple', alpha=0.7)
        ax4.set_xlabel('持仓周期（天）')
        ax4.set_ylabel('收益回撤比')
        ax4.set_title('收益回撤比 vs 持仓周期')
        ax4.grid(True, alpha=0.3)
        
        # 净值曲线
        ax5 = fig.add_subplot(gs[2, :])
        colors = plt.cm.tab10(np.linspace(0, 1, len(results)))
        for i, result in enumerate(results):
            capital_curve = result['capital_curve']
            period = result['config']['holding_period']
            net_value = capital_curve['capital'].values / capital_curve['capital'].iloc[0]
            dates = capital_curve['date'].values
            ax5.plot(dates, net_value, label=f'持仓周期={period}天', color=colors[i], linewidth=2)
        
        ax5.set_xlabel('日期')
        ax5.set_ylabel('净值')
        ax5.set_title('各参数净值曲线对比')
        ax5.legend(loc='best', fontsize=9)
        ax5.grid(True, alpha=0.3)
        ax5.tick_params(axis='x', rotation=45)
        
        plt.tight_layout()
        
        timestamp = datetime.now().strftime('%Y%m%d_%H%M%S')
        filename = f'param_search_holding_period_{timestamp}.png'
        filepath = os.path.join(output_dir, filename)
        plt.savefig(filepath, dpi=300, bbox_inches='tight')
        print(f"\n图表已保存到: {filepath}")
        plt.close()
    
    def _plot_max_holding_count_results(self, results):
        """绘制最大持仓数量优化结果"""
        if not results:
            return
        
        counts = [r['config']['max_holding_count'] for r in results]
        scores = [r['score'] for r in results]
        annual_returns = [r['annual_return'] for r in results]
        max_drawdowns = [abs(r['max_drawdown']) for r in results]
        
        fig = plt.figure(figsize=(18, 12))
        gs = fig.add_gridspec(3, 2, height_ratios=[1, 1, 1.5])
        fig.suptitle('最大持仓数量优化结果', fontsize=16, fontweight='bold')
        
        # 综合评分
        ax1 = fig.add_subplot(gs[0, 0])
        ax1.bar(counts, scores, color='steelblue', alpha=0.7)
        ax1.set_xlabel('最大持仓数量')
        ax1.set_ylabel('综合评分')
        ax1.set_title('综合评分 vs 最大持仓数量')
        ax1.grid(True, alpha=0.3)
        
        # 年化收益率
        ax2 = fig.add_subplot(gs[0, 1])
        ax2.bar(counts, annual_returns, color='green', alpha=0.7)
        ax2.set_xlabel('最大持仓数量')
        ax2.set_ylabel('年化收益率 (%)')
        ax2.set_title('年化收益率 vs 最大持仓数量')
        ax2.grid(True, alpha=0.3)
        
        # 最大回撤
        ax3 = fig.add_subplot(gs[1, 0])
        ax3.bar(counts, max_drawdowns, color='red', alpha=0.7)
        ax3.set_xlabel('最大持仓数量')
        ax3.set_ylabel('最大回撤 (%)')
        ax3.set_title('最大回撤 vs 最大持仓数量')
        ax3.grid(True, alpha=0.3)
        
        # 收益回撤比
        profit_drawdown_ratio = [r['annual_return'] / abs(r['max_drawdown']) if r['max_drawdown'] != 0 else 0 for r in results]
        ax4 = fig.add_subplot(gs[1, 1])
        ax4.bar(counts, profit_drawdown_ratio, color='purple', alpha=0.7)
        ax4.set_xlabel('最大持仓数量')
        ax4.set_ylabel('收益回撤比')
        ax4.set_title('收益回撤比 vs 最大持仓数量')
        ax4.grid(True, alpha=0.3)
        
        # 净值曲线
        ax5 = fig.add_subplot(gs[2, :])
        colors = plt.cm.tab10(np.linspace(0, 1, len(results)))
        for i, result in enumerate(results):
            capital_curve = result['capital_curve']
            count = result['config']['max_holding_count']
            net_value = capital_curve['capital'].values / capital_curve['capital'].iloc[0]
            dates = capital_curve['date'].values
            ax5.plot(dates, net_value, label=f'持仓数量={count}', color=colors[i], linewidth=2)
        
        ax5.set_xlabel('日期')
        ax5.set_ylabel('净值')
        ax5.set_title('各参数净值曲线对比')
        ax5.legend(loc='best', fontsize=9)
        ax5.grid(True, alpha=0.3)
        ax5.tick_params(axis='x', rotation=45)
        
        plt.tight_layout()
        
        timestamp = datetime.now().strftime('%Y%m%d_%H%M%S')
        filename = f'param_search_max_holding_count_{timestamp}.png'
        filepath = os.path.join(output_dir, filename)
        plt.savefig(filepath, dpi=300, bbox_inches='tight')
        print(f"\n图表已保存到: {filepath}")
        plt.close()
    
    def _plot_reallocate_funds_results(self, results):
        """绘制资金重新分配优化结果"""
        if not results:
            return
        
        labels = ['启用（满仓）' if r['config']['reallocate_funds'] else '禁用（部分仓位）' for r in results]
        scores = [r['score'] for r in results]
        annual_returns = [r['annual_return'] for r in results]
        max_drawdowns = [abs(r['max_drawdown']) for r in results]
        
        fig = plt.figure(figsize=(18, 12))
        gs = fig.add_gridspec(3, 2, height_ratios=[1, 1, 1.5])
        fig.suptitle('资金重新分配优化结果', fontsize=16, fontweight='bold')
        
        # 综合评分
        ax1 = fig.add_subplot(gs[0, 0])
        ax1.bar(labels, scores, color='steelblue', alpha=0.7)
        ax1.set_ylabel('综合评分')
        ax1.set_title('综合评分对比')
        ax1.grid(True, alpha=0.3)
        
        # 年化收益率
        ax2 = fig.add_subplot(gs[0, 1])
        ax2.bar(labels, annual_returns, color='green', alpha=0.7)
        ax2.set_ylabel('年化收益率 (%)')
        ax2.set_title('年化收益率对比')
        ax2.grid(True, alpha=0.3)
        
        # 最大回撤
        ax3 = fig.add_subplot(gs[1, 0])
        ax3.bar(labels, max_drawdowns, color='red', alpha=0.7)
        ax3.set_ylabel('最大回撤 (%)')
        ax3.set_title('最大回撤对比')
        ax3.grid(True, alpha=0.3)
        
        # 收益回撤比
        profit_drawdown_ratio = [r['annual_return'] / abs(r['max_drawdown']) if r['max_drawdown'] != 0 else 0 for r in results]
        ax4 = fig.add_subplot(gs[1, 1])
        ax4.bar(labels, profit_drawdown_ratio, color='purple', alpha=0.7)
        ax4.set_ylabel('收益回撤比')
        ax4.set_title('收益回撤比对比')
        ax4.grid(True, alpha=0.3)
        
        # 净值曲线
        ax5 = fig.add_subplot(gs[2, :])
        colors = plt.cm.tab10(np.linspace(0, 1, len(results)))
        for i, result in enumerate(results):
            capital_curve = result['capital_curve']
            label = labels[i]
            net_value = capital_curve['capital'].values / capital_curve['capital'].iloc[0]
            dates = capital_curve['date'].values
            ax5.plot(dates, net_value, label=label, color=colors[i], linewidth=2)
        
        ax5.set_xlabel('日期')
        ax5.set_ylabel('净值')
        ax5.set_title('各参数净值曲线对比')
        ax5.legend(loc='best', fontsize=9)
        ax5.grid(True, alpha=0.3)
        ax5.tick_params(axis='x', rotation=45)
        
        plt.tight_layout()
        
        timestamp = datetime.now().strftime('%Y%m%d_%H%M%S')
        filename = f'param_search_reallocate_funds_{timestamp}.png'
        filepath = os.path.join(output_dir, filename)
        plt.savefig(filepath, dpi=300, bbox_inches='tight')
        print(f"\n图表已保存到: {filepath}")
        plt.close()
    
    def _plot_offset_list_results(self, results):
        """绘制偏移天数优化结果"""
        if not results:
            return
        
        offsets = [r['config']['offset'] for r in results]
        scores = [r['score'] for r in results]
        annual_returns = [r['annual_return'] for r in results]
        max_drawdowns = [abs(r['max_drawdown']) for r in results]
        
        fig = plt.figure(figsize=(18, 12))
        gs = fig.add_gridspec(3, 2, height_ratios=[1, 1, 1.5])
        fig.suptitle('调仓起始偏移天数优化结果', fontsize=16, fontweight='bold')
        
        # 综合评分
        ax1 = fig.add_subplot(gs[0, 0])
        ax1.bar(offsets, scores, color='steelblue', alpha=0.7)
        ax1.set_xlabel('偏移天数')
        ax1.set_ylabel('综合评分')
        ax1.set_title('综合评分 vs 偏移天数')
        ax1.grid(True, alpha=0.3)
        
        # 年化收益率
        ax2 = fig.add_subplot(gs[0, 1])
        ax2.bar(offsets, annual_returns, color='green', alpha=0.7)
        ax2.set_xlabel('偏移天数')
        ax2.set_ylabel('年化收益率 (%)')
        ax2.set_title('年化收益率 vs 偏移天数')
        ax2.grid(True, alpha=0.3)
        
        # 最大回撤
        ax3 = fig.add_subplot(gs[1, 0])
        ax3.bar(offsets, max_drawdowns, color='red', alpha=0.7)
        ax3.set_xlabel('偏移天数')
        ax3.set_ylabel('最大回撤 (%)')
        ax3.set_title('最大回撤 vs 偏移天数')
        ax3.grid(True, alpha=0.3)
        
        # 收益回撤比
        profit_drawdown_ratio = [r['annual_return'] / abs(r['max_drawdown']) if r['max_drawdown'] != 0 else 0 for r in results]
        ax4 = fig.add_subplot(gs[1, 1])
        ax4.bar(offsets, profit_drawdown_ratio, color='purple', alpha=0.7)
        ax4.set_xlabel('偏移天数')
        ax4.set_ylabel('收益回撤比')
        ax4.set_title('收益回撤比 vs 偏移天数')
        ax4.grid(True, alpha=0.3)
        
        # 净值曲线
        ax5 = fig.add_subplot(gs[2, :])
        colors = plt.cm.tab10(np.linspace(0, 1, len(results)))
        for i, result in enumerate(results):
            capital_curve = result['capital_curve']
            offset = result['config']['offset']
            net_value = capital_curve['capital'].values / capital_curve['capital'].iloc[0]
            dates = capital_curve['date'].values
            ax5.plot(dates, net_value, label=f'偏移天数={offset}', color=colors[i], linewidth=2)
        
        ax5.set_xlabel('日期')
        ax5.set_ylabel('净值')
        ax5.set_title('各参数净值曲线对比')
        ax5.legend(loc='best', fontsize=9)
        ax5.grid(True, alpha=0.3)
        ax5.tick_params(axis='x', rotation=45)
        
        plt.tight_layout()
        
        timestamp = datetime.now().strftime('%Y%m%d_%H%M%S')
        filename = f'param_search_offset_list_{timestamp}.png'
        filepath = os.path.join(output_dir, filename)
        plt.savefig(filepath, dpi=300, bbox_inches='tight')
        print(f"\n图表已保存到: {filepath}")
        plt.close()
    
    def _plot_pre_filter_results(self, results, factor_name):
        """绘制前置过滤因子优化结果"""
        if not results:
            return
        
        params = [r['config'].get('factor_config', {}).get('pre_filter_factors', [('', 0, '', True)])[0][1] for r in results]
        scores = [r['score'] for r in results]
        annual_returns = [r['annual_return'] for r in results]
        max_drawdowns = [abs(r['max_drawdown']) for r in results]
        
        fig, axes = plt.subplots(2, 2, figsize=(14, 10))
        fig.suptitle(f'前置过滤因子优化结果 - {factor_name}', fontsize=16, fontweight='bold')
        
        # 综合评分
        axes[0, 0].bar(range(len(params)), scores, color='steelblue', alpha=0.7)
        axes[0, 0].set_xlabel('参数组合')
        axes[0, 0].set_ylabel('综合评分')
        axes[0, 0].set_title('综合评分 vs 参数组合')
        axes[0, 0].set_xticks(range(len(params)))
        axes[0, 0].set_xticklabels([str(p) for p in params], rotation=45)
        axes[0, 0].grid(True, alpha=0.3)
        
        # 年化收益率
        axes[0, 1].bar(range(len(params)), annual_returns, color='green', alpha=0.7)
        axes[0, 1].set_xlabel('参数组合')
        axes[0, 1].set_ylabel('年化收益率 (%)')
        axes[0, 1].set_title('年化收益率 vs 参数组合')
        axes[0, 1].set_xticks(range(len(params)))
        axes[0, 1].set_xticklabels([str(p) for p in params], rotation=45)
        axes[0, 1].grid(True, alpha=0.3)
        
        # 最大回撤
        axes[1, 0].bar(range(len(params)), max_drawdowns, color='red', alpha=0.7)
        axes[1, 0].set_xlabel('参数组合')
        axes[1, 0].set_ylabel('最大回撤 (%)')
        axes[1, 0].set_title('最大回撤 vs 参数组合')
        axes[1, 0].set_xticks(range(len(params)))
        axes[1, 0].set_xticklabels([str(p) for p in params], rotation=45)
        axes[1, 0].grid(True, alpha=0.3)
        
        # 收益回撤比
        profit_drawdown_ratio = [r['annual_return'] / abs(r['max_drawdown']) if r['max_drawdown'] != 0 else 0 for r in results]
        axes[1, 1].bar(range(len(params)), profit_drawdown_ratio, color='purple', alpha=0.7)
        axes[1, 1].set_xlabel('参数组合')
        axes[1, 1].set_ylabel('收益回撤比')
        axes[1, 1].set_title('收益回撤比 vs 参数组合')
        axes[1, 1].set_xticks(range(len(params)))
        axes[1, 1].set_xticklabels([str(p) for p in params], rotation=45)
        axes[1, 1].grid(True, alpha=0.3)
        
        plt.tight_layout()
        
        timestamp = datetime.now().strftime('%Y%m%d_%H%M%S')
        filename = f'param_search_pre_filter_{factor_name}_{timestamp}.png'
        filepath = os.path.join(output_dir, filename)
        plt.savefig(filepath, dpi=300, bbox_inches='tight')
        print(f"\n图表已保存到: {filepath}")
        plt.close()
    
    def _plot_screening_factor_results(self, results, factor_name):
        """绘制筛选因子优化结果"""
        if not results:
            return
        
        params = [r['config'].get('factor_config', {}).get('screening_factors', [('', False, 0, 0)])[0][2] for r in results]
        scores = [r['score'] for r in results]
        annual_returns = [r['annual_return'] for r in results]
        max_drawdowns = [abs(r['max_drawdown']) for r in results]
        
        fig, axes = plt.subplots(2, 2, figsize=(14, 10))
        fig.suptitle(f'筛选因子优化结果 - {factor_name}', fontsize=16, fontweight='bold')
        
        # 综合评分
        axes[0, 0].bar(range(len(params)), scores, color='steelblue', alpha=0.7)
        axes[0, 0].set_xlabel('参数组合')
        axes[0, 0].set_ylabel('综合评分')
        axes[0, 0].set_title('综合评分 vs 参数组合')
        axes[0, 0].set_xticks(range(len(params)))
        axes[0, 0].set_xticklabels([str(p) for p in params], rotation=45)
        axes[0, 0].grid(True, alpha=0.3)
        
        # 年化收益率
        axes[0, 1].bar(range(len(params)), annual_returns, color='green', alpha=0.7)
        axes[0, 1].set_xlabel('参数组合')
        axes[0, 1].set_ylabel('年化收益率 (%)')
        axes[0, 1].set_title('年化收益率 vs 参数组合')
        axes[0, 1].set_xticks(range(len(params)))
        axes[0, 1].set_xticklabels([str(p) for p in params], rotation=45)
        axes[0, 1].grid(True, alpha=0.3)
        
        # 最大回撤
        axes[1, 0].bar(range(len(params)), max_drawdowns, color='red', alpha=0.7)
        axes[1, 0].set_xlabel('参数组合')
        axes[1, 0].set_ylabel('最大回撤 (%)')
        axes[1, 0].set_title('最大回撤 vs 参数组合')
        axes[1, 0].set_xticks(range(len(params)))
        axes[1, 0].set_xticklabels([str(p) for p in params], rotation=45)
        axes[1, 0].grid(True, alpha=0.3)
        
        # 收益回撤比
        profit_drawdown_ratio = [r['annual_return'] / abs(r['max_drawdown']) if r['max_drawdown'] != 0 else 0 for r in results]
        axes[1, 1].bar(range(len(params)), profit_drawdown_ratio, color='purple', alpha=0.7)
        axes[1, 1].set_xlabel('参数组合')
        axes[1, 1].set_ylabel('收益回撤比')
        axes[1, 1].set_title('收益回撤比 vs 参数组合')
        axes[1, 1].set_xticks(range(len(params)))
        axes[1, 1].set_xticklabels([str(p) for p in params], rotation=45)
        axes[1, 1].grid(True, alpha=0.3)
        
        plt.tight_layout()
        
        timestamp = datetime.now().strftime('%Y%m%d_%H%M%S')
        filename = f'param_search_screening_factor_{factor_name}_{timestamp}.png'
        filepath = os.path.join(output_dir, filename)
        plt.savefig(filepath, dpi=300, bbox_inches='tight')
        print(f"\n图表已保存到: {filepath}")
        plt.close()
    
    def _plot_post_filter_results(self, results, factor_name):
        """绘制后置过滤因子优化结果"""
        if not results:
            return
        
        params = [r['config'].get('factor_config', {}).get('post_filter_factors', [('', 0, '', True)])[0][1] for r in results]
        scores = [r['score'] for r in results]
        annual_returns = [r['annual_return'] for r in results]
        max_drawdowns = [abs(r['max_drawdown']) for r in results]
        
        fig, axes = plt.subplots(2, 2, figsize=(14, 10))
        fig.suptitle(f'后置过滤因子优化结果 - {factor_name}', fontsize=16, fontweight='bold')
        
        # 综合评分
        axes[0, 0].bar(range(len(params)), scores, color='steelblue', alpha=0.7)
        axes[0, 0].set_xlabel('参数组合')
        axes[0, 0].set_ylabel('综合评分')
        axes[0, 0].set_title('综合评分 vs 参数组合')
        axes[0, 0].set_xticks(range(len(params)))
        axes[0, 0].set_xticklabels([str(p) for p in params], rotation=45)
        axes[0, 0].grid(True, alpha=0.3)
        
        # 年化收益率
        axes[0, 1].bar(range(len(params)), annual_returns, color='green', alpha=0.7)
        axes[0, 1].set_xlabel('参数组合')
        axes[0, 1].set_ylabel('年化收益率 (%)')
        axes[0, 1].set_title('年化收益率 vs 参数组合')
        axes[0, 1].set_xticks(range(len(params)))
        axes[0, 1].set_xticklabels([str(p) for p in params], rotation=45)
        axes[0, 1].grid(True, alpha=0.3)
        
        # 最大回撤
        axes[1, 0].bar(range(len(params)), max_drawdowns, color='red', alpha=0.7)
        axes[1, 0].set_xlabel('参数组合')
        axes[1, 0].set_ylabel('最大回撤 (%)')
        axes[1, 0].set_title('最大回撤 vs 参数组合')
        axes[1, 0].set_xticks(range(len(params)))
        axes[1, 0].set_xticklabels([str(p) for p in params], rotation=45)
        axes[1, 0].grid(True, alpha=0.3)
        
        # 收益回撤比
        profit_drawdown_ratio = [r['annual_return'] / abs(r['max_drawdown']) if r['max_drawdown'] != 0 else 0 for r in results]
        axes[1, 1].bar(range(len(params)), profit_drawdown_ratio, color='purple', alpha=0.7)
        axes[1, 1].set_xlabel('参数组合')
        axes[1, 1].set_ylabel('收益回撤比')
        axes[1, 1].set_title('收益回撤比 vs 参数组合')
        axes[1, 1].set_xticks(range(len(params)))
        axes[1, 1].set_xticklabels([str(p) for p in params], rotation=45)
        axes[1, 1].grid(True, alpha=0.3)
        
        plt.tight_layout()
        
        timestamp = datetime.now().strftime('%Y%m%d_%H%M%S')
        filename = f'param_search_post_filter_{factor_name}_{timestamp}.png'
        filepath = os.path.join(output_dir, filename)
        plt.savefig(filepath, dpi=300, bbox_inches='tight')
        print(f"\n图表已保存到: {filepath}")
        plt.close()
    
    def save_results_to_csv(self):
        """保存所有优化结果到CSV文件"""
        if not self.results:
            print("没有结果可保存")
            return
        
        timestamp = datetime.now().strftime('%Y%m%d_%H%M%S')
        csv_filename = f'param_search_results_{timestamp}.csv'
        csv_filepath = os.path.join(output_dir, csv_filename)
        
        # 准备数据
        data = []
        for result in self.results:
            row = {
                '参数类型': self._get_param_type(result['config']),
                '参数值': str(result['config']),
                '累计净值': result['cumulative_net_value'],
                '年化收益率(%)': result['annual_return'],
                '最大回撤(%)': result['max_drawdown'],
                '夏普比率': result['sharpe_ratio'],
                '胜率(%)': result['win_rate'],
                '盈亏收益比': result['profit_loss_ratio'],
                '盈利周期数': result['winning_periods'],
                '亏损周期数': result['losing_periods'],
                '综合评分': result['score'],
            }
            data.append(row)
        
        df = pd.DataFrame(data)
        df.to_csv(csv_filepath, index=False, encoding='utf-8-sig')
        print(f"\n结果已保存到: {csv_filepath}")
        
        return csv_filepath
    
    def _get_param_type(self, config):
        """获取参数类型"""
        if 'holding_period' in config and 'max_holding_count' in config:
            return 'holding_config'
        elif 'factor_config' in config:
            factor_config = config['factor_config']
            if factor_config.get('pre_filter_factors'):
                return f'pre_filter_{factor_config["pre_filter_factors"][0][0]}'
            elif factor_config.get('screening_factors'):
                return f'screening_factor_{factor_config["screening_factors"][0][0]}'
            elif factor_config.get('post_filter_factors'):
                return f'post_filter_{factor_config["post_filter_factors"][0][0]}'
        return 'unknown'
    
    def generate_report(self):
        """生成优化报告"""
        if not self.results:
            print("没有结果可生成报告")
            return
        
        timestamp = datetime.now().strftime('%Y%m%d_%H%M%S')
        report_filename = f'param_search_report_{timestamp}.txt'
        report_filepath = os.path.join(output_dir, report_filename)
        
        with open(report_filepath, 'w', encoding='utf-8') as f:
            f.write("="*80 + "\n")
            f.write("参数优化报告\n")
            f.write("="*80 + "\n\n")
            f.write(f"生成时间: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}\n\n")
            
            # 按参数类型分组
            param_types = {}
            for result in self.results:
                param_type = self._get_param_type(result['config'])
                if param_type not in param_types:
                    param_types[param_type] = []
                param_types[param_type].append(result)
            
            # 输出每个参数类型的最优结果
            for param_type, results_list in param_types.items():
                f.write("-"*80 + "\n")
                f.write(f"参数类型: {param_type}\n")
                f.write("-"*80 + "\n")
                
                # 按综合评分排序
                sorted_results = sorted(results_list, key=lambda x: x['score'], reverse=True)
                
                # 输出前5个最优结果
                for i, result in enumerate(sorted_results[:5], 1):
                    f.write(f"\n排名 {i}:\n")
                    f.write(f"  参数配置: {result['config']}\n")
                    f.write(f"  累计净值: {result['cumulative_net_value']:.4f}\n")
                    f.write(f"  年化收益率: {result['annual_return']:.2f}%\n")
                    f.write(f"  最大回撤: {result['max_drawdown']:.2f}%\n")
                    f.write(f"  夏普比率: {result['sharpe_ratio']:.4f}\n")
                    f.write(f"  胜率: {result['win_rate']:.2f}%\n")
                    f.write(f"  盈亏收益比: {result['profit_loss_ratio']:.2f}\n")
                    f.write(f"  综合评分: {result['score']:.4f}\n")
                
                f.write("\n")
            
            # 输出全局最优结果
            f.write("="*80 + "\n")
            f.write("全局最优结果\n")
            f.write("="*80 + "\n")
            best_result = max(self.results, key=lambda x: x['score'])
            f.write(f"参数配置: {best_result['config']}\n")
            f.write(f"累计净值: {best_result['cumulative_net_value']:.4f}\n")
            f.write(f"年化收益率: {best_result['annual_return']:.2f}%\n")
            f.write(f"最大回撤: {best_result['max_drawdown']:.2f}%\n")
            f.write(f"夏普比率: {best_result['sharpe_ratio']:.4f}\n")
            f.write(f"胜率: {best_result['win_rate']:.2f}%\n")
            f.write(f"盈亏收益比: {best_result['profit_loss_ratio']:.2f}\n")
            f.write(f"综合评分: {best_result['score']:.4f}\n")
        
        print(f"\n报告已保存到: {report_filepath}")
        
        return report_filepath


def main():
    """主函数"""
    print("="*80)
    print("参数迭代搜索程序")
    print("="*80)

    # 创建优化器
    optimizer = ParameterOptimizer(config)

    # 1. 优化持仓周期
    if OPT_HOLDING_PERIOD:
        optimizer.optimize_holding_period(HOLDING_PERIOD_RANGE)

    # 2. 优化最大持仓数量
    if OPT_MAX_HOLDING_COUNT:
        optimizer.optimize_max_holding_count(MAX_HOLDING_COUNT_RANGE)

    # 3. 优化资金重新分配
    if OPT_REALLOCATE_FUNDS:
        optimizer.optimize_reallocate_funds()

    # 4. 优化偏移天数
    if OPT_OFFSET_LIST:
        optimizer.optimize_offset_list(OFFSET_RANGE)

    # 5. 优化前置过滤因子
    if OPT_PRE_FILTER:
        optimizer.optimize_pre_filter_factor(
            factor_name=PRE_FILTER_CONFIG['factor_name'],
            param_range=PRE_FILTER_CONFIG['param_range'],
            rule_range=PRE_FILTER_CONFIG['rule_range'],
            keep_condition_range=PRE_FILTER_CONFIG['keep_condition_range']
        )

    # 6. 优化筛选因子
    if OPT_SCREENING_FACTOR:
        optimizer.optimize_screening_factor(
            factor_name=SCREENING_FACTOR_CONFIG['factor_name'],
            param_range=SCREENING_FACTOR_CONFIG['param_range'],
            weight_range=SCREENING_FACTOR_CONFIG['weight_range']
        )

    # 7. 优化后置过滤因子
    if OPT_POST_FILTER:
        optimizer.optimize_post_filter_factor(
            factor_name=POST_FILTER_CONFIG['factor_name'],
            param_range=POST_FILTER_CONFIG['param_range'],
            rule_range=POST_FILTER_CONFIG['rule_range'],
            keep_condition_range=POST_FILTER_CONFIG['keep_condition_range']
        )
    
    # 保存结果
    print("\n" + "="*80)
    print("保存优化结果")
    print("="*80)
    optimizer.save_results_to_csv()
    optimizer.generate_report()
    
    print("\n" + "="*80)
    print("参数优化完成")
    print("="*80)


if __name__ == '__main__':
    main()
