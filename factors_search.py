"""
简化的因子参数搜索
每次执行一个因子参数搜索，结果只绘制一个直方图
利用原策略的回测代码进行迭代
"""

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import os
import sys
from datetime import datetime
from tqdm import tqdm
import warnings
import copy
import contextlib
warnings.filterwarnings('ignore')

# 添加项目根目录到Python路径
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import config
from program.step1_prepare_data import prepare_data
from program.step2_calculate_factors import load_from_hdf, calc_factors
from program.step3_select_fund import select_funds
from program.step4_simulate_performance import evaluate_strategy_detailed

# 设置中文字体
plt.rcParams['font.sans-serif'] = ['SimHei', 'Arial Unicode MS', 'DejaVu Sans']
plt.rcParams['axes.unicode_minus'] = False


class SimpleFactorOptimizer:
    """
    简化的因子参数优化器
    利用原策略的回测代码进行迭代
    """
    
    def __init__(self, config, target_metric='sharpe_ratio', factor_type='screening'):
        """
        初始化优化器
        
        Parameters:
        config (module): 配置模块
        target_metric (str): 目标指标
        factor_type (str): 因子类型 ('screening', 'pre_filter', 'post_filter')
        """
        self.config = config
        self.target_metric = target_metric
        self.factor_type = factor_type
        
        # 创建输出目录
        self.output_dir = 'data/参数优化结果'
        os.makedirs(self.output_dir, exist_ok=True)
        
        # 保存原始配置
        self.original_config = {
            'screening_factors': copy.deepcopy(config.factor_config.get('screening_factors', [])),
            'pre_filter_factors': copy.deepcopy(config.factor_config.get('pre_filter_factors', [])),
            'post_filter_factors': copy.deepcopy(config.factor_config.get('post_filter_factors', [])),
        }
    
    def load_data(self):
        """
        加载数据
        
        Returns:
        dict: 基金数据字典
        """
        print("加载数据...")
        
        # 使用原策略的因子计算函数加载数据
        fund_data = calc_factors(self.config)
        
        print(f"数据加载完成")
        return fund_data
    
    def evaluate_single_factor(self, fund_data, factor_name, factor_param, filter_rule=None, keep_condition=None):
        """
        评估单个因子参数（利用原策略的回测代码）
        
        Parameters:
        fund_data (dict): 基金数据字典
        factor_name (str): 因子名称
        factor_param: 因子参数
        filter_rule (str): 过滤规则（仅对 pre_filter 和 post_filter 有效）
        keep_condition (bool): 保留条件（仅对 pre_filter 和 post_filter 有效）
            
        Returns:
        dict: 评估结果
        """
        print(f"\n{'='*80}")
        print(f"评估因子: {factor_name}, 参数: {factor_param}")
        if filter_rule:
            print(f"过滤规则: {filter_rule}")
        if keep_condition is not None:
            print(f"保留条件: {keep_condition}")
        print(f"{'='*80}")
        
        # 保存原始配置
        original_screening_factors = self.config.factor_config.get('screening_factors', []).copy()
        original_pre_filter = self.config.factor_config.get('pre_filter_factors', []).copy()
        original_post_filter = self.config.factor_config.get('post_filter_factors', []).copy()
        
        try:
            # 根据因子类型修改配置
            if self.factor_type == 'screening':
                # 筛选因子：格式 (因子名称, 排序方式, 因子参数, 因子权重)
                self.config.factor_config['screening_factors'] = [
                    (factor_name, False, factor_param, 1.0)
                ]
                # 清空前置过滤和后置过滤，避免干扰
                self.config.factor_config['pre_filter_factors'] = []
                self.config.factor_config['post_filter_factors'] = []
                
            elif self.factor_type == 'pre_filter':
                # 前置过滤因子：格式 (因子名称, 因子参数, 过滤规则, 是否保留满足条件的数据)
                if filter_rule is None or keep_condition is None:
                    raise ValueError("前置过滤因子需要提供 filter_rule 和 keep_condition 参数")
                self.config.factor_config['pre_filter_factors'] = [
                    (factor_name, factor_param, filter_rule, keep_condition)
                ]
                # 保持筛选因子和后置过滤不变
                # self.config.factor_config['screening_factors'] = original_screening_factors
                # self.config.factor_config['post_filter_factors'] = original_post_filter
                
            elif self.factor_type == 'post_filter':
                # 后置过滤因子：格式 (因子名称, 因子参数, 过滤规则, 是否保留满足条件的数据)
                if filter_rule is None or keep_condition is None:
                    raise ValueError("后置过滤因子需要提供 filter_rule 和 keep_condition 参数")
                self.config.factor_config['post_filter_factors'] = [
                    (factor_name, factor_param, filter_rule, keep_condition)
                ]
                # 保持筛选因子和前置过滤不变
                # self.config.factor_config['screening_factors'] = original_screening_factors
                # self.config.factor_config['pre_filter_factors'] = original_pre_filter
            
            # 重新计算因子（使用修改后的配置）
            print(f"重新计算因子 {factor_name} (参数={factor_param})...")
            fund_data_with_factors = calc_factors(self.config)
            
            # 使用原策略的选基金函数
            print("开始选基金...")
            selection_results = select_funds(self.config)
            
            # 检查是否成功获取资金曲线
            if selection_results and "capital_growth" in selection_results and selection_results["capital_growth"] is not None:
                capital_growth = selection_results["capital_growth"]
                holdings_df = selection_results.get("holdings", None)
                benchmark_data1 = selection_results.get("benchmark_data1", None)
                benchmark_data2 = selection_results.get("benchmark_data2", None)
                
                # 使用原策略的评估函数
                print("评估策略表现...")
                evaluation_results = evaluate_strategy_detailed(
                    capital_growth, 
                    holdings_df, 
                    self.config, 
                    benchmark_data1, 
                    benchmark_data2
                )
                
                eval_result = evaluation_results['evaluation']
                
                result = {
                    'factor_name': factor_name,
                    'factor_param': factor_param,
                    'score': eval_result.get(self.target_metric, 0),
                    'metrics': eval_result
                }
                
                print(f"\n评估完成: {factor_name} (参数={factor_param})")
                print(f"  {self.target_metric}: {eval_result.get(self.target_metric, 0):.4f}")
                print(f"  年化收益率: {eval_result.get('annual_return', 0):.2f}%")
                print(f"  最大回撤: {eval_result.get('max_drawdown', 0):.2f}%")
                print(f"  夏普比率: {eval_result.get('sharpe_ratio', 0):.4f}")
                print(f"  胜率: {eval_result.get('win_rate', 0):.2f}%")
                
                return result
            else:
                print("警告: 未能获取资金曲线数据")
                return None
            
        except Exception as e:
            print(f"评估过程中发生错误: {e}")
            import traceback
            traceback.print_exc()
            return None
            
        finally:
            # 恢复原始配置
            self.config.factor_config['screening_factors'] = original_screening_factors
            self.config.factor_config['pre_filter_factors'] = original_pre_filter
            self.config.factor_config['post_filter_factors'] = original_post_filter

    def search_factor_params(self, factor_name, param_values, fund_data=None, filter_rule=None, keep_condition=None):
        """
        搜索单个因子的最佳参数
        
        Parameters:
        factor_name (str): 因子名称
        param_values (list): 参数值列表
        fund_data (dict): 基金数据字典
        filter_rule (str): 过滤规则（仅对 pre_filter 和 post_filter 有效）
        keep_condition (bool): 保留条件（仅对 pre_filter 和 post_filter 有效）
        
        Returns:
        pd.DataFrame: 优化结果
        """
        print("="*80)
        print(f"开始搜索因子 {factor_name} 的最佳参数")
        print("="*80)
        print(f"因子类型: {self.factor_type}")
        print(f"参数范围: {param_values}")
        print(f"目标指标: {self.target_metric}")
        if filter_rule:
            print(f"过滤规则: {filter_rule}")
        if keep_condition is not None:
            print(f"保留条件: {keep_condition}")
        
        results = []
        
        # 遍历所有参数值
        for i, param in enumerate(param_values, 1):
            print(f"\n[{i}/{len(param_values)}] 测试参数: {param}")
            
            # 评估参数
            eval_result = self.evaluate_single_factor(
                fund_data=fund_data,
                factor_name=factor_name,
                factor_param=param,
                filter_rule=filter_rule,
                keep_condition=keep_condition
            )
            
            if eval_result is not None:
                result = {
                    'iteration': i,
                    'factor_name': eval_result['factor_name'],
                    'factor_param': eval_result['factor_param'],
                    'score': eval_result['score'],
                    **eval_result['metrics']
                }
                results.append(result)
                print(f"  得分: {eval_result['score']:.4f}")
            else:
                print(f"  评估失败")
        
        return pd.DataFrame(results)


def plot_simple_histogram(results_df, factor_name, target_metric='sharpe_ratio'):
    """
    绘制简单的直方图显示结果分布
    
    Parameters:
    results_df (pd.DataFrame): 优化结果
    factor_name (str): 因子名称
    target_metric (str): 目标指标
    
    Returns:
    str: 图片保存路径
    """
    if results_df.empty:
        print("没有结果数据，无法绘制图表")
        return None
    
    # 创建输出目录
    timestamp = datetime.now().strftime('%Y%m%d_%H%M%S')
    output_dir = 'data/参数优化结果'
    os.makedirs(output_dir, exist_ok=True)
    
    # 找到最佳结果
    best_idx = results_df['score'].idxmax()
    best_result = results_df.loc[best_idx]
    
    # 绘制直方图
    fig, ax = plt.subplots(figsize=(10, 6))
    
    # 绘制得分分布
    ax.hist(results_df['score'], bins=len(results_df), 
            color='steelblue', edgecolor='black', alpha=0.7)
    
    # 标记最佳得分
    ax.axvline(best_result['score'], color='red', linestyle='--', 
               linewidth=2, label=f'最佳得分: {best_result["score"]:.4f}')
    
    # 标记平均得分
    mean_score = results_df['score'].mean()
    ax.axvline(mean_score, color='green', linestyle='--', 
               linewidth=2, label=f'平均得分: {mean_score:.4f}')
    
    # 设置标签和标题
    metric_name_cn = {
        'sharpe_ratio': '夏普比率',
        'annual_return': '年化收益率',
        'max_drawdown': '最大回撤',
        'win_rate': '胜率'
    }.get(target_metric, target_metric)
    
    ax.set_xlabel(f'{metric_name_cn}', fontfamily='SimHei', fontsize=12)
    ax.set_ylabel('频数', fontfamily='SimHei', fontsize=12)
    ax.set_title(f'因子 {factor_name} 参数优化结果分布', fontfamily='SimHei', fontsize=14)
    ax.legend(fontsize=10)
    ax.grid(True, alpha=0.3)
    
    plt.tight_layout()
    
    # 保存图片
    image_path = os.path.join(output_dir, f'{factor_name}_optimization_{timestamp}.png')
    plt.savefig(image_path, dpi=300, bbox_inches='tight')
    plt.close()
    
    print(f"\n直方图已保存到: {image_path}")
    return image_path


def save_results(results_df, factor_name, output_dir='data/参数优化结果'):
    """
    保存优化结果到CSV文件
    
    Parameters:
    results_df (pd.DataFrame): 优化结果
    factor_name (str): 因子名称
    output_dir (str): 输出目录
    
    Returns:
    str: CSV文件路径
    """
    if results_df.empty:
        print("没有结果数据，无法保存")
        return None
    
    # 创建输出目录
    os.makedirs(output_dir, exist_ok=True)
    
    # 生成时间戳
    timestamp = datetime.now().strftime('%Y%m%d_%H%M%S')
    
    # 保存CSV
    csv_path = os.path.join(output_dir, f'{factor_name}_results_{timestamp}.csv')
    results_df.to_csv(csv_path, index=False, encoding='utf-8-sig')
    
    print(f"\n优化结果已保存到: {csv_path}")
    return csv_path


def run_simple_optimization(factor_name, param_values, target_metric='sharpe_ratio', factor_type='screening', filter_rule=None, keep_condition=None):
    """
    运行简化的因子参数优化
    
    Parameters:
    factor_name (str): 因子名称
    param_values (list): 参数值列表
    target_metric (str): 目标指标
    factor_type (str): 因子类型 ('screening', 'pre_filter', 'post_filter')
    filter_rule (str): 过滤规则（仅对 pre_filter 和 post_filter 有效）
    keep_condition (bool): 保留条件（仅对 pre_filter 和 post_filter 有效）
    
    Returns:
    tuple: (results_df, csv_path, image_path)
    """
    # 创建优化器
    optimizer = SimpleFactorOptimizer(
        config=config,
        target_metric=target_metric,
        factor_type=factor_type
    )
    
    # 加载数据（使用原策略的因子计算函数）
    fund_data = optimizer.load_data()
    
    # 执行优化
    results_df = optimizer.search_factor_params(
        factor_name=factor_name,
        param_values=param_values,
        fund_data=fund_data,
        filter_rule=filter_rule,
        keep_condition=keep_condition
    )
    
    # 打印最佳结果
    if not results_df.empty:
        best_idx = results_df['score'].idxmax()
        best_result = results_df.loc[best_idx]
        
        print("\n" + "="*80)
        print("最佳参数")
        print("="*80)
        print(f"因子名称: {best_result['factor_name']}")
        print(f"最佳参数: {best_result['factor_param']}")
        print(f"得分: {best_result['score']:.4f}")
        print(f"\n详细指标:")
        print(f"  夏普比率: {best_result['sharpe_ratio']:.4f}")
        print(f"  年化收益率: {best_result['annual_return']:.2f}%")
        print(f"  最大回撤: {best_result['max_drawdown']:.2f}%")
        print(f"  胜率: {best_result['win_rate']:.2f}%")
        print(f"  累积净值: {best_result['cumulative_net_value']:.2f}")
    
    # 保存结果
    csv_path = save_results(results_df, factor_name)
    
    # 绘制直方图
    image_path = plot_simple_histogram(results_df, factor_name, target_metric)
    
    return results_df, csv_path, image_path


if __name__ == '__main__':
    # 示例：优化前置过滤因子 ILLIQ 的参数
    print("="*80)
    
    # 定义要优化的因子和参数范围
    # 前置过滤因子：('ILLIQ', 80, 'pct:>90', True)
    # 我们要迭代的是第二个参数 80
    factor_name = 'UpTimeRatio'
    param_values = range(10, 100, 10)  # 参数范围：20, 40, 60, 80, 100, 120, 140, 160, 180
    # filter_rule = 'pct:>80'  # 过滤规则：保留百分位数大于90%的数据
    # keep_condition = True  # 保留满足条件的数据
    
    # 运行优化（factor_type='pre_filter' 表示优化前置过滤因子）
    results_df, csv_path, image_path = run_simple_optimization(
        factor_name=factor_name,
        param_values=param_values,
        target_metric='sharpe_ratio',
        # factor_type='pre_filter',  # 指定为前置过滤因子
        factor_type = 'screening'         # 因子类型：筛选因子
        # filter_rule=filter_rule,
        # keep_condition=keep_condition
    )
    
    print("\n" + "="*80)
    print("优化完成！")
    print("="*80)
    print(f"结果文件: {csv_path}")
    print(f"图表文件: {image_path}")




