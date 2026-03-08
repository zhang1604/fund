# -*- coding: utf-8 -*-
"""
因子分析模块
功能：因子提取、有效性检验、相关性分析、因子权重确定、标准化分析报告
指标名称	英文缩写	            核心含义	         衡量维度	优秀标准 (经验法则)
IC均值	    IC Mean	           因子预测收益的平均强度	能力强度	 绝对值 > 0.05
ICIR	   ICIR	              平均预测能力除以波动率	稳定性	     > 0.5
IC正占比	IC Positive Ratio  预测方向正确的频率	   方向一致性	  > 60% (越高越好)
"""

import os
import sys
import pandas as pd
import numpy as np
import warnings
from datetime import datetime
from pathlib import Path
from typing import List, Dict, Tuple, Optional
import matplotlib.pyplot as plt
import seaborn as sns
from scipy import stats

warnings.filterwarnings('ignore')

# 设置中文字体
plt.rcParams['font.sans-serif'] = ['SimHei', 'Microsoft YaHei']
plt.rcParams['axes.unicode_minus'] = False

# 添加项目根目录到路径
PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

import config


class FactorAnalyzer:
    """因子分析器"""
    
    def __init__(self, config_obj=None):
        """
        初始化因子分析器
        
        Parameters:
        config_obj: 配置对象，默认使用config模块
        """
        self.config = config_obj if config_obj else config
        self.factor_data = None
        self.output_dir = Path('data/因子分析结果')
        self.output_dir.mkdir(parents=True, exist_ok=True)
        
        # 获取因子配置
        self.pre_filter_factors = self.config.factor_config.get('pre_filter_factors', [])
        self.screening_factors = self.config.factor_config.get('screening_factors', [])
        self.post_filter_factors = self.config.factor_config.get('post_filter_factors', [])
        
        # 持仓周期
        self.holding_period = self.config.holding_config.get('holding_period', 5)
        
    def load_factor_data(self, data_path: str = 'data/cache/fund_data_with_factors.h5') -> Dict:
        """
        从HDF文件加载因子数据
        
        Parameters:
        data_path (str): HDF文件路径
        
        Returns:
        dict: 基金数据字典
        """
        print("正在加载因子数据...")
        try:
            data = {}
            with pd.HDFStore(data_path, mode='r') as store:
                keys = store.keys()
                print(f"找到 {len(keys)} 只基金")
                
                for key in keys:
                    symbol = key.lstrip('/')
                    try:
                        data[symbol] = store.get(key)
                    except Exception as e:
                        print(f"  警告: 加载基金 {symbol} 失败: {str(e)}")
                        continue
            
            self.factor_data = data
            print(f"成功加载 {len(data)} 只基金的因子数据")
            return data
        except Exception as e:
            print(f"加载因子数据失败: {str(e)}")
            return {}
    
    def apply_pre_filter(self, data: Dict = None) -> Dict:
        """ 
        应用前置过滤条件
        
        Parameters:
        data (dict): 基金数据字典，如果为None则使用self.factor_data
        
        Returns:
        dict: 过滤后的基金数据字典
        """
        if data is None:
            data = self.factor_data
        
        if not data:
            print("警告: 没有数据可供过滤")
            return {}
        
        if not self.pre_filter_factors:
            print("未配置前置过滤因子，返回所有数据")
            return data
        
        print(f"开始应用前置过滤，共 {len(self.pre_filter_factors)} 个过滤条件...")
        filtered_data = {}
        
        for symbol, df in data.items():
            keep_fund = True
            
            for factor_name, factor_param, filter_rule, keep_condition in self.pre_filter_factors:
                factor_col = f'{factor_name}_{factor_param}'
                
                if factor_col not in df.columns:
                    print(f"  警告: 基金 {symbol} 缺少因子 {factor_col}")
                    keep_fund = False
                    break
                
                # 解析过滤规则
                rule_type, rule_value = filter_rule.split(':', 1)
                
                # 获取因子值
                factor_values = df[factor_col].dropna()
                
                if len(factor_values) == 0:
                    keep_fund = False
                    break
                
                # 应用过滤规则
                if rule_type == 'rank':
                    # 排名过滤
                    threshold = float(rule_value)
                    operator = rule_value[0] if rule_value[0] in ['<', '>', '=', '!'] else '<='
                    if operator in ['<', '<=']:
                        threshold = float(rule_value[1:])
                        rank = factor_values.rank(ascending=True).iloc[-1]
                        if operator == '<':
                            condition_met = rank < threshold
                        else:
                            condition_met = rank <= threshold
                    elif operator in ['>', '>=']:
                        threshold = float(rule_value[1:])
                        rank = factor_values.rank(ascending=True).iloc[-1]
                        if operator == '>':
                            condition_met = rank > threshold
                        else:
                            condition_met = rank >= threshold
                    
                elif rule_type == 'pct':
                    # 百分比过滤
                    operator = rule_value[0] if rule_value[0] in ['<', '>', '=', '!'] else '<'
                    if operator in ['<', '>', '=', '!']:
                        threshold = float(rule_value[1:])
                    else:
                        threshold = float(rule_value)
                    percentile = factor_values.quantile(threshold / 100)
                    last_value = factor_values.iloc[-1]
                    
                    if operator == '<':
                        condition_met = last_value < percentile
                    elif operator == '<=':
                        condition_met = last_value <= percentile
                    elif operator == '>':
                        condition_met = last_value > percentile
                    elif operator == '>=':
                        condition_met = last_value >= percentile
                    elif operator == '==':
                        condition_met = last_value == percentile
                    elif operator == '!=':
                        condition_met = last_value != percentile
                    else:
                        condition_met = last_value < percentile
                
                elif rule_type == 'val':
                    # 数值过滤
                    operator = rule_value[0] if rule_value[0] in ['<', '>', '=', '!'] else '<'
                    threshold = float(rule_value[1:])
                    last_value = factor_values.iloc[-1]
                    
                    if operator == '<':
                        condition_met = last_value < threshold
                    elif operator == '<=':
                        condition_met = last_value <= threshold
                    elif operator == '>':
                        condition_met = last_value > threshold
                    elif operator == '>=':
                        condition_met = last_value >= threshold
                    elif operator == '==':
                        condition_met = last_value == threshold
                    elif operator == '!=':
                        condition_met = last_value != threshold
                    else:
                        condition_met = last_value < threshold
                else:
                    print(f"  警告: 未知的过滤规则类型 {rule_type}")
                    keep_fund = False
                    break
                
                # 根据keep_condition决定是否保留基金
                if keep_condition:
                    if not condition_met:
                        keep_fund = False
                        break
                else:
                    if condition_met:
                        keep_fund = False
                        break
            
            if keep_fund:
                filtered_data[symbol] = df
        
        print(f"前置过滤完成: {len(data)} -> {len(filtered_data)} 只基金")
        return filtered_data
    
    def extract_factor_values(self, factor_name: str, factor_param: int, 
                             use_pre_filter: bool = True) -> pd.DataFrame:
        """
        提取指定因子的值
        
        Parameters:
        factor_name (str): 因子名称
        factor_param (int): 因子参数
        use_pre_filter (bool): 是否使用前置过滤，默认为True
        
        Returns:
        pd.DataFrame: 包含因子值和未来收益的数据
        """
        if not self.factor_data:
            self.load_factor_data()
        
        # 应用前置过滤
        if use_pre_filter:
            filtered_data = self.apply_pre_filter()
        else:
            filtered_data = self.factor_data
        
        factor_col = f'{factor_name}_{factor_param}'
        all_data = []
        
        for symbol, df in filtered_data.items():
            if factor_col not in df.columns:
                continue
            
            # 提取因子值和未来收益
            factor_df = df[['date', factor_col]].copy()
            factor_df['symbol'] = symbol
            
            # 计算未来收益（下持仓周期的收益率）
            if 'daily_change' in df.columns:
                # 计算未来N天的累计收益率
                factor_df['future_return'] = df['daily_change'].shift(-1)
                for i in range(2, self.holding_period + 1):
                    factor_df['future_return'] += df['daily_change'].shift(-i)
            
            # 去除空值
            factor_df = factor_df.dropna(subset=[factor_col, 'future_return'])
            
            all_data.append(factor_df)
        
        if all_data:
            result = pd.concat(all_data, ignore_index=True)
            result['date'] = pd.to_datetime(result['date'])
            return result
        else:
            return pd.DataFrame()
    
    def calculate_ic(self, factor_df: pd.DataFrame, factor_col: str) -> Dict:
        """
        计算因子IC值（信息系数）
        
        Parameters:
        factor_df (pd.DataFrame): 包含因子值和未来收益的数据
        factor_col (str): 因子列名
        
        Returns:
        dict: IC统计信息
        """
        # 按日期分组计算IC
        ic_series = factor_df.groupby('date').apply(
            lambda x: x[factor_col].corr(x['future_return'])
        )
        
        ic_series = ic_series.dropna()
        
        if len(ic_series) == 0:
            return {
                'IC_mean': 0,
                'IC_std': 0,
                'ICIR': 0,
                'IC_positive_ratio': 0,
                'IC_abs_mean': 0
            }
        
        ic_stats = {
            'IC_mean': ic_series.mean(),
            'IC_std': ic_series.std(),
            'ICIR': ic_series.mean() / ic_series.std() if ic_series.std() != 0 else 0,
            'IC_positive_ratio': (ic_series > 0).mean(),
            'IC_abs_mean': ic_series.abs().mean()
        }
        
        return ic_stats
    
    def group_analysis(self, factor_df: pd.DataFrame, factor_col: str, 
                      n_groups: int = 10) -> Tuple[pd.DataFrame, pd.DataFrame, List]:
        """
        因子分组分析
        
        Parameters:
        factor_df (pd.DataFrame): 包含因子值和未来收益的数据
        factor_col (str): 因子列名
        n_groups (int): 分组数量
        
        Returns:
        tuple: (分组净值曲线, 分组收益统计, 分组标签)
        """
        # 按日期分组，在每个日期内按因子值分组
        group_returns = []
        
        for date, group in factor_df.groupby('date'):
            # 按因子值排序并分组
            group_sorted = group.sort_values(by=factor_col)
            group_size = len(group_sorted) // n_groups
            
            for i in range(n_groups):
                if i == n_groups - 1:
                    group_data = group_sorted.iloc[i * group_size:]
                else:
                    group_data = group_sorted.iloc[i * group_size:(i + 1) * group_size]
                
                if len(group_data) > 0:
                    group_returns.append({
                        'date': date,
                        'group': i + 1,
                        'return': group_data['future_return'].mean()
                    })
        
        group_returns_df = pd.DataFrame(group_returns)
        
        # 计算分组净值曲线
        group_returns_df = group_returns_df.pivot(index='date', columns='group', values='return')
        group_returns_df = group_returns_df.fillna(0)
        
        # 计算累计净值
        group_curve = (1 + group_returns_df).cumprod()
        
        # 计算分组最终收益
        group_final_return = group_curve.iloc[-1] - 1
        
        # 创建分组统计表
        labels = [f'第{i}组' for i in range(1, n_groups + 1)]
        bar_df = pd.DataFrame({
            'groups': labels,
            'asset': group_final_return.values
        })
        
        return group_curve, bar_df, labels
    
    def factor_correlation_analysis(self, factor_names: List[Tuple[str, int]]) -> pd.DataFrame:
        """
        因子相关性分析
        
        Parameters:
        factor_names (list): 因子名称和参数列表，如 [('Cci_EMA', 60), ('PctChange', 3)]
        
        Returns:
        pd.DataFrame: 因子相关性矩阵
        """
        all_factors = {}
        
        for factor_name, factor_param in factor_names:
            factor_col = f'{factor_name}_{factor_param}'
            factor_data = []
            
            for symbol, df in self.factor_data.items():
                if factor_col in df.columns:
                    factor_df = df[['date', factor_col]].copy()
                    factor_df['symbol'] = symbol
                    factor_data.append(factor_df)
            
            if factor_data:
                factor_df = pd.concat(factor_data, ignore_index=True)
                factor_df['date'] = pd.to_datetime(factor_df['date'])
                all_factors[factor_col] = factor_df.set_index(['date', 'symbol'])[factor_col]
        
        if len(all_factors) < 2:
            print("需要至少2个因子进行相关性分析")
            return pd.DataFrame()
        
        # 合并所有因子数据
        factors_df = pd.DataFrame(all_factors)
        
        # 计算相关性矩阵
        corr_matrix = factors_df.corr()
        
        return corr_matrix
    
    def calculate_factor_weights(self, factor_names: List[Tuple[str, int]], 
                                method: str = 'ic_weight', use_pre_filter: bool = True) -> Dict:
        """
        计算因子权重
        
        Parameters:
        factor_names (list): 因子名称和参数列表
        method (str): 权重计算方法 ('ic_weight', 'equal_weight', 'icir_weight')
        use_pre_filter (bool): 是否使用前置过滤，默认为True
        
        Returns:
        dict: 因子权重字典
        """
        weights = {}
        
        if method == 'equal_weight':
            # 等权重
            n_factors = len(factor_names)
            for factor_name, factor_param in factor_names:
                factor_col = f'{factor_name}_{factor_param}'
                weights[factor_col] = 1.0 / n_factors
        
        elif method in ['ic_weight', 'icir_weight']:
            # 基于IC或ICIR的权重
            ic_values = []
            
            for factor_name, factor_param in factor_names:
                factor_col = f'{factor_name}_{factor_param}'
                factor_df = self.extract_factor_values(factor_name, factor_param, use_pre_filter)
                
                if not factor_df.empty:
                    ic_stats = self.calculate_ic(factor_df, factor_col)
                    
                    if method == 'ic_weight':
                        weight = abs(ic_stats['IC_mean'])
                    else:
                        weight = abs(ic_stats['ICIR'])
                    
                    ic_values.append((factor_col, weight))
                else:
                    ic_values.append((factor_col, 0))
            
            # 归一化权重
            total_weight = sum(w for _, w in ic_values)
            if total_weight > 0:
                for factor_col, weight in ic_values:
                    weights[factor_col] = weight / total_weight
            else:
                # 如果所有IC都为0，使用等权重
                n_factors = len(factor_names)
                for factor_col, _ in ic_values:
                    weights[factor_col] = 1.0 / n_factors
        
        return weights
    
    def plot_group_analysis(self, group_curve: pd.DataFrame, bar_df: pd.DataFrame, 
                           factor_name: str, factor_param: int):
        """
        绘制分组分析图
        
        Parameters:
        group_curve (pd.DataFrame): 分组净值曲线
        bar_df (pd.DataFrame): 分组收益统计
        factor_name (str): 因子名称
        factor_param (int): 因子参数
        """
        fig, axes = plt.subplots(1, 2, figsize=(16, 6))
        
        # 分组收益柱状图
        axes[0].bar(bar_df['groups'], bar_df['asset'], color='skyblue')
        axes[0].set_title(f'{factor_name}_{factor_param} 分组最终收益', fontsize=14)
        axes[0].set_xlabel('分组', fontsize=12)
        axes[0].set_ylabel('累计收益率', fontsize=12)
        axes[0].axhline(y=0, color='r', linestyle='--', alpha=0.5)
        
        # 添加数值标签
        for i, v in enumerate(bar_df['asset']):
            axes[0].text(i, v, f'{v:.2%}', ha='center', va='bottom' if v >= 0 else 'top')
        
        # 分组净值曲线
        group_curve.plot(ax=axes[1])
        axes[1].set_title(f'{factor_name}_{factor_param} 分组净值曲线', fontsize=14)
        axes[1].set_xlabel('日期', fontsize=12)
        axes[1].set_ylabel('净值', fontsize=12)
        axes[1].legend(loc='best')
        axes[1].grid(True, alpha=0.3)
        
        plt.tight_layout()
        
        # 保存图片
        timestamp = datetime.now().strftime('%Y%m%d_%H%M%S')
        img_path = self.output_dir / f'{factor_name}_{factor_param}_group_analysis_{timestamp}.png'
        plt.savefig(img_path, dpi=300, bbox_inches='tight')
        print(f"分组分析图已保存: {img_path}")
        plt.close()
        
        return str(img_path)
    
    def plot_correlation_heatmap(self, corr_matrix: pd.DataFrame, title: str = '因子相关性热力图'):
        """
        绘制相关性热力图
        
        Parameters:
        corr_matrix (pd.DataFrame): 相关性矩阵
        title (str): 图表标题
        """
        if corr_matrix.empty:
            print("相关性矩阵为空，无法绘制热力图")
            return None
        
        fig, ax = plt.subplots(figsize=(10, 8))
        
        # 绘制热力图
        sns.heatmap(corr_matrix, annot=True, fmt='.2f', cmap='coolwarm', 
                   center=0, square=True, linewidths=1, cbar_kws={"shrink": 0.8},
                   ax=ax)
        
        ax.set_title(title, fontsize=14, fontweight='bold')
        plt.tight_layout()
        
        # 保存图片
        timestamp = datetime.now().strftime('%Y%m%d_%H%M%S')
        img_path = self.output_dir / f'correlation_heatmap_{timestamp}.png'
        plt.savefig(img_path, dpi=300, bbox_inches='tight')
        print(f"相关性热力图已保存: {img_path}")
        plt.close()
        
        return str(img_path)
    
    def generate_factor_report(self, factor_name: str, factor_param: int,
                              ic_stats: Dict, group_curve: pd.DataFrame,
                              bar_df: pd.DataFrame, img_path: str) -> str:
        """
        生成因子分析报告
        
        Parameters:
        factor_name (str): 因子名称
        factor_param (int): 因子参数
        ic_stats (dict): IC统计信息
        group_curve (pd.DataFrame): 分组净值曲线
        bar_df (pd.DataFrame): 分组收益统计
        img_path (str): 分析图片路径
        
        Returns:
        str: 报告HTML内容
        """
        # 计算分组单调性
        group_returns = bar_df['asset'].values
        monotonicity = 0
        for i in range(len(group_returns) - 1):
            monotonicity += 1 if group_returns[i] < group_returns[i + 1] else -1
        monotonicity_score = monotonicity / (len(group_returns) - 1)
        
        # 计算多空收益
        long_short_return = group_returns[-1] - group_returns[0]
        
        # 生成HTML报告
        html_content = f"""
<!DOCTYPE html>
<html lang="zh-CN">
<head>
    <meta charset="UTF-8">
    <meta name="viewport" content="width=device-width, initial-scale=1.0">
    <title>{factor_name}_{factor_param} 因子分析报告</title>
    <style>
        body {{
            font-family: 'Microsoft YaHei', Arial, sans-serif;
            margin: 20px;
            background-color: #f5f5f5;
        }}
        .container {{
            max-width: 1200px;
            margin: 0 auto;
            background-color: white;
            padding: 30px;
            border-radius: 10px;
            box-shadow: 0 2px 10px rgba(0,0,0,0.1);
        }}
        h1 {{
            color: #333;
            text-align: center;
            border-bottom: 3px solid #4CAF50;
            padding-bottom: 10px;
        }}
        h2 {{
            color: #555;
            margin-top: 30px;
        }}
        .metrics-grid {{
            display: grid;
            grid-template-columns: repeat(auto-fit, minmax(200px, 1fr));
            gap: 20px;
            margin: 20px 0;
        }}
        .metric-card {{
            background: linear-gradient(135deg, #667eea 0%, #764ba2 100%);
            color: white;
            padding: 20px;
            border-radius: 8px;
            text-align: center;
        }}
        .metric-card.positive {{
            background: linear-gradient(135deg, #11998e 0%, #38ef7d 100%);
        }}
        .metric-card.negative {{
            background: linear-gradient(135deg, #eb3349 0%, #f45c43 100%);
        }}
        .metric-value {{
            font-size: 24px;
            font-weight: bold;
            margin: 10px 0;
        }}
        .metric-label {{
            font-size: 14px;
            opacity: 0.9;
        }}
        table {{
            width: 100%;
            border-collapse: collapse;
            margin: 20px 0;
        }}
        th, td {{
            border: 1px solid #ddd;
            padding: 12px;
            text-align: center;
        }}
        th {{
            background-color: #4CAF50;
            color: white;
        }}
        tr:nth-child(even) {{
            background-color: #f2f2f2;
        }}
        .chart-container {{
            text-align: center;
            margin: 30px 0;
        }}
        .chart-container img {{
            max-width: 100%;
            border-radius: 8px;
            box-shadow: 0 2px 8px rgba(0,0,0,0.1);
        }}
        .conclusion {{
            background-color: #e8f5e9;
            padding: 20px;
            border-left: 5px solid #4CAF50;
            margin: 20px 0;
        }}
        .timestamp {{
            text-align: right;
            color: #999;
            font-size: 12px;
            margin-top: 30px;
        }}
    </style>
</head>
<body>
    <div class="container">
        <h1>{factor_name}_{factor_param} 因子分析报告</h1>
        
        <h2>一、IC统计</h2>
        <div class="metrics-grid">
            <div class="metric-card {'positive' if ic_stats['IC_mean'] > 0 else 'negative'}">
                <div class="metric-label">IC均值</div>
                <div class="metric-value">{ic_stats['IC_mean']:.4f}</div>
            </div>
            <div class="metric-card">
                <div class="metric-label">IC标准差</div>
                <div class="metric-value">{ic_stats['IC_std']:.4f}</div>
            </div>
            <div class="metric-card {'positive' if ic_stats['ICIR'] > 0 else 'negative'}">
                <div class="metric-label">ICIR</div>
                <div class="metric-value">{ic_stats['ICIR']:.4f}</div>
            </div>
            <div class="metric-card">
                <div class="metric-label">IC正占比</div>
                <div class="metric-value">{ic_stats['IC_positive_ratio']:.2%}</div>
            </div>
            <div class="metric-card">
                <div class="metric-label">IC绝对均值</div>
                <div class="metric-value">{ic_stats['IC_abs_mean']:.4f}</div>
            </div>
        </div>
        
        <h2>二、分组分析</h2>
        <div class="metrics-grid">
            <div class="metric-card {'positive' if monotonicity_score > 0 else 'negative'}">
                <div class="metric-label">分组单调性</div>
                <div class="metric-value">{monotonicity_score:.2f}</div>
            </div>
            <div class="metric-card {'positive' if long_short_return > 0 else 'negative'}">
                <div class="metric-label">多空收益</div>
                <div class="metric-value">{long_short_return:.2%}</div>
            </div>
        </div>
        
        <h2>三、分组收益详情</h2>
        <table>
            <tr>
                <th>分组</th>
                <th>累计收益率</th>
                <th>评价</th>
            </tr>
"""
        
        for i, row in bar_df.iterrows():
            return_pct = row['asset']
            if return_pct > 0.1:
                evaluation = "优秀"
            elif return_pct > 0:
                evaluation = "良好"
            else:
                evaluation = "较差"
            
            html_content += f"""
            <tr>
                <td>{row['groups']}</td>
                <td>{return_pct:.2%}</td>
                <td>{evaluation}</td>
            </tr>
"""
        
        html_content += f"""
        </table>
        
        <h2>四、分析图表</h2>
        <div class="chart-container">
            <img src="{img_path}" alt="分组分析图">
        </div>
        
        <h2>五、结论与建议</h2>
        <div class="conclusion">
            <p><strong>因子有效性评价：</strong></p>
            <ul>
                <li>IC均值 {ic_stats['IC_mean']:.4f}，{'表明因子具有正向预测能力' if ic_stats['IC_mean'] > 0.02 else '表明因子预测能力较弱'}</li>
                <li>ICIR {ic_stats['ICIR']:.4f}，{'表明因子稳定性较好' if abs(ic_stats['ICIR']) > 0.5 else '表明因子稳定性一般'}</li>
                <li>分组单调性 {monotonicity_score:.2f}，{'表明因子分组效果明显' if monotonicity_score > 0.5 else '表明因子分组效果一般'}</li>
                <li>多空收益 {long_short_return:.2%}，{'表明因子具有较好的区分度' if abs(long_short_return) > 0.1 else '表明因子区分度一般'}</li>
            </ul>
            
            <p><strong>使用建议：</strong></p>
            <ul>
                <li>{'建议使用该因子作为筛选因子' if abs(ic_stats['IC_mean']) > 0.02 and abs(ic_stats['ICIR']) > 0.5 else '建议谨慎使用该因子或进一步优化参数'}</li>
                <li>{'建议赋予较高权重' if abs(ic_stats['IC_mean']) > 0.05 else '建议赋予中等或较低权重'}</li>
            </ul>
        </div>
        
        <div class="timestamp">
            报告生成时间: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}
        </div>
    </div>
</body>
</html>
"""
        
        # 保存HTML报告
        timestamp = datetime.now().strftime('%Y%m%d_%H%M%S')
        report_path = self.output_dir / f'{factor_name}_{factor_param}_分析报告_{timestamp}.html'
        with open(report_path, 'w', encoding='utf-8') as f:
            f.write(html_content)
        
        print(f"因子分析报告已保存: {report_path}")
        return str(report_path)
    
    def analyze_single_factor(self, factor_name: str, factor_param: int,
                             n_groups: int = 10, use_pre_filter: bool = True) -> Dict:
        """
        分析单个因子
        
        Parameters:
        factor_name (str): 因子名称
        factor_param (int): 因子参数
        n_groups (int): 分组数量
        use_pre_filter (bool): 是否使用前置过滤，默认为True
        
        Returns:
        dict: 分析结果
        """
        print(f"\n{'='*60}")
        print(f"开始分析因子: {factor_name}_{factor_param}")
        if use_pre_filter:
            print(f"使用前置过滤条件")
        print(f"{'='*60}")
        
        # 提取因子数据
        factor_df = self.extract_factor_values(factor_name, factor_param, use_pre_filter)
        
        if factor_df.empty:
            print(f"警告: 因子 {factor_name}_{factor_param} 数据为空")
            return {}
        
        print(f"提取到 {len(factor_df)} 条因子数据")
        print(f"时间范围: {factor_df['date'].min()} 至 {factor_df['date'].max()}")
        
        # 计算IC统计
        factor_col = f'{factor_name}_{factor_param}'
        ic_stats = self.calculate_ic(factor_df, factor_col)
        
        print(f"\nIC统计:")
        print(f"  IC均值: {ic_stats['IC_mean']:.4f}")
        print(f"  IC标准差: {ic_stats['IC_std']:.4f}")
        print(f"  ICIR: {ic_stats['ICIR']:.4f}")
        print(f"  IC正占比: {ic_stats['IC_positive_ratio']:.2%}")
        print(f"  IC绝对均值: {ic_stats['IC_abs_mean']:.4f}")
        
        # 分组分析
        group_curve, bar_df, labels = self.group_analysis(factor_df, factor_col, n_groups)
        
        # 绘制分组分析图
        img_path = self.plot_group_analysis(group_curve, bar_df, factor_name, factor_param)
        
        # 生成分析报告
        report_path = self.generate_factor_report(
            factor_name, factor_param, ic_stats, group_curve, bar_df, img_path
        )
        
        return {
            'factor_name': factor_name,
            'factor_param': factor_param,
            'ic_stats': ic_stats,
            'group_curve': group_curve,
            'bar_df': bar_df,
            'img_path': img_path,
            'report_path': report_path
        }
    
    def analyze_multiple_factors(self, factor_configs: List[Tuple[str, int]],
                                n_groups: int = 10, 
                                analyze_correlation: bool = True,
                                calculate_weights: bool = True,
                                weight_method: str = 'ic_weight',
                                use_pre_filter: bool = True) -> Dict:
        """
        分析多个因子
        
        Parameters:
        factor_configs (list): 因子配置列表，如 [('Cci_EMA', 60), ('PctChange', 3)]
        n_groups (int): 分组数量
        analyze_correlation (bool): 是否分析因子相关性
        calculate_weights (bool): 是否计算因子权重
        weight_method (str): 权重计算方法
        use_pre_filter (bool): 是否使用前置过滤，默认为True
        
        Returns:
        dict: 多因子分析结果
        """
        print(f"\n{'='*60}")
        print(f"开始多因子分析")
        if use_pre_filter:
            print(f"使用前置过滤条件")
        print(f"{'='*60}")
        
        results = {}
        factor_names = []
        
        # 分析每个因子
        for factor_name, factor_param in factor_configs:
            result = self.analyze_single_factor(factor_name, factor_param, n_groups, use_pre_filter)
            if result:
                results[f'{factor_name}_{factor_param}'] = result
                factor_names.append((factor_name, factor_param))
        
        # 因子相关性分析
        corr_matrix = None
        corr_img_path = None
        if analyze_correlation and len(factor_names) >= 2:
            print(f"\n{'='*60}")
            print("因子相关性分析")
            print(f"{'='*60}")
            corr_matrix = self.factor_correlation_analysis(factor_names)
            if not corr_matrix.empty:
                corr_img_path = self.plot_correlation_heatmap(corr_matrix)
                print("\n相关性矩阵:")
                print(corr_matrix)
        
        # 计算因子权重
        weights = None
        if calculate_weights and factor_names:
            print(f"\n{'='*60}")
            print(f"因子权重计算 (方法: {weight_method})")
            print(f"{'='*60}")
            weights = self.calculate_factor_weights(factor_names, weight_method, use_pre_filter)
            print("\n因子权重:")
            for factor_col, weight in weights.items():
                print(f"  {factor_col}: {weight:.2%}")
        
        # 生成多因子综合报告
        if results:
            self.generate_multi_factor_report(results, corr_matrix, weights, weight_method)
        
        return {
            'single_factor_results': results,
            'correlation_matrix': corr_matrix,
            'correlation_img_path': corr_img_path,
            'weights': weights,
            'weight_method': weight_method
        }
    
    def generate_multi_factor_report(self, single_results: Dict, 
                                     corr_matrix: Optional[pd.DataFrame],
                                     weights: Optional[Dict],
                                     weight_method: str) -> str:
        """
        生成多因子综合分析报告
        
        Parameters:
        single_results (dict): 单因子分析结果
        corr_matrix (pd.DataFrame): 相关性矩阵
        weights (dict): 因子权重
        weight_method (str): 权重计算方法
        
        Returns:
        str: 报告路径
        """
        # 创建因子对比表
        factor_comparison = []
        for factor_key, result in single_results.items():
            factor_comparison.append({
                '因子': factor_key,
                'IC均值': result['ic_stats']['IC_mean'],
                'ICIR': result['ic_stats']['ICIR'],
                'IC正占比': result['ic_stats']['IC_positive_ratio'],
                '多空收益': result['bar_df']['asset'].iloc[-1] - result['bar_df']['asset'].iloc[0]
            })
        
        comparison_df = pd.DataFrame(factor_comparison)
        
        # 按ICIR、多空收益、IC均值、IC正占比倒序排序
        comparison_df = comparison_df.sort_values(
            by=['ICIR', '多空收益', 'IC均值', 'IC正占比'],
            ascending=False
        ).reset_index(drop=True)
        
        # 保存因子对比CSV文件
        timestamp = datetime.now().strftime('%Y%m%d_%H%M%S')
        csv_path = self.output_dir / f'因子对比排序_{timestamp}.csv'
        comparison_df.to_csv(csv_path, index=False, encoding='utf-8-sig')
        print(f"因子对比排序CSV文件已保存: {csv_path}")
        
        # 生成HTML报告
        html_content = f"""
<!DOCTYPE html>
<html lang="zh-CN">
<head>
    <meta charset="UTF-8">
    <meta name="viewport" content="width=device-width, initial-scale=1.0">
    <title>多因子综合分析报告</title>
    <style>
        body {{
            font-family: 'Microsoft YaHei', Arial, sans-serif;
            margin: 20px;
            background-color: #f5f5f5;
        }}
        .container {{
            max-width: 1400px;
            margin: 0 auto;
            background-color: white;
            padding: 30px;
            border-radius: 10px;
            box-shadow: 0 2px 10px rgba(0,0,0,0.1);
        }}
        h1 {{
            color: #333;
            text-align: center;
            border-bottom: 3px solid #4CAF50;
            padding-bottom: 10px;
        }}
        h2 {{
            color: #555;
            margin-top: 30px;
        }}
        table {{
            width: 100%;
            border-collapse: collapse;
            margin: 20px 0;
        }}
        th, td {{
            border: 1px solid #ddd;
            padding: 12px;
            text-align: center;
        }}
        th {{
            background-color: #4CAF50;
            color: white;
        }}
        tr:nth-child(even) {{
            background-color: #f2f2f2;
        }}
        .positive {{
            color: green;
            font-weight: bold;
        }}
        .negative {{
            color: red;
            font-weight: bold;
        }}
        .factor-link {{
            color: #4CAF50;
            text-decoration: none;
        }}
        .factor-link:hover {{
            text-decoration: underline;
        }}
        .timestamp {{
            text-align: right;
            color: #999;
            font-size: 12px;
            margin-top: 30px;
        }}
    </style>
</head>
<body>
    <div class="container">
        <h1>多因子综合分析报告</h1>
        
        <h2>一、因子对比</h2>
        <table>
            <tr>
                <th>因子</th>
                <th>IC均值</th>
                <th>ICIR</th>
                <th>IC正占比</th>
                <th>多空收益</th>
                <th>详细报告</th>
            </tr>
"""
        
        for _, row in comparison_df.iterrows():
            factor_key = row['因子']
            report_path = single_results[factor_key]['report_path']
            
            html_content += f"""
            <tr>
                <td>{factor_key}</td>
                <td class="{'positive' if row['IC均值'] > 0 else 'negative'}">{row['IC均值']:.4f}</td>
                <td class="{'positive' if row['ICIR'] > 0 else 'negative'}">{row['ICIR']:.4f}</td>
                <td>{row['IC正占比']:.2%}</td>
                <td class="{'positive' if row['多空收益'] > 0 else 'negative'}">{row['多空收益']:.2%}</td>
                <td><a href="{report_path}" class="factor-link" target="_blank">查看</a></td>
            </tr>
"""
        
        html_content += """
        </table>
"""
        
        # 添加因子权重部分
        if weights:
            html_content += """
        <h2>二、因子权重</h2>
        <table>
            <tr>
                <th>因子</th>
                <th>权重</th>
            </tr>
"""
            for factor_col, weight in weights.items():
                html_content += f"""
            <tr>
                <td>{factor_col}</td>
                <td>{weight:.2%}</td>
            </tr>
"""
            html_content += """
        </table>
"""
        
        # 添加相关性矩阵部分
        if corr_matrix is not None and not corr_matrix.empty:
            html_content += f"""
        <h2>三、因子相关性矩阵</h2>
        <table>
            <tr>
                <th>因子</th>
"""
            for col in corr_matrix.columns:
                html_content += f"                <th>{col}</th>\n"
            html_content += "            </tr>\n"
            
            for idx, row in corr_matrix.iterrows():
                html_content += f"            <tr>\n                <td>{idx}</td>\n"
                for val in row:
                    color_class = 'positive' if val > 0.3 else 'negative' if val < -0.3 else ''
                    html_content += f'                <td class="{color_class}">{val:.2f}</td>\n'
                html_content += "            </tr>\n"
            
            html_content += """
        </table>
"""
        
        html_content += f"""
        <div class="timestamp">
            报告生成时间: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}
        </div>
    </div>
</body>
</html>
"""
        
        # 保存HTML报告
        timestamp = datetime.now().strftime('%Y%m%d_%H%M%S')
        report_path = self.output_dir / f'多因子综合分析报告_{timestamp}.html'
        with open(report_path, 'w', encoding='utf-8') as f:
            f.write(html_content)
        
        print(f"\n多因子综合分析报告已保存: {report_path}")
        print(f"因子对比排序CSV文件已保存: {csv_path}")
        return str(report_path)


def run_factor_analysis(use_pre_filter: bool = True):
    """
    运行因子分析主函数
    
    Parameters:
    use_pre_filter (bool): 是否使用前置过滤，默认为True
    """
    print("="*60)
    print("基金轮动策略 - 因子分析模块")
    if use_pre_filter:
        print("启用前置过滤")
    else:
        print("不使用前置过滤")
    print("="*60)
    
    # 创建因子分析器
    analyzer = FactorAnalyzer()
    
    # 加载因子数据
    analyzer.load_factor_data()
    
    # 定义要分析的因子配置
    # 格式: (因子名称, 因子参数)
    factor_configs = [
        # 从config.py的screening_factors中提取因子配置
        # 格式转换: (因子名称, 排序方式, 因子参数, 因子权重) -> (因子名称, 因子参数)
        # ('9_SharpeMomentum', 20),
        # ('ADX', 14),
        # ('AO', 20),
        # ('ATR', 20),
        # ('AdxMinus', 14),
        # ('AdxPlus', 14),
        # ('AdxVolWaves', 20),
        # ('Alpha006', 20),
        # ('Alpha101', 20),
        # ('AmtShk', (5, 20)),
        # ('Amv', 20),
        # ('AtrCloseRatio', 30),
        # ('BOP', 20),
        ('BearishComposite', 20),
        ('BearishCompositeSingle', 20),
        # ('Bias', 20),
        # ('bias_signal', 20),

        # ('BiasSma', 20),
        # ('Boll', 20),
        # ('Bolling', 20),
        # ('Bolling_v1', 20),
        # ('BOLL_Width', 20),
        # ('BreakoutPct', 20),
        # ('Cci', 14),
        # ('Cci_EMA', 100),
        # ('CciBiasDiff', 14),
        # ('CciBiasDiffStd', 14),
        # ('CciBiasRatio', 30),
        # ('CciBiasRatioStd', 30),
        # ('Cci_v3', 14),
        # ('Cci_v4', 14),
        # ('Cci_v5', 14),
        # ('CirculatingMcap', 20),
        # ('ClosePctChangeMax', 30),
        # ('Cmo', 20),
        # ('DaXueSheng', 20),
        # ('Dmom', 20),
        # ('Drawdown', 20),
        # ('DownTimeRatio', 30),
        # ('ER', 20),
        # ('Ema7Slope', 7),
        # ('GainLossRatio', 30),
        # ('Hdd', 20),
        # ('ILLIQ', 20),
        # ('ILLQStd', 40),
        # ('Ichimoku', 20),
        # ('Kdj', 20),
        # ('KdjJ', 9),
        # ('Keltnerchannel', 20),
        # ('MAAMT', 20),
        # ('MA_Alignment', 20),
        # ('MA_Cross', (40, 400)),
        # ('MACDDif', 12),
        # ('MaSlope', 20),
        # ('MarketVolumeGrowth', 20),
        # ('MaxDrawdown', 60),
        # ('MLRsi', (14, True, 'Ema', 4, 6, 15, 85, 5, 8, 800, 1500)),
        # ('NatGator', 20),
        # ('NATR_Pct', 20),
        # ('PctChange', 30),
        # ('PctChangeABSMax', 30),
        # ('PctChangeMax', 30),
        # ('PctMax', 30),
        # ('PSY', 12),
        # ('QuoteVolumeMean', 20),
        # ('QuoteVolumeMeanQ', 72),
        # ('QuoteVolumeTpBias', 20),
        # ('QuoteVolumeVar', 20),
        # ('Rejection_Max', 20),
        # ('ResidualVolatility', 20),
        # ('Rsi', 14),
        # ('SVWapBias', 20),
        # ('TMV', 20),
        # ('TrendConfirm', 20),
        # ('Trend_score', 20),
        # ('Trend_score2', 20),
        # ('TurnoverRate', 20),
        # ('UpRatio', 60),
        # ('UpTimeRatio', 30),
        # ('UpVolRatio', 20),
        # ('VAB_Peak', 20),
        # ('VP_Momentum_Ratio', (20, 20, 20)),
        # ('VWapBias_Optimized', 20),
        # ('VWBias', 20),
        # ('Vatsm', 20),
        # ('VegasTunnelBias', 20),
        # ('Vlt', 20),
        # ('Volume', 20),
        # ('VolumeMeanD', 20),
        # ('VolumeMeanRatio', 20),
        # ('VolumeMeanRatio_fall', 20),
        # ('VolumeStdRatio', 20),
        # ('VolumeUP', 20),
        # ('Volume_RS', 20),
        # ('Volume_Ratio', 20),
        # ('Vr', 20),
        # ('Week_High', 20),
        # ('WeightedFrequency', 20),
        # ('Z-CCI_EMA', 14),
        # ('ZfAbsMean', 20),
        # ('Zfstd', 20),
        # ('alpha_9', 20),
        # ('bias_signal', 20),
        # ('cdyh-Vatsm', 20),
        # ('多头止盈', 20),
        # ('改良的VWBias', 20),
        # ('roc', 20),
    ]
    
    # 运行多因子分析
    results = analyzer.analyze_multiple_factors(
        factor_configs=factor_configs,
        n_groups=10,
        analyze_correlation=True,
        calculate_weights=True,
        weight_method='ic_weight',
        use_pre_filter=use_pre_filter
    )
    
    print("\n" + "="*60)
    print("因子分析完成！")
    print("="*60)
    print(f"\n分析结果已保存到: {analyzer.output_dir}")
    
    return results


if __name__ == "__main__":
    run_factor_analysis(use_pre_filter=True)
