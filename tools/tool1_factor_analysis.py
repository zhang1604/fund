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
import logging
import pandas as pd
import numpy as np
import warnings
from datetime import datetime
from pathlib import Path
from typing import List, Dict, Tuple, Optional
import matplotlib.pyplot as plt
import seaborn as sns

warnings.filterwarnings('ignore')

# 配置日志（项目约定：用 logging 模块替代 print，便于 UI 模式下被 LogCapture 捕获）
logger = logging.getLogger('tool1_factor_analysis')
logger.setLevel(logging.INFO)
if not logger.handlers:
    _handler = logging.StreamHandler()
    _handler.setFormatter(logging.Formatter('%(asctime)s [%(levelname)s] %(message)s', datefmt='%H:%M:%S'))
    logger.addHandler(_handler)

# 设置中文字体
plt.rcParams['font.sans-serif'] = ['SimHei', 'Microsoft YaHei']
plt.rcParams['axes.unicode_minus'] = False

# 添加项目根目录到路径
PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

import config
from program.step2_calculate_factors import calc_factors
from program.step1_prepare_data import prepare_data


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
        self.output_dir = Path('data/tool1结果')
        self.output_dir.mkdir(parents=True, exist_ok=True)
        
        # 获取因子配置
        self.pre_filter_factors = self.config.factor_config.get('pre_filter_factors', [])
        self.screening_factors = self.config.factor_config.get('screening_factors', [])
        self.post_filter_factors = self.config.factor_config.get('post_filter_factors', [])
        
        # 持仓周期
        self.holding_period = self.config.holding_config.get('holding_period', 5)

        # P1-6: 缓存 filtered_data 与 future_return 帧。
        # calculate_factor_weights 会对 N 个因子循环调用 extract_factor_values，
        # 而未来收益仅依赖 holding_period、前置过滤仅依赖配置，与因子无关。
        # 原实现每次循环都重算一遍（N 次重复计算），改为缓存复用。
        self._filtered_cache: Dict[bool, Dict] = {}    # {use_pre_filter: filtered_data}
        self._fr_cache: Dict[bool, pd.DataFrame] = {}  # {use_pre_filter: future_return 帧}

    def load_factor_data(self, data_path: str = None) -> Dict:
        """
        从HDF文件加载因子数据

        Parameters:
        data_path (str): HDF文件路径，如果为None则使用config中的fund_path

        Returns:
        dict: 基金数据字典
        """
        if data_path is None:
            fund_path = self.config.data_config.get('fund_path', 'data/fund-in-candle-csv')
            data_path = os.path.join(fund_path, 'cache', 'fund_data_with_factors.h5')

        print(f"正在加载因子数据: {data_path}")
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
                        # P3: 改用 logger.warning，便于 UI 模式下被 LogCapture 捕获
                        logger.warning(f"加载基金 {symbol} 失败: {e}")
                        continue
            
            self.factor_data = data
            # M1-3 修复: load_factor_data 成功后失效 _filtered_cache / _fr_cache
            # 原 bug: 缓存仅以 use_pre_filter 为键，HDF 重载后旧缓存仍命中，导致脏数据
            self._filtered_cache.clear()
            self._fr_cache.clear()
            print(f"成功加载 {len(data)} 只基金的因子数据")
            return data
        except Exception:
            # P3: 改用 logger.exception 记录完整堆栈，避免静默失败
            logger.exception(f"加载因子数据失败: {data_path}")
            # C2 修复: 显式置空 self.factor_data，避免 None 反复触发重载
            # 原 bug: except 分支 return {} 但未赋值 self.factor_data，导致后续
            # extract_factor_values 反复调用 load_factor_data（HDF I/O × N 因子）
            self.factor_data = {}
            return {}
    
    @staticmethod
    def _parse_rule(rule_value: str) -> Tuple[str, float]:
        """
        解析过滤规则值，返回 (operator, threshold)。

        支持双字符操作符 (>=, <=, ==, !=) 和单字符操作符 (<, >)。
        修复: 原实现 rule_value[0] 只能取单字符，导致 '<=' / '>=' 解析为
        float('=3') 报错；且 '=' / '!' 不匹配任何分支使 condition_met 未定义。
        """
        if rule_value.startswith(('>=', '<=', '==', '!=')):
            return rule_value[:2], float(rule_value[2:])
        if rule_value and rule_value[0] in ('<', '>'):
            return rule_value[0], float(rule_value[1:])
        # 默认视为 '<'
        return '<', float(rule_value)

    @staticmethod
    def _compare(value, operator: str, threshold: float) -> bool:
        """根据 operator 比较 value 与 threshold，统一处理所有比较符。"""
        if operator == '<':
            return value < threshold
        if operator == '<=':
            return value <= threshold
        if operator == '>':
            return value > threshold
        if operator == '>=':
            return value >= threshold
        if operator == '==':
            return value == threshold
        if operator == '!=':
            return value != threshold
        return False

    def apply_pre_filter(self, data: Dict = None) -> Dict:
        """
        应用前置过滤条件（横截面排名语义，与回测 delete_pre_filter 对齐）。

        修复:
        - rank/pct 改为全市场横截面排名（原实现用基金自身历史排名，语义错误）。
        - operator 解析支持双字符 (>=, <=, ==, !=)。
        - condition_met 在所有分支均被初始化，避免 NameError。
        - 与 capital_growth.delete_pre_filter 一致: rank 降序（值最大=rank 1），
          pct 为百分位 0-100（值越大 pct 越大）。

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

        # 第一阶段: 预计算 rank/pct 因子的横截面排名和百分位
        # cross_section[factor_col] = {symbol: (rank, percentile)}
        cross_section = {}
        for factor_name, factor_param, filter_rule, _ in self.pre_filter_factors:
            factor_col = f'{factor_name}_{factor_param}'
            rule_type = filter_rule.split(':', 1)[0]
            if rule_type not in ('rank', 'pct'):
                continue
            # 收集所有基金最新一日的因子值，做横截面排名
            records = []
            for symbol, df in data.items():
                if factor_col not in df.columns:
                    continue
                fv = df[factor_col].dropna()
                if len(fv) == 0:
                    continue
                records.append((symbol, fv.iloc[-1]))
            if not records:
                continue
            temp = pd.DataFrame(records, columns=['symbol', 'value'])
            # 降序排名: 值最大 = rank 1（与 capital_growth.delete_pre_filter 一致）
            temp['rank'] = temp['value'].rank(ascending=False)
            # 百分位 0-100: 值越大 pct 越大
            temp['pct'] = (temp['value'].rank() - 1) / len(temp) * 100
            cross_section[factor_col] = {
                row['symbol']: (row['rank'], row['pct']) for _, row in temp.iterrows()
            }

        # 第二阶段: 逐只基金判断过滤条件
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
                # M1-2 修复: filter_rule 缺 ':' 时 split 会抛 ValueError 中断整个基金循环
                # 改为安全解析，缺冒号则跳过该规则并记录 warning
                if ':' not in filter_rule:
                    logger.warning(f"基金 {symbol} 因子 {factor_col} 的过滤规则 '{filter_rule}' 缺少 ':'，跳过该规则")
                    continue
                rule_type, rule_value = filter_rule.split(':', 1)

                # 获取因子值
                factor_values = df[factor_col].dropna()

                if len(factor_values) == 0:
                    keep_fund = False
                    break

                operator, threshold = self._parse_rule(rule_value)
                condition_met = False  # 始终初始化，避免 NameError

                if rule_type == 'rank':
                    # 横截面排名（降序: 值最大 = rank 1）
                    cs = cross_section.get(factor_col, {})
                    if symbol not in cs:
                        keep_fund = False
                        break
                    condition_met = self._compare(cs[symbol][0], operator, threshold)

                elif rule_type == 'pct':
                    # 横截面百分位（0-100，值越大 pct 越大）
                    cs = cross_section.get(factor_col, {})
                    if symbol not in cs:
                        keep_fund = False
                        break
                    condition_met = self._compare(cs[symbol][1], operator, threshold)

                elif rule_type == 'val':
                    # 数值过滤（基金自身最新值）
                    condition_met = self._compare(factor_values.iloc[-1], operator, threshold)

                else:
                    print(f"  警告: 未知的过滤规则类型 {rule_type}")
                    keep_fund = False
                    break

                # 根据 keep_condition 决定是否保留基金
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

    def _get_filtered_data(self, use_pre_filter: bool) -> Dict:
        """P1-6: 缓存 filtered_data，避免 N 个因子循环时重复调用 apply_pre_filter。"""
        if use_pre_filter not in self._filtered_cache:
            if use_pre_filter:
                self._filtered_cache[use_pre_filter] = self.apply_pre_filter()
            else:
                self._filtered_cache[use_pre_filter] = self.factor_data
        return self._filtered_cache[use_pre_filter]

    def _get_future_return_frame(self, use_pre_filter: bool) -> pd.DataFrame:
        """
        P1-6: 缓存 future_return 帧（date, symbol, future_return）。

        future_return 仅依赖 holding_period 与 daily_change，与具体因子无关。
        原实现每次 extract_factor_values 都对每只基金重算一遍 shift+累加，
        N 个因子场景下重复计算 N 次。改为一次性构造并缓存。
        """
        if use_pre_filter in self._fr_cache:
            return self._fr_cache[use_pre_filter]

        filtered_data = self._get_filtered_data(use_pre_filter)
        frames = []
        for symbol, df in filtered_data.items():
            if 'daily_change' not in df.columns or len(df) == 0:
                continue
            fr = df['daily_change'].shift(-1)
            for i in range(2, self.holding_period + 1):
                fr = fr + df['daily_change'].shift(-i)
            sub = pd.DataFrame({
                'date': df['date'],
                'symbol': symbol,
                'future_return': fr,
            })
            frames.append(sub)

        if frames:
            frame = pd.concat(frames, ignore_index=True)
            frame['date'] = pd.to_datetime(frame['date'])
            frame = frame.dropna(subset=['future_return'])
        else:
            frame = pd.DataFrame(columns=['date', 'symbol', 'future_return'])

        self._fr_cache[use_pre_filter] = frame
        return frame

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

        # P1-6: 复用缓存的 filtered_data，避免 N 因子循环时重复过滤
        filtered_data = self._get_filtered_data(use_pre_filter)

        factor_col = f'{factor_name}_{factor_param}'
        all_data = []

        for symbol, df in filtered_data.items():
            if factor_col not in df.columns:
                continue
            factor_df = df[['date', factor_col]].copy()
            factor_df['symbol'] = symbol
            all_data.append(factor_df)

        if not all_data:
            return pd.DataFrame()

        factor_only = pd.concat(all_data, ignore_index=True)
        factor_only['date'] = pd.to_datetime(factor_only['date'])
        factor_only = factor_only.dropna(subset=[factor_col])

        # P1-6: 合并缓存的 future_return 帧（避免重复计算 shift+累加）
        fr_frame = self._get_future_return_frame(use_pre_filter)
        result = factor_only.merge(fr_frame, on=['date', 'symbol'], how='inner')
        # future_return 帧已 dropna，此处只需确保 factor_col 非空
        result = result.dropna(subset=[factor_col, 'future_return'])
        return result

    def calculate_ic(self, factor_df: pd.DataFrame, factor_col: str) -> Dict:
        """
        计算因子IC值（信息系数）

        P1-7: 向量化实现，替代原 groupby.apply(lambda x: x.corr(...))。
        原实现逐日期调用 Python 函数，日期数多时极慢（每个日期一次 Python 调用）。
        改用 groupby.transform 做去均值 + 向量化聚合，性能提升 10×+。

        Pearson 相关系数 = Σ((f-f̄)(r-r̄)) / sqrt(Σ(f-f̄)² · Σ(r-r̄)²)
        其中 f̄、r̄ 为每个日期组内的均值。

        Parameters:
        factor_df (pd.DataFrame): 包含因子值和未来收益的数据
        factor_col (str): 因子列名

        Returns:
            dict: IC统计信息
        """
        if factor_df.empty:
            return {
                'IC_mean': 0, 'IC_std': 0, 'ICIR': 0,
                'IC_positive_ratio': 0, 'IC_abs_mean': 0,
            }

        # 修复 H-9: 显式预检全 NaN 列，记录警告而非静默返回零值
        # 原实现依赖 dropna 后 factor_df.empty 间接捕获，但无日志，难以排查
        if factor_df[factor_col].isna().all():
            logger.warning(f"因子 {factor_col} 全为 NaN，跳过 IC 计算")
            return {
                'IC_mean': 0, 'IC_std': 0, 'ICIR': 0,
                'IC_positive_ratio': 0, 'IC_abs_mean': 0,
            }
        if factor_df['future_return'].isna().all():
            logger.warning(f"future_return 全为 NaN（因子 {factor_col}），跳过 IC 计算")
            return {
                'IC_mean': 0, 'IC_std': 0, 'ICIR': 0,
                'IC_positive_ratio': 0, 'IC_abs_mean': 0,
            }

        # P1-7: 先 dropna 保证只用 factor 与 future_return 都非空的行，
        # 与原 pandas.Series.corr() 的 pairwise complete 语义一致。
        # 否则 transform('mean') 会因跳过 NaN 的行集不同而产生微小偏差。
        factor_df = factor_df.dropna(subset=[factor_col, 'future_return'])
        if factor_df.empty:
            return {
                'IC_mean': 0, 'IC_std': 0, 'ICIR': 0,
                'IC_positive_ratio': 0, 'IC_abs_mean': 0,
            }

        g = factor_df.groupby('date')
        # 组内去均值
        f_dev = factor_df[factor_col] - g[factor_col].transform('mean')
        r_dev = factor_df['future_return'] - g['future_return'].transform('mean')

        cov = f_dev * r_dev
        ss_f = f_dev * f_dev
        ss_r = r_dev * r_dev

        dates = factor_df['date']
        cov_sum = cov.groupby(dates).sum()
        ss_f_sum = ss_f.groupby(dates).sum()
        ss_r_sum = ss_r.groupby(dates).sum()

        denom = np.sqrt(ss_f_sum * ss_r_sum)
        # 分母为 0（某日因子值或收益全相同）时置 NaN 后丢弃
        ic_series = (cov_sum / denom.replace(0, np.nan)).dropna()

        if len(ic_series) == 0:
            return {
                'IC_mean': 0, 'IC_std': 0, 'ICIR': 0,
                'IC_positive_ratio': 0, 'IC_abs_mean': 0,
            }

        ic_std = ic_series.std()
        # M1-9 修复: 单日数据时 ic_series.std() 返回 NaN（pandas 默认 ddof=1），
        # `NaN != 0` 为 True 会让 ICIR = mean/NaN = NaN，污染下游排名
        # 改为同时检查 NaN
        if pd.isna(ic_std) or ic_std == 0:
            icir_value = 0
        else:
            icir_value = ic_series.mean() / ic_std
        ic_stats = {
            'IC_mean': ic_series.mean(),
            'IC_std': 0 if pd.isna(ic_std) else ic_std,
            'ICIR': icir_value,
            'IC_positive_ratio': (ic_series > 0).mean(),
            'IC_abs_mean': ic_series.abs().mean(),
        }
        return ic_stats
    
    def group_analysis(self, factor_df: pd.DataFrame, factor_col: str,
                      n_groups: int = 10) -> Tuple[pd.DataFrame, pd.DataFrame, List]:
        """
        因子分组分析（向量化，正确处理基金数 < n_groups 的情况）。

        修复: 原实现 group_size = len // n_groups，当某日基金数 < n_groups 时
        group_size=0，前 n-1 组全空、最后一组塞下全部，分组净值失真。
        改用 pd.qcut 自动处理不足，并补齐缺失组列。

        Parameters:
        factor_df (pd.DataFrame): 包含因子值和未来收益的数据
        factor_col (str): 因子列名
        n_groups (int): 分组数量

        Returns:
        tuple: (分组净值曲线, 分组收益统计, 分组标签)
        """
        labels = [f'第{i}组' for i in range(1, n_groups + 1)]

        if factor_df.empty:
            empty_curve = pd.DataFrame(columns=range(1, n_groups + 1))
            return empty_curve, pd.DataFrame({'groups': labels, 'asset': [0.0] * n_groups}), labels

        # 对每个日期的因子值分组，基金数不足时退化为实际组数
        def _assign_group(s):
            valid = s.dropna()
            if len(valid) == 0:
                return pd.Series(pd.NA, index=s.index)
            n = min(n_groups, len(valid))
            try:
                grp_labels = pd.qcut(valid, n, labels=range(1, n + 1), duplicates='drop')
            except (ValueError, IndexError):
                # 极端情况（值全相同等）退化为单组
                grp_labels = pd.Series(1, index=valid.index)
            return pd.Series(grp_labels, index=valid.index).reindex(s.index)

        factor_df = factor_df.copy()
        factor_df['group'] = factor_df.groupby('date', group_keys=False)[factor_col].transform(_assign_group)

        # 按日期+分组计算平均收益（向量化）
        valid = factor_df.dropna(subset=['group']).copy()
        if valid.empty:
            empty_curve = pd.DataFrame(columns=range(1, n_groups + 1))
            return empty_curve, pd.DataFrame({'groups': labels, 'asset': [0.0] * n_groups}), labels
        valid['group'] = valid['group'].astype(int)
        group_returns = valid.groupby(['date', 'group'])['future_return'].mean().unstack('group').fillna(0)

        # 补齐缺失的组列（基金数不足的日期没有高组号）
        for g in range(1, n_groups + 1):
            if g not in group_returns.columns:
                group_returns[g] = 0.0
        group_returns = group_returns[sorted(group_returns.columns)]

        # 计算累计净值
        group_curve = (1 + group_returns).cumprod()

        # 计算分组最终收益
        group_final_return = group_curve.iloc[-1] - 1
        bar_df = pd.DataFrame({
            'groups': labels,
            'asset': [float(group_final_return.get(g, 0.0)) for g in range(1, n_groups + 1)]
        })

        return group_curve, bar_df, labels
    
    def factor_correlation_analysis(self, factor_names: List[Tuple[str, int]]) -> pd.DataFrame:
        """
        因子相关性分析

        P2-8: 原实现对每个因子都遍历一次 self.factor_data 并逐基金 copy+concat，
        N 个因子 = N 次遍历 + N×基金数 次小 DataFrame 拼接，碎片化严重。
        改为一次遍历收集所有目标因子列，再统一 concat，性能显著提升。

        Parameters:
        factor_names (list): 因子名称和参数列表，如 [('Cci_EMA', 60), ('PctChange', 3)]

        Returns:
            pd.DataFrame: 因子相关性矩阵
        """
        target_cols = [f'{fn}_{fp}' for fn, fp in factor_names]

        # P2-8: 一次遍历 self.factor_data，收集所有目标因子列
        chunks = []
        for symbol, df in self.factor_data.items():
            available = [c for c in target_cols if c in df.columns]
            if not available:
                continue
            sub = df[['date'] + available].copy()
            sub['symbol'] = symbol
            chunks.append(sub)

        if not chunks:
            return pd.DataFrame()

        long_df = pd.concat(chunks, ignore_index=True)
        long_df['date'] = pd.to_datetime(long_df['date'])
        factors_df = long_df.set_index(['date', 'symbol'])

        if factors_df.shape[1] < 2:
            print("需要至少2个因子进行相关性分析")
            return pd.DataFrame()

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
            # m11 修复: 空列表保护，避免 1.0/n_factors 除零
            if n_factors == 0:
                return weights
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
        # M1-1 修复: 单分组（len=1）时除零；标准化到 [-1, 1]
        monotonicity_score = monotonicity / (len(group_returns) - 1) if len(group_returns) > 1 else 0
        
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
            print("使用前置过滤条件")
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
        
        print("\nIC统计:")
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
        print("开始多因子分析")
        if use_pre_filter:
            print("使用前置过滤条件")
        print(f"{'='*60}")
        
        results = {}
        factor_names = []
        
        # 分析每个因子
        for factor_name, factor_param in factor_configs:
            # m12 修复: 单因子异常不应中断整个循环
            # 原 bug: analyze_single_factor 抛异常会中断 analyze_multiple_factors，
            # 导致后续因子均未分析，综合报告缺失
            try:
                result = self.analyze_single_factor(factor_name, factor_param, n_groups, use_pre_filter)
            except Exception:
                logger.exception(f"分析因子 {factor_name}_{factor_param} 时异常，跳过该因子")
                result = None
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
        html_content = """
<!DOCTYPE html>
<html lang="zh-CN">
<head>
    <meta charset="UTF-8">
    <meta name="viewport" content="width=device-width, initial-scale=1.0">
    <title>多因子综合分析报告</title>
    <style>
        body {
            font-family: 'Microsoft YaHei', Arial, sans-serif;
            margin: 20px;
            background-color: #f5f5f5;
        }
        .container {
            max-width: 1400px;
            margin: 0 auto;
            background-color: white;
            padding: 30px;
            border-radius: 10px;
            box-shadow: 0 2px 10px rgba(0,0,0,0.1);
        }
        h1 {
            color: #333;
            text-align: center;
            border-bottom: 3px solid #4CAF50;
            padding-bottom: 10px;
        }
        h2 {
            color: #555;
            margin-top: 30px;
        }
        table {
            width: 100%;
            border-collapse: collapse;
            margin: 20px 0;
        }
        th, td {
            border: 1px solid #ddd;
            padding: 12px;
            text-align: center;
        }
        th {
            background-color: #4CAF50;
            color: white;
        }
        tr:nth-child(even) {
            background-color: #f2f2f2;
        }
        .positive {
            color: green;
            font-weight: bold;
        }
        .negative {
            color: red;
            font-weight: bold;
        }
        .factor-link {
            color: #4CAF50;
            text-decoration: none;
        }
        .factor-link:hover {
            text-decoration: underline;
        }
        .timestamp {
            text-align: right;
            color: #999;
            font-size: 12px;
            margin-top: 30px;
        }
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
            # m16 修复: HTML 内嵌的 Windows 反斜杠路径在浏览器中无法点击
            # 改用 file:/// 协议 + 正斜杠
            import pathlib
            try:
                report_uri = pathlib.Path(report_path).resolve().as_uri()
            except Exception:
                report_uri = report_path

            html_content += f"""
            <tr>
                <td>{factor_key}</td>
                <td class="{'positive' if row['IC均值'] > 0 else 'negative'}">{row['IC均值']:.4f}</td>
                <td class="{'positive' if row['ICIR'] > 0 else 'negative'}">{row['ICIR']:.4f}</td>
                <td>{row['IC正占比']:.2%}</td>
                <td class="{'positive' if row['多空收益'] > 0 else 'negative'}">{row['多空收益']:.2%}</td>
                <td><a href="{report_uri}" class="factor-link" target="_blank">查看</a></td>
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
            html_content += """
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


def run_factor_analysis(use_pre_filter: bool = True, skip_factor_calculation: bool = False):
    """
    运行因子分析主函数

    Parameters:
    use_pre_filter (bool): 是否使用前置过滤，默认为True
    skip_factor_calculation (bool): 是否跳过因子计算（True=直接加载已计算的因子数据）
    """
    print("="*60)
    print("基金轮动策略 - 因子分析模块")
    if use_pre_filter:
        print("启用前置过滤")
    else:
        print("不使用前置过滤")
    print("="*60)

    if skip_factor_calculation:
        print("\n跳过因子计算，直接加载已计算的因子数据...")
    else:
        print("\n步骤1: 准备数据...")
        prepare_data(config)

        print("\n步骤2: 计算因子...")
        calc_factors(config)

    print("\n步骤3: 加载因子数据...")
    analyzer = FactorAnalyzer()
    analyzer.load_factor_data()

    factor_configs = []
    for factor_name, sort_order, factor_param, weight in config.screening_factors:
        # m2 修复: if/else 两分支代码完全相同，移除冗余条件判断
        factor_configs.append((factor_name, factor_param))

    print(f"\n从 config.py 加载了 {len(factor_configs)} 个因子配置")
    print("因子分析模式：每个因子独立分析")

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
    import argparse
    parser = argparse.ArgumentParser(description='因子分析模块')
    parser.add_argument('--skip-calc', action='store_true', help='跳过因子计算，直接加载已计算的因子数据')
    parser.add_argument('--no-pre-filter', action='store_true', help='不使用前置过滤')
    args = parser.parse_args()

    run_factor_analysis(
        use_pre_filter=not args.no_pre_filter,
        skip_factor_calculation=args.skip_calc
    )
