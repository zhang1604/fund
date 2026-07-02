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
import logging
import importlib
import shutil
from datetime import datetime
from tqdm import tqdm
import warnings
import copy
from pathlib import Path
from itertools import product
warnings.filterwarnings('ignore', category=FutureWarning)
warnings.filterwarnings('ignore', category=DeprecationWarning)

# 添加项目根目录到Python路径
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import config
from program.step1_prepare_data import prepare_data
from program.step2_calculate_factors import load_from_hdf, calc_factors
from program.step4_simulate_performance import evaluate_strategy_detailed
from program.utils.capital_growth import calculate_capital_growth

# 设置中文字体
plt.rcParams['font.sans-serif'] = ['SimHei', 'Arial Unicode MS', 'DejaVu Sans']
plt.rcParams['axes.unicode_minus'] = False

# 配置日志
logger = logging.getLogger('tool2_factors_search')
logger.setLevel(logging.INFO)
if not logger.handlers:
    _handler = logging.StreamHandler()
    _handler.setFormatter(logging.Formatter('%(asctime)s [%(levelname)s] %(message)s', datefmt='%H:%M:%S'))
    logger.addHandler(_handler)


# ---------------------------------------------------------------------------
# 增量因子计算辅助函数（避免每次迭代重算全量因子 + 读写磁盘）
# ---------------------------------------------------------------------------

def _import_factor_module(factor_name):
    """
    导入因子模块，兼容 factors/ 和 factors/Alpha_factors/ 两种路径

    Parameters:
    factor_name (str): 因子模块名称

    Returns:
    module or None: 因子模块，导入失败返回 None
    """
    for module_path in [f'factors.{factor_name}', f'factors.Alpha_factors.{factor_name}']:
        try:
            return importlib.import_module(module_path)
        except Exception:
            continue
    return None


def _compute_factor_incremental(fund_data, factor_name, factor_param):
    """
    增量计算单个因子列并添加到 fund_data 中（纯内存操作，无磁盘 I/O）

    Parameters:
    fund_data (dict): 基金数据字典（会被原地修改）
    factor_name (str): 因子名称
    factor_param: 因子参数

    Returns:
    str: 新增的因子列名（用于后续清理）
    """
    factor_col_name = f'{factor_name}_{factor_param}'

    factor_module = _import_factor_module(factor_name)
    if factor_module is None:
        raise ImportError(
            f"无法导入因子 {factor_name}，"
            f"已尝试: factors/{factor_name}.py 和 factors/Alpha_factors/{factor_name}.py"
        )

    signal_func = getattr(factor_module, 'signal')

    for symbol, df in fund_data.items():
        # 若该列已存在（原始 config 已包含同名同参因子），跳过
        if factor_col_name in df.columns:
            continue
        try:
            fund_data[symbol] = signal_func(df, factor_param, factor_col_name)
            fund_data[symbol][factor_col_name] = fund_data[symbol][factor_col_name].fillna(0)
        except Exception as e:
            logger.warning(f"计算因子 {factor_name} 时基金 {symbol} 出错: {e}")
            if factor_col_name not in fund_data[symbol].columns:
                fund_data[symbol][factor_col_name] = 0

    return factor_col_name


def _remove_factor_column(fund_data, factor_col_name):
    """从 fund_data 中移除指定因子列（原地修改）"""
    for symbol in fund_data:
        if factor_col_name in fund_data[symbol].columns:
            fund_data[symbol] = fund_data[symbol].drop(columns=[factor_col_name])


class _ScopedFactorConfig:
    """临时覆盖 factor_config 的配置包装器（修复 P1-2）。

    仅 factor_config 使用传入的副本，其余属性透传到 base_config。
    这样 evaluate_single_factor 不再原地修改全局 config，即使崩溃
    也不会污染下一次 prepare_data / calc_factors 的因子列表。
    """

    def __init__(self, base_config, factor_config_override):
        # 用 object.__setattr__ 避免触发自定义 __setattr__（此处未定义，安全）
        self._base = base_config
        self.factor_config = factor_config_override

    def __getattr__(self, name):
        return getattr(self._base, name)


class SimpleFactorOptimizer:
    """
    简化的因子参数优化器
    
    核心优化：迭代过程中使用内存数据流，避免每次迭代读写磁盘。
    仅在 load_data 阶段执行一次 prepare_data + calc_factors（磁盘），
    后续每轮迭代只增量计算新因子列 + 内存回测，不再触碰 HDF 文件。
    """

    def __init__(self, config, target_metric='sharpe_ratio', factor_type='screening', ascending=False):
        """
        初始化优化器

        Parameters:
        config: 配置对象
        target_metric (str): 目标指标
        factor_type (str): 因子类型 ('screening', 'pre_filter', 'post_filter')
        ascending (bool): 排序方式（True=升序，False=降序）
        """
        self.config = config
        self.target_metric = target_metric
        self.factor_type = factor_type
        self.ascending = ascending

        # 创建输出目录
        self.output_dir = str(Path(__file__).resolve().parent.parent / 'data' / '参数搜索结果')
        os.makedirs(self.output_dir, exist_ok=True)

        # 保存原始配置（deepcopy 防止迭代间交叉污染）
        self.original_config = {
            'screening_factors': copy.deepcopy(config.factor_config.get('screening_factors', [])),
            'pre_filter_factors': copy.deepcopy(config.factor_config.get('pre_filter_factors', [])),
            'post_filter_factors': copy.deepcopy(config.factor_config.get('post_filter_factors', [])),
        }

        # HDF 缓存备份路径（优化结束后恢复原始缓存）
        self._cache_file = None
        self._cache_backup = None

    def load_data(self):
        """
        加载数据（仅调用一次，后续迭代在内存中增量计算）
        自动备份 HDF 缓存，优化结束后通过 restore_cache() 恢复。

        Returns:
        dict: 基金数据字典
        """
        logger.info("准备数据（确保缓存与当前config参数一致）...")
        prepare_data(self.config)

        logger.info("计算因子...")
        fund_data = calc_factors(self.config)

        # 备份 HDF 缓存文件，防止迭代过程污染
        fund_path = self.config.data_config.get('fund_path')
        self._cache_file = os.path.join(fund_path, 'cache', 'fund_data_with_factors.h5')
        self._cache_backup = self._cache_file + '.tool2_backup'
        if os.path.exists(self._cache_file):
            shutil.copy2(self._cache_file, self._cache_backup)
            logger.info(f"已备份 HDF 缓存 → {self._cache_backup}")

        logger.info(f"数据加载完成，共 {len(fund_data)} 只基金")
        return fund_data

    def restore_cache(self):
        """优化结束后恢复原始 HDF 缓存文件，防止迭代过程污染下游工具"""
        if self._cache_backup and os.path.exists(self._cache_backup):
            shutil.copy2(self._cache_backup, self._cache_file)
            os.remove(self._cache_backup)
            logger.info("已恢复原始 HDF 缓存文件")
        elif self._cache_file and os.path.exists(self._cache_file):
            # 没有备份但缓存已被污染 → 用原始 config 重新计算
            logger.info("未找到备份，重新计算原始 HDF 缓存...")
            calc_factors(self.config)
            logger.info("原始 HDF 缓存已恢复")

    def evaluate_single_factor(self, fund_data, factor_name, factor_param,
                               filter_rule=None, keep_condition=None):
        """
        评估单个因子参数（纯内存数据流，无磁盘 I/O）

        核心流程：
        1. 增量计算新因子列到 fund_data（内存）
        2. 修改 config → 内存回测 → 获取评估指标
        3. 清理增量因子列 + 恢复 config

        Parameters:
        fund_data (dict): 基金数据字典（会被原地修改后恢复）
        factor_name (str): 因子名称
        factor_param: 因子参数
        filter_rule (str): 过滤规则（仅对 pre_filter 和 post_filter 有效）
        keep_condition (bool): 保留条件（仅对 pre_filter 和 post_filter 有效）

        Returns:
        dict: 评估结果，失败返回 None
        """
        logger.info(f"评估因子: {factor_name}, 参数: {factor_param}")

        # 修复 P1-2: 不再原地修改全局 self.config.factor_config。
        # 改为构建独立的 trial_factor_config 并通过 _ScopedFactorConfig 透传，
        # 即使崩溃也不会污染全局 config（避免下一次 prepare_data/calc_factors 用错因子）。
        base_fc = self.config.factor_config
        trial_screening = copy.deepcopy(base_fc.get('screening_factors', []))
        trial_pre_filter = copy.deepcopy(base_fc.get('pre_filter_factors', []))
        trial_post_filter = copy.deepcopy(base_fc.get('post_filter_factors', []))

        factor_col_name = None

        try:
            # 构建本 trial 的因子配置（仅作用于局部副本，不碰全局）
            if self.factor_type == 'screening':
                trial_screening = trial_screening + [
                    (factor_name, self.ascending, factor_param, 1.0)
                ]
            elif self.factor_type == 'pre_filter':
                if filter_rule is None or keep_condition is None:
                    raise ValueError("前置过滤因子需要提供 filter_rule 和 keep_condition 参数")
                trial_pre_filter = trial_pre_filter + [
                    (factor_name, factor_param, filter_rule, keep_condition)
                ]
            elif self.factor_type == 'post_filter':
                if filter_rule is None or keep_condition is None:
                    raise ValueError("后置过滤因子需要提供 filter_rule 和 keep_condition 参数")
                trial_post_filter = trial_post_filter + [
                    (factor_name, factor_param, filter_rule, keep_condition)
                ]

            # 增量计算因子列（纯内存，无磁盘 I/O）
            factor_col_name = _compute_factor_incremental(fund_data, factor_name, factor_param)

            # 直接调用 calculate_capital_growth，传入内存中的 fund_data + 局部 config
            # 绕过 select_funds，避免冗余 HDF 读取 + 冗余输出
            trial_config = _ScopedFactorConfig(self.config, {
                'screening_factors': trial_screening,
                'pre_filter_factors': trial_pre_filter,
                'post_filter_factors': trial_post_filter,
            })
            offset = getattr(self.config, 'offset_list', [0])
            offset_val = offset[0] if isinstance(offset, list) and offset else 0
            capital_df, _ = calculate_capital_growth(
                trial_config,
                offset=offset_val,
                fund_data=fund_data,
                verbose=False,
            )

            if not capital_df.empty and 'capital' in capital_df.columns:
                # 评估策略表现（skip_chart=True 避免每次迭代生成 Plotly HTML）
                evaluation_results = evaluate_strategy_detailed(capital_df, skip_chart=True)
                eval_result = evaluation_results['evaluation']

                result = {
                    'factor_name': factor_name,
                    'factor_param': factor_param,
                    'keep_condition': keep_condition,
                    'score': eval_result.get(self.target_metric, 0),
                    'metrics': eval_result,
                }

                logger.info(
                    f"  {self.target_metric}: {eval_result.get(self.target_metric, 0):.4f} | "
                    f"年化: {eval_result.get('annual_return', 0):.2f}% | "
                    f"回撤: {eval_result.get('max_drawdown', 0):.2f}% | "
                    f"夏普: {eval_result.get('sharpe_ratio', 0):.4f}"
                )
                return result
            else:
                logger.warning(f"因子 {factor_name} (参数={factor_param}) 未能获取资金曲线数据")
                return None

        except Exception as e:
            logger.exception(f"评估因子 {factor_name} (参数={factor_param}) 时发生错误")
            return None

        finally:
            # 清理增量因子列（全局 config 无需恢复——从未被修改）
            if factor_col_name:
                _remove_factor_column(fund_data, factor_col_name)

    def search_factor_params(self, factor_name, param_values, fund_data=None,
                             filter_rule=None, keep_condition=None):
        """
        搜索单个因子的最佳参数

        Parameters:
        factor_name (str): 因子名称
        param_values: 参数值，支持两种格式：
            - 单参数: list/range，如 [10, 11, 12] 或 range(10, 13)
            - 多参数: tuple of list/range，如 (range(10,12), range(15,17)) 会生成笛卡尔积组合
        fund_data (dict): 基金数据字典
        filter_rule (str): 过滤规则（仅对 pre_filter 和 post_filter 有效）
        keep_condition (bool): 保留条件（仅对 pre_filter 和 post_filter 有效）

        Returns:
        pd.DataFrame: 优化结果
        """
        logger.info(f"开始搜索因子 {factor_name} 的最佳参数")
        logger.info(f"  因子类型: {self.factor_type} | 目标指标: {self.target_metric}")
        if filter_rule:
            logger.info(f"  过滤规则: {filter_rule}")
        if keep_condition is not None:
            logger.info(f"  保留条件: {keep_condition}")

        if isinstance(param_values, tuple):
            expanded_params = list(product(*param_values))
            if len(expanded_params) > 0 and isinstance(expanded_params[0], tuple) and len(expanded_params[0]) == 1:
                expanded_params = [p[0] for p in expanded_params]
        else:
            expanded_params = list(param_values)

        logger.info(f"  参数组合数: {len(expanded_params)}")

        results = []

        for i, param in enumerate(expanded_params, 1):
            logger.info(f"[{i}/{len(expanded_params)}] 测试参数: {param}")

            eval_result = self.evaluate_single_factor(
                fund_data=fund_data,
                factor_name=factor_name,
                factor_param=param,
                filter_rule=filter_rule,
                keep_condition=keep_condition,
            )

            if eval_result is not None:
                result = {
                    'iteration': i,
                    'factor_name': eval_result['factor_name'],
                    'factor_param': eval_result['factor_param'],
                    'keep_condition': eval_result.get('keep_condition'),
                    'score': eval_result['score'],
                    **eval_result['metrics'],
                }
                results.append(result)
            else:
                logger.warning(f"  [{i}/{len(expanded_params)}] 参数 {param} 评估失败")

        return pd.DataFrame(results)


def plot_simple_histogram(results_df, factor_name, target_metric='sharpe_ratio', output_dir='data/参数搜索结果'):
    """
    绘制参数与目标指标的柱状图

    Parameters:
    results_df (pd.DataFrame): 优化结果
    factor_name (str): 因子名称
    target_metric (str): 目标指标
    output_dir (str): 输出目录

    Returns:
    str: 图片保存路径
    """
    if results_df.empty:
        logger.warning("没有结果数据，无法绘制图表")
        return None

    # 创建输出目录
    timestamp = datetime.now().strftime('%Y%m%d_%H%M%S')
    os.makedirs(output_dir, exist_ok=True)

    # 修复问题 5.2: 按 target_metric 而非硬编码 cumulative_net_value 排序
    # 兼容: 若 target_metric 列不存在，回退到 cumulative_net_value
    sort_col = target_metric if target_metric in results_df.columns else 'cumulative_net_value'
    if sort_col not in results_df.columns:
        logger.warning(f"结果中无 {target_metric} 或 cumulative_net_value 列，无法绘图")
        return None

    best_idx = results_df[sort_col].idxmax()
    best_result = results_df.loc[best_idx]

    # 绘制柱状图
    fig, ax = plt.subplots(figsize=(10, 6))

    results_df_sorted = results_df.sort_values('factor_param')
    results_df_sorted['param_label'] = results_df_sorted['factor_param'].apply(
        lambda x: str(x) if not isinstance(x, (int, float)) else x
    )

    bars = ax.bar(results_df_sorted['param_label'], results_df_sorted[sort_col],
                  color='steelblue', edgecolor='black', alpha=0.7, width=0.6)

    # 标记最佳值
    best_param = best_result['factor_param']
    best_bar_idx = results_df_sorted[results_df_sorted['factor_param'] == best_param].index[0]
    bars[best_bar_idx].set_color('red')
    bars[best_bar_idx].set_edgecolor('black')

    # 在柱子上显示数值
    for i, (param, value) in enumerate(zip(results_df_sorted['param_label'], results_df_sorted[sort_col])):
        ax.text(i, value + 0.01, f'{value:.2f}', ha='center', va='bottom', fontsize=8)

    # 标记平均值
    mean_value = results_df[sort_col].mean()
    ax.axhline(mean_value, color='green', linestyle='--',
               linewidth=2, label=f'平均 {sort_col}: {mean_value:.2f}')

    # 设置标签和标题
    ax.set_xlabel('参数值 (factor_param)', fontfamily='SimHei', fontsize=12)
    ax.set_ylabel(f'{sort_col}', fontfamily='SimHei', fontsize=12)
    ax.set_title(f'因子 {factor_name} 参数搜索结果 - {sort_col}', fontfamily='SimHei', fontsize=14)
    ax.legend(fontsize=10)
    ax.grid(True, alpha=0.3, axis='y')

    plt.tight_layout()

    # 保存图片
    image_path = os.path.join(output_dir, f'{factor_name}_optimization_{timestamp}.png')
    plt.savefig(image_path, dpi=300, bbox_inches='tight')
    plt.close()

    logger.info(f"图表已保存到: {image_path}")
    return image_path


def save_results(results_df, factor_name, output_dir='data/参数搜索结果'):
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
        logger.warning("没有结果数据，无法保存")
        return None

    # 创建输出目录
    os.makedirs(output_dir, exist_ok=True)

    # 生成时间戳
    timestamp = datetime.now().strftime('%Y%m%d_%H%M%S')

    # 保存CSV
    csv_path = os.path.join(output_dir, f'{factor_name}_results_{timestamp}.csv')
    results_df.to_csv(csv_path, index=False, encoding='utf-8-sig')

    logger.info(f"优化结果已保存到: {csv_path}")
    return csv_path


def run_simple_optimization(factor_name, param_values, target_metric='sharpe_ratio',
                            factor_type='screening', filter_rule=None, keep_condition=None,
                            ascending=False, output_dir='data/参数搜索结果',
                            fund_data=None, optimizer=None):
    """
    运行简化的因子参数优化

    Parameters:
    factor_name (str): 因子名称
    param_values (list): 参数值列表
    target_metric (str): 目标指标
    factor_type (str): 因子类型 ('screening', 'pre_filter', 'post_filter')
    filter_rule (str): 过滤规则（仅对 pre_filter 和 post_filter 有效）
    keep_condition (bool): 保留条件（仅对 pre_filter 和 post_filter 有效）
    ascending (bool): 排序方式（True=升序，False=降序）
    output_dir (str): 输出目录
    fund_data (dict): 预加载的基金数据（传入时跳过 load_data，避免重复磁盘 I/O）
    optimizer (SimpleFactorOptimizer): 预创建的优化器（传入时复用，避免重复创建）

    Returns:
    tuple: (results_df, csv_path, image_path)
    """
    # 创建或复用优化器
    if optimizer is None:
        optimizer = SimpleFactorOptimizer(
            config=config,
            target_metric=target_metric,
            factor_type=factor_type,
            ascending=ascending,
        )

    # 加载或复用数据
    need_restore = False
    if fund_data is None:
        fund_data = optimizer.load_data()
        need_restore = True

    # 动态调整优化器属性（支持同一优化器在不同因子类型间切换）
    optimizer.factor_type = factor_type
    optimizer.ascending = ascending
    optimizer.target_metric = target_metric

    try:
        # 执行优化
        results_df = optimizer.search_factor_params(
            factor_name=factor_name,
            param_values=param_values,
            fund_data=fund_data,
            filter_rule=filter_rule,
            keep_condition=keep_condition,
        )

        # 打印最佳结果
        if not results_df.empty:
            best_idx = results_df['score'].idxmax()
            best_result = results_df.loc[best_idx]

            logger.info("=" * 60)
            logger.info("最佳参数")
            logger.info(f"  因子名称: {best_result['factor_name']}")
            logger.info(f"  最佳参数: {best_result['factor_param']}")
            logger.info(f"  得分: {best_result['score']:.4f}")
            logger.info(f"  夏普比率: {best_result['sharpe_ratio']:.4f}")
            logger.info(f"  年化收益率: {best_result['annual_return']:.2f}%")
            logger.info(f"  最大回撤: {best_result['max_drawdown']:.2f}%")
            logger.info(f"  胜率: {best_result['win_rate']:.2f}%")
            logger.info(f"  累积净值: {best_result['cumulative_net_value']:.2f}")

        # 保存结果
        csv_path = save_results(results_df, factor_name, output_dir)

        # 绘制直方图
        image_path = plot_simple_histogram(results_df, factor_name, target_metric, output_dir)

        return results_df, csv_path, image_path

    finally:
        # 仅在本函数内部加载数据时才负责恢复缓存
        if need_restore:
            optimizer.restore_cache()


if __name__ == '__main__':
    import config
    
    # ====================================================================================================
    # 输出目录配置
    # ====================================================================================================
    
    # 设置输出目录路径（修复问题 5.1: 使用 Path 确保跨平台兼容性）
    OUTPUT_DIR = str(Path(__file__).resolve().parent.parent / 'data' / '参数搜索结果' / 'test_post_filter_False_B')
    
    # ====================================================================================================
    # 优化开关配置
    # ====================================================================================================
    
    # 开关控制：True=开启过滤因子优化(区域1)，False=开启筛选因子优化（区域2：筛选因子）
    # 只能选择其中一个开启，不能同时开启
    ENABLE_FILTER_OPTIMIZATION = True  # 设置为False则开启筛选因子优化
    
    # ====================================================================================================
    # 区域1：过滤因子配置（前置过滤和后置过滤）True
    # ====================================================================================================
    
    if ENABLE_FILTER_OPTIMIZATION:
        # 开启过滤因子优化时，定义要优化的过滤因子列表和参数范围
        # ====================================================================================================
        # 过滤因子分类说明：
        # 1. 预过滤因子(Pre-Filter)：在选币前过滤，删除不符合条件的标的
        #    - 过滤规则：keep_condition=False 表示删除满足条件的
        # 2. 后置过滤因子(Post-Filter)：在选币后过滤，保留正常范围内的
        #    - 过滤规则：keep_condition=True 表示保留满足条件的
        # ====================================================================================================
        
        # ---- 预过滤因子（删除不符合条件的标的）----
        # keep_condition=False: 删除满足条件的标的
        filter_factor_names = [
            # === 风险过滤类 ===
            'MaxDrawdown',                 # 最大回撤，>80%百分位删除
            'Drawdown',                    # 回撤，>80%百分位删除
            # 'ResidualVolatility',          # 残余波动，>80%百分位删除
            # 'NATR_Pct',                    # 归一化ATR变化，>80%百分位删除
            # 'AtrCloseRatio',              # ATR/收盘价比，>80%百分位删除
            # 'Rejection_Max',               # 最大日内回撤，val==1删除（曾大幅下跌）
            # # # === 空头信号过滤类 ===
            # 'BearishCompositeSingle',       # 空头综合信号，>70%百分位删除
            # 'BearishComposite',             # 空头综合信号，>70%百分位删除
            # # === 狂热逃顶过滤 ===
            # 'VAB_Peak',                    # 极度狂热状态，val==1删除
            # # # # # #  === 趋势/动量类（推荐） ===
            # # 'ER',                          # 效率比率，0~1，降序
            # 'PctChange',                   # n日涨跌幅，降序
            # 'PctChangeMax',                # n日最大单日涨幅，降序
            # 'MaSlope',                     # 均线斜率，降序
            # 'MACDDif',                     # MACD差值，降序
            # 'AO',                          # 动量震荡，降序
            # 'Rsi',                         # RSI，0~100，降序
            # 'Cmo',                         # CMO动量，-100~100，降序
            # 'Ichimoku',                    # 一目云图，-1~1，降序
            # # 'TMV',                         # 趋势动量综合，-2~2，降序
            # 'Trend_score',                 # 趋势评分，降序
            # 'Trend_score2',                # 趋势评分2，降序
            # 'Ema7Slope',                   # EMA7斜率，降序
            # '9_SharpeMomentum',            # 夏普动量，降序
            # 'GainLossRatio',               # 涨幅/跌幅比，降序
            # 'Alpha101',                    # (收盘-开盘)/(最高-最低)，降序
            # 'BOP',                         # 动量摆动指标，-1~1，降序
            # 'MarketVolumeGrowth',          # 市场成交量增长，降序
            # 'SVWapBias',                   # VWap偏差，降序
            # 'VWapBias_Optimized',          # VWap偏差优化，降序
            # 'roc',                         # 变化率，降序
            # '多头止盈',                     # 多头止盈信号，降序
            # # # # === 超买超卖类（注意排序方向） ===
            # # # # 升序(True)：值小表示超卖，可能反弹
            # # # 'KdjJ',                        # KDJ的J值，升序
            # 'Cci',                         # CCI，升序
            # 'Cci_EMA',                     # CCI的EMA平滑，升序
            # 'CciBiasDiff',                 # CCI偏离均值差，升序
            # 'CciBiasRatio',                # CCI偏离均值比，升序
            # 'Cci_v3', 'Cci_v4', 
            # 'Cci_v5', # CCI变体，升序
            # 'Z-CCI_EMA',                   # Z-score标准化CCI，升序
            # 'BearishComposite',            # 空头综合，0~1，升序
            # 'BearishCompositeSingle',      # 空头综合单参数，0~1，升序
            # 'Dmom',                        # 下行动量，升序
            # 'Hdd',                         # 下行偏差，升序
            # 'Kdj',                         # KDJ的J值，降序（值大超买）
            # # # # === 趋势强度/波动类 ===
            # 'ADX',                         # 趋势强度，0~100，降序
            # 'AdxPlus',                     # +DI方向性指标，降序
            # 'AdxVolWaves',                 # ADX波动组合
            # 'ATR',                         # 真实波幅，需结合
            # 'AtrCloseRatio',               # ATR/收盘价比，需结合
            # 'NATR_Pct',                    # 归一化ATR变化，需结合
            # 'Boll',                        # 布林带位置，需结合
            # 'Bolling_v1',                  # 布林带Z-Score，需结合
            # 'BOLL_Width',                  # 布林带宽变化，需结合
            # 'Bias',                        # 偏离率，需结合
            # 'BiasSma',                     # 偏离率平滑，需结合
            # # # # # # # === 成交量/流动性类 ===
            # # 'AvgAmount_Filter',              # 成交量过滤，0~1，降序
            # 'Alpha006',                    # 量价相关性，-1~1，降序
            # 'Amv',                         # 成交金额标准化，0~1，降序
            # 'QuoteVolumeMeanQ',            # 成交量分位数，0~1，降序
            # 'VolumeUP',                    # 放量比例，0~1，降序
            # 'Volume_RS',                    # 成交量相对强度，降序
            # 'UpRatio',                     # 上涨时间比，0~1，降序
            # 'UpTimeRatio',                 # 上涨时间比，0~1，降序
            # 'UpVolRatio',                  # 上涨成交量比，0~1，降序
            # 'TurnoverRate',                # 换手率，需结合
            # 'BreakoutPct',                 # 突破百分比，需结合
            # # # === 辅助/复合类 ===
            # 'MAAMT',                       # MA综合，需结合
            # 'MA_Alignment',                # MA对齐度，需结合
            # 'NatGator',                    # NatGator指标，需结合
            # 'PctMax',                      # 价格位置，需结合
            # 'PSY',                         # 心理线，需结合
            # 'Rejection_Max',               # 最大回撤过滤，0/1
            # 'VAB_Peak',                    # 狂热逃顶，0/1
            # 'MaxDrawdown',                  # 最大回撤，需结合
            # 'Drawdown',                     # 回撤，需结合
            # 'ResidualVolatility',           # 残余波动，需结合


        ]
        filter_param_values = range(20, 21, 1) # 两个因子的参数范围  # 参数范围：75-95
        # filter_param_values = [(d, t) for d in range(5, 11) for t in range(200*10000, 1100*10000, 200*10000)]
        filter_rules = ['pct:<20']  # 过滤规则：保留百分位数大于70%的数据（即删除最高的30%）
        filter_keep_conditions = [True, False]  # False=删除满足条件的
        # filter_factor_types = ['pre_filter']
        filter_factor_types = ['post_filter']
        
        # ---- 后置过滤因子（保留正常范围内的标的）----
        # keep_condition=True: 保留满足条件的标的
        # 注意：后置过滤因子需要单独设置 filter_factor_types = ['post_filter']
        # filter_factor_names_post = [
        #     'CciBiasRatioStd',           # 波动性适中，pct:>20 & <80
        #     'ILLIQ',                      # 流动性适中，pct:<80
        #     'TurnoverRate',               # 换手率适中，pct:>20 & <80
        #     'VAB_Peak',                   # 非狂热状态，val:==0
        # ]
    else:
        # 关闭过滤因子优化时，从config.py读取配置
        filter_factor_names = []
        filter_param_values = []
        filter_rules = []
        filter_keep_conditions = []
        filter_factor_types = []
    
    # ====================================================================================================
    # 区域2：筛选因子配置（用于排序选股）False
    # ====================================================================================================
    
    if not ENABLE_FILTER_OPTIMIZATION:
        # 开启筛选因子优化时，定义要优化的筛选因子列表和参数范围
        # ====================================================================================================
        # 因子分类说明：
        # 1. 排序筛选因子(Screening)：有明确方向性，适合用于排序选股
        #    - 趋势/动量类：ER, PctChange, MaSlope, MACDDif, AO, Rsi等
        #    - 超买超卖类：Cci, KdjJ, BearishComposite等（需注意排序方向）
        # 2. 预过滤因子(Pre-Filter)：判断市场状态，过滤不符合条件的标的
        #    - 如MaxDrawdown, ResidualVolatility等
        # 3. 后置过滤因子(Post-Filter)：过滤极端值，保留正常范围
        #    - 如VAB_Peak, CciBiasRatioStd等
        # 4. 不适合做排序的因子：无明确方向性或绝对值不可比
        #    - 如Volume, QuoteVolumeMean等成交量绝对值
        # ====================================================================================================
        
        # ---- 推荐排序筛选因子 ----
        screening_factor_names = [
            # === Alpha_factors 因子（97个，已适配基金数据） ===
            # 注意：因子路径为 Alpha_factors.Alpha_XXX，已删除失效因子 022, 042, 083
            'Alpha_factors.Alpha_001',
            'Alpha_factors.Alpha_002',
            'Alpha_factors.Alpha_003',
            'Alpha_factors.Alpha_004',
            'Alpha_factors.Alpha_005',
            'Alpha_factors.Alpha_006',
            'Alpha_factors.Alpha_007',
            'Alpha_factors.Alpha_008',
            'Alpha_factors.Alpha_009',
            'Alpha_factors.Alpha_010',
            'Alpha_factors.Alpha_011',
            'Alpha_factors.Alpha_012',
            'Alpha_factors.Alpha_013',
            'Alpha_factors.Alpha_014',
            'Alpha_factors.Alpha_015',
            'Alpha_factors.Alpha_016',
            'Alpha_factors.Alpha_017',
            'Alpha_factors.Alpha_018',
            'Alpha_factors.Alpha_019',
            'Alpha_factors.Alpha_020',
            'Alpha_factors.Alpha_021',
            # Alpha_022 已删除（完全依赖 Inst_Net_Buy，恒为0）
            'Alpha_factors.Alpha_023',
            'Alpha_factors.Alpha_024',
            'Alpha_factors.Alpha_025',
            'Alpha_factors.Alpha_026',
            'Alpha_factors.Alpha_027',
            'Alpha_factors.Alpha_028',
            'Alpha_factors.Alpha_029',
            'Alpha_factors.Alpha_030',
            'Alpha_factors.Alpha_031',
            'Alpha_factors.Alpha_032',
            'Alpha_factors.Alpha_033',
            'Alpha_factors.Alpha_034',
            'Alpha_factors.Alpha_035',
            'Alpha_factors.Alpha_036',
            'Alpha_factors.Alpha_037',
            'Alpha_factors.Alpha_038',
            'Alpha_factors.Alpha_039',
            'Alpha_factors.Alpha_040',
            'Alpha_factors.Alpha_041',
            # Alpha_042 已删除（完全依赖 Inst_Net_Buy，恒为0）
            'Alpha_factors.Alpha_043',
            'Alpha_factors.Alpha_044',
            'Alpha_factors.Alpha_045',
            'Alpha_factors.Alpha_046',
            'Alpha_factors.Alpha_047',
            'Alpha_factors.Alpha_048',
            'Alpha_factors.Alpha_049',
            'Alpha_factors.Alpha_050',
            'Alpha_factors.Alpha_051',
            'Alpha_factors.Alpha_052',
            'Alpha_factors.Alpha_053',
            'Alpha_factors.Alpha_054',
            'Alpha_factors.Alpha_055',
            'Alpha_factors.Alpha_056',
            'Alpha_factors.Alpha_057',
            'Alpha_factors.Alpha_058',
            'Alpha_factors.Alpha_059',
            'Alpha_factors.Alpha_060',
            'Alpha_factors.Alpha_061',
            'Alpha_factors.Alpha_062',
            'Alpha_factors.Alpha_063',
            'Alpha_factors.Alpha_064',
            'Alpha_factors.Alpha_065',
            'Alpha_factors.Alpha_066',
            'Alpha_factors.Alpha_067',
            'Alpha_factors.Alpha_068',
            'Alpha_factors.Alpha_069',
            'Alpha_factors.Alpha_070',
            'Alpha_factors.Alpha_071',
            'Alpha_factors.Alpha_072',
            'Alpha_factors.Alpha_073',
            'Alpha_factors.Alpha_074',
            'Alpha_factors.Alpha_075',
            'Alpha_factors.Alpha_076',
            'Alpha_factors.Alpha_077',
            'Alpha_factors.Alpha_078',
            'Alpha_factors.Alpha_079',
            'Alpha_factors.Alpha_080',
            'Alpha_factors.Alpha_081',
            'Alpha_factors.Alpha_082',
            # Alpha_083 已删除（完全依赖 Inst_Net_Buy，恒为0）
            'Alpha_factors.Alpha_084',
            'Alpha_factors.Alpha_085',
            'Alpha_factors.Alpha_086',
            'Alpha_factors.Alpha_087',
            'Alpha_factors.Alpha_088',
            'Alpha_factors.Alpha_089',
            'Alpha_factors.Alpha_090',
            'Alpha_factors.Alpha_091',
            'Alpha_factors.Alpha_092',
            'Alpha_factors.Alpha_093',
            'Alpha_factors.Alpha_094',
            'Alpha_factors.Alpha_095',
            'Alpha_factors.Alpha_096',
            'Alpha_factors.Alpha_097',
            'Alpha_factors.Alpha_098',
            'Alpha_factors.Alpha_099',
            'Alpha_factors.Alpha_100',
            
            # === 趋势/动量类（推荐） ===
            # 'ER',                          # 效率比率，0~1，降序
            # 'PctChange',                   # n日涨跌幅，降序
            # 'PctChangeMax',                # n日最大单日涨幅，降序
            # 'MaSlope',                     # 均线斜率，降序
            # 'MACDDif',                     # MACD差值，降序
            # # 'AO',                          # 动量震荡，降序
            # 'Rsi',                         # RSI，0~100，降序
            # 'Cmo',                         # CMO动量，-100~100，降序
            # 'Ichimoku',                    # 一目云图，-1~1，降序
            # 'TMV',                         # 趋势动量综合，-2~2，降序
            # 'Trend_score',                 # 趋势评分，降序
            # 'Trend_score2',                # 趋势评分2，降序
            # 'Ema7Slope',                   # EMA7斜率，降序
            # '9_SharpeMomentum',            # 夏普动量，降序
            # 'GainLossRatio',               # 涨幅/跌幅比，降序
            # 'Alpha101',                    # (收盘-开盘)/(最高-最低)，降序
            # 'BOP',                         # 动量摆动指标，-1~1，降序
            # 'MarketVolumeGrowth',          # 市场成交量增长，降序
            # 'SVWapBias',                   # VWap偏差，降序
            # 'VWapBias_Optimized',          # VWap偏差优化，降序
            # 'roc',                         # 变化率，降序
            # '多头止盈',                     # 多头止盈信号，降序
            
            # # === 超买超卖类（注意排序方向） ===
            # # 升序(True)：值小表示超卖，可能反弹
            # 'KdjJ',                        # KDJ的J值，升序
            # 'Cci',                         # CCI，升序
            # 'Cci_EMA',                     # CCI的EMA平滑，升序
            # 'CciBiasDiff',                 # CCI偏离均值差，升序
            # 'CciBiasRatio',                # CCI偏离均值比，升序
            # 'Cci_v3', 'Cci_v4',
            #  'Cci_v5', # CCI变体，升序
            # 'Z-CCI_EMA',                   # Z-score标准化CCI，升序
            # 'BearishComposite',            # 空头综合，0~1，升序
            # 'BearishCompositeSingle',      # 空头综合单参数，0~1，升序
            # 'Dmom',                        # 下行动量，升序
            # 'Hdd',                         # 下行偏差，升序
            # 'Kdj',                         # KDJ的J值，降序（值大超买）
            
            # # === 趋势强度/波动类 ===
            # 'ADX',                         # 趋势强度，0~100，降序
            # 'AdxPlus',                     # +DI方向性指标，降序
            # 'AdxVolWaves',                 # ADX波动组合
            # 'ATR',                         # 真实波幅，需结合
            # 'AtrCloseRatio',               # ATR/收盘价比，需结合
            # 'NATR_Pct',                    # 归一化ATR变化，需结合
            # 'Boll',                        # 布林带位置，需结合
            # 'Bolling_v1',                  # 布林带Z-Score，需结合
            # 'BOLL_Width',                  # 布林带宽变化，需结合
            # 'Bias',                        # 偏离率，需结合
            # 'BiasSma',                     # 偏离率平滑，需结合
            
            # # === 成交量/流动性类 ===
            # 'Alpha006',                    # 量价相关性，-1~1，降序
            # 'Amv',                         # 成交金额标准化，0~1，降序
            # 'QuoteVolumeMeanQ',            # 成交量分位数，0~1，降序
            # 'VolumeUP',                    # 放量比例，0~1，降序
            # 'Volume_RS',                    # 成交量相对强度，降序
            # 'UpRatio',                     # 上涨时间比，0~1，降序
            # 'UpTimeRatio',                 # 上涨时间比，0~1，降序
            # 'UpVolRatio',                  # 上涨成交量比，0~1，降序
            # 'TurnoverRate',                # 换手率，需结合
            # 'BreakoutPct',                 # 突破百分比，需结合
            
            # # === 辅助/复合类 ===
            # 'MAAMT',                       # MA综合，需结合
            # 'MA_Alignment',                # MA对齐度，需结合
            # 'NatGator',                    # NatGator指标，需结合
            # 'PctMax',                      # 价格位置，需结合
            # 'PSY',                         # 心理线，需结合
            # 'Rejection_Max',               # 最大回撤过滤，0/1
            # 'VAB_Peak',                    # 狂热逃顶，0/1
            # 'MaxDrawdown',                  # 最大回撤，需结合
            # 'Drawdown',                     # 回撤，需结合
            # 'ResidualVolatility',           # 残余波动，需结合
        ]
        screening_param_values = range(20, 21, 1)  # 参数范围：20, 21, 22
        screening_ascending = [False, True]  # 排序方式：True=升序（从小到大），False=降序（从大到小）
    else:
        # 关闭筛选因子优化时，从config.py读取配置
        screening_factor_names = [factor[0] for factor in config.screening_factors]
        screening_param_values = []
        screening_ascending = [factor[1] for factor in config.screening_factors]
    
    # ====================================================================================================
    # 执行优化（根据开关选择）
    # ====================================================================================================
    # 核心优化：只加载一次数据，所有迭代复用内存中的 fund_data
    # 优化结束后统一恢复 HDF 缓存

    # 创建优化器并加载数据（仅一次磁盘 I/O）
    optimizer = SimpleFactorOptimizer(config=config, target_metric='sharpe_ratio')
    fund_data = optimizer.load_data()

    # 用于汇总所有因子结果
    all_results = []

    try:
        if ENABLE_FILTER_OPTIMIZATION:
            # ====================================================================================================
            # 执行过滤因子优化（区域1）
            # ====================================================================================================

            logger.info("=" * 60)
            logger.info("【模式：过滤因子优化】开始执行过滤因子优化（前置过滤和后置过滤）")
            logger.info(f"筛选因子配置：使用 config.py 中的配置")
            logger.info(f"筛选因子列表: {[f[0] for f in config.screening_factors]}")

            for factor_name in filter_factor_names:
                for factor_type in filter_factor_types:
                    for keep_condition in filter_keep_conditions:
                        for filter_rule in filter_rules:
                            logger.info(f"开始优化过滤因子: {factor_name} | 类型: {factor_type} | 规则: {filter_rule} | 保留: {keep_condition}")

                            results_df, csv_path, image_path = run_simple_optimization(
                                factor_name=factor_name,
                                param_values=filter_param_values,
                                target_metric='sharpe_ratio',
                                factor_type=factor_type,
                                filter_rule=filter_rule,
                                keep_condition=keep_condition,
                                output_dir=OUTPUT_DIR,
                                fund_data=fund_data,
                                optimizer=optimizer,
                            )

                            logger.info(f"过滤因子 {factor_name} (type={factor_type}, keep={keep_condition}) 完成 → {csv_path}")

                            # 收集结果用于汇总（修复问题 2.2: 去除不必要的 .copy()）
                            results_df['filter_rule'] = filter_rule
                            results_df['keep_condition'] = keep_condition
                            results_df['factor_type'] = factor_type
                            all_results.append(results_df)
        else:
            # ====================================================================================================
            # 执行筛选因子优化（区域2）
            # ====================================================================================================

            logger.info("=" * 60)
            logger.info("【模式：筛选因子优化】开始执行筛选因子优化（用于排序选股）")
            logger.info(f"前置过滤因子: {[f[0] for f in config.pre_filter_factors]}")
            logger.info(f"后置过滤因子: {[f[0] for f in config.post_filter_factors]}")

            for factor_name in screening_factor_names:
                for ascending in screening_ascending:
                    logger.info(f"开始优化筛选因子: {factor_name} | 排序: {'升序' if ascending else '降序'}")

                    results_df, csv_path, image_path = run_simple_optimization(
                        factor_name=factor_name,
                        param_values=screening_param_values,
                        target_metric='sharpe_ratio',
                        factor_type='screening',
                        keep_condition=None,
                        ascending=ascending,
                        output_dir=OUTPUT_DIR,
                        fund_data=fund_data,
                        optimizer=optimizer,
                    )

                    logger.info(f"筛选因子 {factor_name} (ascending={ascending}) 完成 → {csv_path}")

                    # 收集结果用于汇总
                    results_df['filter_rule'] = 'N/A'
                    results_df['keep_condition'] = 'N/A'
                    results_df['factor_type'] = 'screening'
                    all_results.append(results_df)

        # ====================================================================================================
        # 生成汇总CSV文件
        # ====================================================================================================

        if all_results:
            summary_df = pd.concat(all_results, ignore_index=True)

            # 修复问题 5.2: 按 target_metric 排序而非硬编码 cumulative_net_value
            sort_col = 'sharpe_ratio' if 'sharpe_ratio' in summary_df.columns else 'cumulative_net_value'
            summary_df = summary_df.sort_values(sort_col, ascending=False).reset_index(drop=True)

            timestamp = datetime.now().strftime('%Y%m%d_%H%M%S')
            summary_csv_path = os.path.join(OUTPUT_DIR, f'所有因子汇总_{timestamp}.csv')
            summary_df.to_csv(summary_csv_path, index=False, encoding='utf-8-sig')

            logger.info("=" * 60)
            logger.info("所有因子优化完成！")
            logger.info(f"汇总CSV文件已保存: {summary_csv_path}")
            logger.info(f"共汇总 {len(summary_df)} 条结果，按 {sort_col} 倒序排序")

            # 显示前10名
            top10_cols = ['factor_name', 'factor_param', sort_col, 'annual_return', 'max_drawdown']
            display_cols = [c for c in top10_cols if c in summary_df.columns]
            logger.info("\n前10名结果:\n" + summary_df[display_cols].head(10).to_string(index=False))
        else:
            logger.warning("所有因子优化完成，但没有结果数据，无法生成汇总CSV文件")

    finally:
        # 恢复原始 HDF 缓存（修复问题 1.1: 防止迭代污染）
        optimizer.restore_cache()

