"""
简化的因子参数搜索
每次执行一个因子参数搜索，结果只绘制一个直方图
利用原策略的回测代码进行迭代
"""

import pandas as pd
import matplotlib.pyplot as plt
import os
import sys
import json
import logging
import importlib
import time
from datetime import datetime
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
from program.step2_calculate_factors import calc_factors
from program.step4_simulate_performance import evaluate_strategy_detailed
from program.utils.capital_growth import calculate_capital_growth, optimize_fund_data_index, build_slim_fund_data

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
    # M2-2 修复: factor_param 为 None/0 时回退到 factor_name，与 capital_growth 保持一致
    # 原 bug: 始终用 f'{factor_name}_{factor_param}'，导致列名如 'ATR_None' 或 'ATR_0'，
    # 而 capital_growth 在 param 为 None/0 时回退到 factor_name（如 'ATR'），
    # 两者列名不匹配使 tool2 选基时找不到列
    if factor_param is not None and factor_param != 0:
        factor_col_name = f'{factor_name}_{factor_param}'
    else:
        factor_col_name = factor_name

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
            # 与 calc_factors 的 pre_filter/factor_calculation/post_filtering 保持一致：
            # 填充 NaN 为 0，确保 tool2 增量计算的因子值与主缓存/回测完全一致，
            # 从而保证迭代结果可在独立回测中复现。
            # （若不 fillna，delete_pre_filter/delete_post_filtering 会将 NaN 基金
            #  排除排名并标记 is_valid=False，而 calc_factors 填 0 后该基金参与排名，
            #  导致选股不同 → 结果不可复现）
            fund_data[symbol][factor_col_name] = fund_data[symbol][factor_col_name].fillna(0)
        except Exception as e:
            logger.warning(f"计算因子 {factor_name} 时基金 {symbol} 出错: {e}")
            if factor_col_name not in fund_data[symbol].columns:
                # M2-7 修复: 异常时填 NaN 而非 0，下游 delete_*_filter 会排除 NaN
                # 并标记 is_valid=False，不影响排名
                # 原 bug: 填 0 误导排名（0 可能非中位，让该基金排名虚高/虚低）
                fund_data[symbol][factor_col_name] = float('nan')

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

    def __init__(self, config, target_metric='sharpe_ratio', factor_type='screening',
                 ascending=False, checkpoint=None):
        """
        初始化优化器

        Parameters:
        config: 配置对象
        target_metric (str): 目标指标
        factor_type (str): 因子类型 ('screening', 'pre_filter', 'post_filter')
        ascending (bool): 排序方式（True=升序，False=降序）
        checkpoint (CheckpointManager, optional): 断点续传管理器。
            传入则启用：评估前查询是否已有结果，评估后立即落盘。
        """
        self.config = config
        self.target_metric = target_metric
        self.factor_type = factor_type
        self.ascending = ascending
        # 断点续传：默认 None（即不启用）。UI / main() 启用时注入。
        self.checkpoint = checkpoint

        # 创建输出目录
        self.output_dir = str(Path(__file__).resolve().parent.parent / 'data' / 'tool2结果')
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
        # 修复 B6-13: cache_guard 上下文实例（load_data 启动，restore_cache 结束）
        self._cache_guard_cm = None

    def load_data(self):
        """
        加载数据（仅调用一次，后续迭代在内存中增量计算）
        自动备份 HDF 缓存，优化结束后通过 restore_cache() 恢复。

        修复 C-1: 备份后写入 .ok 原子标志；restore_cache 检查标志，
        无标志（上次中断）则拒绝恢复并重算，防止污染主缓存。

        修复 H-10: 添加上下文断言，确保在 SimpleFactorOptimizer 正确初始化后调用，
        防止外部直接调 load_data() 在无 original_config 的情况下覆盖主缓存。

        修复 B6-13: 备份/恢复逻辑委托 tools.cache_guard.cache_guard，
        消除本类与 tool3 的重复实现（约 60 行 → 5 行委托调用）。

        Returns:
            dict: 基金数据字典
        """
        # 延迟导入避免循环依赖
        from tools.cache_guard import cache_guard

        # 修复 H-10: 上下文断言，确保 self.config 和 self.original_config 已初始化
        if not hasattr(self, 'config') or not hasattr(self, 'original_config'):
            raise RuntimeError(
                "load_data 必须在 SimpleFactorOptimizer 正确初始化后调用"
                "（缺少 config 或 original_config 属性，可能通过 object.__new__ 绕过了 __init__）"
            )

        logger.info("准备数据（确保缓存与当前config参数一致）...")
        prepare_data(self.config)

        logger.info("计算因子...")
        fund_data = calc_factors(self.config)

        # 修复 B5-2: 空基金数据短路，防止后续迭代产生无意义结果
        if not fund_data:
            logger.error("因子计算返回空数据，无法继续因子搜索")
            raise RuntimeError("基金数据为空，无法进行因子搜索（calc_factors 返回 {}）")

        # 修复 C-1 + B6-13: 委托 cache_guard 备份主缓存
        # cache_guard 提供 .ok 原子标志 + 异常安全 finally 恢复 + 失败重算兜底
        # 保留 .tool2_backup 后缀以与历史命名一致（避免遗留 .tool2_backup 文件孤立）
        fund_path = self.config.data_config.get('fund_path')
        self._cache_file = os.path.join(fund_path, 'cache', 'fund_data_with_factors.h5')
        self._cache_guard_cm = cache_guard(
            self._cache_file,
            config_module=self.config,
            backup_suffix='.tool2_backup',
        )
        # 手动 __enter__ 启动备份生命周期；restore_cache() 中 __exit__ 结束
        self._cache_backup = self._cache_guard_cm.__enter__()

        # P1-1: 设置 DatetimeIndex，让回测调仓日过滤走 searchsorted 快路径（O(log n)）
        # 原实现未设置索引，每个调仓日对每只基金走 df[df['date']<date].copy() O(n) 全扫描
        optimize_fund_data_index(fund_data)
        logger.info(f"数据加载完成，共 {len(fund_data)} 只基金")
        return fund_data

    def restore_cache(self):
        """优化结束后恢复原始 HDF 缓存文件，防止迭代过程污染下游工具

        修复 B6-13: 委托 cache_guard 恢复主缓存，本方法仅触发 __exit__。
        cache_guard 内部已实现:
        - C-1: .ok 原子标志校验备份完整性
        - H-5: 恢复失败时强制重算（calc_factors）
        - 无备份文件: 直接重算主缓存
        """
        cm = getattr(self, '_cache_guard_cm', None)
        if cm is None:
            return  # 无备份生命周期（load_data 未被调用或已 restore）
        self._cache_guard_cm = None  # 防止重复 __exit__
        try:
            cm.__exit__(None, None, None)
        except RuntimeError:
            # cache_guard 的 __exit__ 已尝试重算；若重算也失败，向上抛
            raise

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
        # 检查停止信号：UI 点击"结束运行"时立即返回
        if _should_stop():
            return None

        # 检查暂停信号：UI 点击"暂停运行"时阻塞等待
        if _pause_event is not None and not _pause_event.is_set():
            while not _pause_event.is_set():
                if _should_stop():
                    return None
                time.sleep(0.3)

        # 断点续传：评估前查询是否已有缓存结果，有则直接跳过评估
        if self.checkpoint is not None:
            ckpt_key = (factor_name, factor_param, self.factor_type,
                        filter_rule, keep_condition)
            cached = self.checkpoint.get(ckpt_key)
            if cached is not None:
                logger.info(
                    f"  ⏭️  断点续传命中: {factor_name} 参数={factor_param} "
                    f"(score={cached.get('score', 0):.4f})，跳过评估"
                )
                _progress.advance(1, f"{factor_name} 参数={factor_param} (checkpoint)")
                # 复现 eval_result 结构，让调用方无感使用
                return {
                    'factor_name': factor_name,
                    'factor_param': factor_param,
                    'keep_condition': keep_condition,
                    'score': cached.get('score', 0),
                    'metrics': cached.get('metrics', {}),
                    '_from_checkpoint': True,  # 标记：未实际回测，用于调试
                }

        logger.info(f"评估因子: {factor_name}, 参数: {factor_param}")

        # 根据因子组合模式构建 trial 配置
        # override: 仅覆盖同类因子中的同名项，保留 config 中其他因子
        # union: 与 config.py 原有因子取并集
        # P2-3: 合并两个分支的重复初始化，override 仅多一步"移除同名因子"
        trial_screening = list(self.original_config['screening_factors'])
        trial_pre_filter = list(self.original_config['pre_filter_factors'])
        trial_post_filter = list(self.original_config['post_filter_factors'])
        if FACTOR_COMBINE_MODE == 'override':
            # override: 移除同类同名因子后再 append，避免重复（覆盖语义）
            if self.factor_type == 'screening':
                trial_screening = [f for f in trial_screening if f[0] != factor_name]
            elif self.factor_type == 'pre_filter':
                trial_pre_filter = [f for f in trial_pre_filter if f[0] != factor_name]
            elif self.factor_type == 'post_filter':
                trial_post_filter = [f for f in trial_post_filter if f[0] != factor_name]
        # union 模式: 直接 append 形成并集（不移除）

        factor_col_name = None

        try:
            # 构建本 trial 的因子配置（仅作用于局部副本，不碰全局）
            if self.factor_type == 'screening':
                trial_screening.append(
                    (factor_name, self.ascending, factor_param, 1.0)
                )
            elif self.factor_type == 'pre_filter':
                if filter_rule is None or keep_condition is None:
                    raise ValueError("前置过滤因子需要提供 filter_rule 和 keep_condition 参数")
                trial_pre_filter.append(
                    (factor_name, factor_param, filter_rule, keep_condition)
                )
            elif self.factor_type == 'post_filter':
                if filter_rule is None or keep_condition is None:
                    raise ValueError("后置过滤因子需要提供 filter_rule 和 keep_condition 参数")
                trial_post_filter.append(
                    (factor_name, factor_param, filter_rule, keep_condition)
                )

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
            # 回测前再次检查停止信号（避免无谓的长回测）
            if _should_stop():
                logger.info(f"回测前检测到停止信号，跳过参数 {factor_param}")
                return None
            # P1-2: 列裁剪，避免回测热循环 .copy() 复制全部因子列
            slim_fund_data = build_slim_fund_data(fund_data, trial_config.factor_config)
            capital_df, _ = calculate_capital_growth(
                trial_config,
                offset=offset_val,
                fund_data=slim_fund_data,
                verbose=False,
            )
            # 回测后检查停止信号
            if _should_stop():
                logger.info(f"回测后检测到停止信号，丢弃结果（参数 {factor_param}）")
                return None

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

                # 断点续传：评估成功后立即落盘，下一次运行可跳过
                if self.checkpoint is not None:
                    ckpt_key = (factor_name, factor_param, self.factor_type,
                                filter_rule, keep_condition)
                    self.checkpoint.put(
                        ckpt_key,
                        score=result['score'],
                        metrics=eval_result,
                    )
                    logger.debug(f"  💾 Checkpoint saved: {ckpt_key}")

                # 每次单参数评估后推进进度
                _progress.advance(1, f"{factor_name} 参数={factor_param}")
                return result
            else:
                logger.warning(f"因子 {factor_name} (参数={factor_param}) 未能获取资金曲线数据")
                # 即使失败也算一次迭代
                _progress.advance(1, f"{factor_name} 参数={factor_param} (失败)")
                return None

        except Exception:
            logger.exception(f"评估因子 {factor_name} (参数={factor_param}) 时发生错误")
            # P1-3: 异常路径也推进进度，避免进度条卡住、total_iterations 与实际不符
            _progress.advance(1, f"{factor_name} 参数={factor_param} (异常)")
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


def plot_simple_histogram(results_df, factor_name, target_metric='sharpe_ratio', output_dir='data/tool2结果'):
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
    # C7 修复: reset_index 使 index label 与 positional index 一致
    # 原 bug: sort_values 后 index label 乱序，bars[best_bar_idx] 用 label 索引 positional BarContainer → 着色错误
    results_df_sorted = results_df_sorted.reset_index(drop=True)
    results_df_sorted['param_label'] = results_df_sorted['factor_param'].apply(
        lambda x: str(x) if not isinstance(x, (int, float)) else x
    )

    bars = ax.bar(results_df_sorted['param_label'], results_df_sorted[sort_col],
                  color='steelblue', edgecolor='black', alpha=0.7, width=0.6)

    # 标记最佳值
    best_param = best_result['factor_param']
    # reset_index 后 .index[0] 即 positional index，与 BarContainer 一致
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


def save_results(results_df, factor_name, output_dir='data/tool2结果'):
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
                            ascending=False, output_dir='data/tool2结果',
                            fund_data=None, optimizer=None, checkpoint=None,
                            enable_chart=False):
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
    checkpoint (CheckpointManager, optional): 断点续传管理器
    enable_chart (bool): 是否生成图表（默认 False，减少磁盘 I/O）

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
            checkpoint=checkpoint,
        )
    else:
        # 复用模式下，确保注入 checkpoint
        if checkpoint is not None:
            optimizer.checkpoint = checkpoint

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

        # 绘制直方图（仅当 enable_chart=True 时）
        image_path = None
        if enable_chart:
            image_path = plot_simple_histogram(results_df, factor_name, target_metric, output_dir)
        else:
            logger.info("  📊 图表生成已跳过（enable_chart=False）")

        return results_df, csv_path, image_path

    finally:
        # 仅在本函数内部加载数据时才负责恢复缓存
        if need_restore:
            optimizer.restore_cache()


# ====================================================================================================
# 模块级配置变量（UI 可在调用 main() 前 patch 这些变量）
# 与 tool3/tool4 的模式一致：main() 读取这些全局变量而非局部变量
# ====================================================================================================

OUTPUT_DIR = str(Path(__file__).resolve().parent.parent / 'data' / 'tool2结果' / 'test')


class Tool2Progress:
    """线程安全的进度追踪器，供 UI 轮询读取。支持写入进度文件供子进程模式使用。"""
    def __init__(self):
        import threading
        self._lock = threading.Lock()
        self._current = 0
        self._total = 0
        self._stage = ''
        # P2-4: 节流参数，避免每次 advance 都写文件（高频 I/O 影响性能）
        self._last_write_time = 0.0
        self._last_write_current = -1
        self._write_interval = 1.0  # 最小写入间隔（秒）

    def set_total(self, total: int):
        """设置总迭代次数。"""
        with self._lock:
            self._total = total
            self._current = 0
        self._write_file(force=True)

    def advance(self, count: int = 1, stage: str = ''):
        """推进进度。"""
        done = False
        with self._lock:
            self._current += count
            if stage:
                self._stage = stage
            # 完成时强制写入，确保 UI 能看到最终状态
            done = self._total > 0 and self._current >= self._total
        self._write_file(force=done)

    def get(self) -> tuple[int, int, str]:
        """返回 (current, total, stage)。"""
        with self._lock:
            return (self._current, self._total, self._stage)

    def _write_file(self, force: bool = False):
        """写入进度文件。force=True 时跳过节流。

        P2-4: 原 advance 每次调用都写文件，1000 次迭代 = 1000 次 I/O。
        改为时间节流（默认 1 秒间隔），完成时强制写入保证最终状态可见。
        慢迭代（每轮 > 1 秒）时每次都会写；快迭代时 1 秒内最多写一次。
        """
        if not PROGRESS_FILE:
            return
        import time
        with self._lock:
            now = time.time()
            if not force:
                # 节流：距上次写入不足 _write_interval 则跳过
                if now - self._last_write_time < self._write_interval:
                    return
            self._last_write_time = now
            self._last_write_current = self._current
            snapshot = (self._current, self._total, self._stage)
        try:
            with open(PROGRESS_FILE, 'w', encoding='utf-8') as f:
                json.dump({'current': snapshot[0], 'total': snapshot[1], 'stage': snapshot[2]}, f)
        except Exception:
            # P2-4: 原 except: pass 会静默吞异常，改为记录日志便于排查
            logger.exception(f"写入进度文件失败: {PROGRESS_FILE}")


_progress = Tool2Progress()

# 子进程模式下的进度文件和停止文件路径（UI 设置）
PROGRESS_FILE = ''
STOP_FILE = ''

_stop_event = None
_pause_event = None


def set_control_events(stop_event=None, pause_event=None):
    global _stop_event, _pause_event
    _stop_event = stop_event
    _pause_event = pause_event


def _should_stop():
    """检查是否应停止（支持线程事件和文件标志两种机制）。"""
    if _stop_event is not None and _stop_event.is_set():
        return True
    if STOP_FILE and os.path.exists(STOP_FILE):
        return True
    return False


def get_progress() -> tuple[int, int, str]:
    """供 UI 轮询读取进度。"""
    return _progress.get()

# 开关：True=过滤因子优化（区域1），False=筛选因子优化（区域2）
ENABLE_FILTER_OPTIMIZATION = True

# 因子组合模式：'override'=覆盖同类同名因子（保留config其他因子），'union'=与config因子取并集
FACTOR_COMBINE_MODE = 'override'

# 断点续传开关与目录（与 tool2_output_dir 同级）
ENABLE_CHECKPOINT = True
CHECKPOINT_DIR = ''  # 空字符串 = 默认 <OUTPUT_DIR>/checkpoint/

# 图表生成开关（默认关闭，减少磁盘 I/O 和运行时间）
ENABLE_CHART = False

# ---- 区域1：过滤因子配置 ----
FILTER_FACTOR_NAMES = ['MaxDrawdown', 'Drawdown']
FILTER_PARAM_VALUES = range(20, 21, 1)
FILTER_RULES = ['pct:<20']
FILTER_KEEP_CONDITIONS = [True, False]
FILTER_FACTOR_TYPES = ['post_filter']

# ---- 区域2：筛选因子配置 ----
# 空列表表示从 config.screening_factors 读取
SCREENING_FACTOR_NAMES: list[str] = []
SCREENING_PARAM_VALUES = range(20, 21, 1)
SCREENING_ASCENDING = [False, True]


def main():
    """运行因子参数搜索。

    读取模块级配置变量（OUTPUT_DIR, ENABLE_FILTER_OPTIMIZATION, FILTER_FACTOR_NAMES 等），
    执行优化。UI 通过 patch 这些模块级变量后调用此函数。

    也支持从环境变量读取参数（以 TOOL2_ 为前缀），用于 subprocess 模式。

    修复 H-1: 入口设置随机种子，确保可复现性。
    """
    # 修复 H-1: 显式设置随机种子，保证同配置多次运行结果一致
    import random as _random
    import numpy as _np
    _random.seed(42)
    _np.random.seed(42)

    global OUTPUT_DIR, ENABLE_FILTER_OPTIMIZATION, FACTOR_COMBINE_MODE, \
           FILTER_FACTOR_NAMES, FILTER_PARAM_VALUES, FILTER_RULES, \
           FILTER_KEEP_CONDITIONS, FILTER_FACTOR_TYPES, \
           SCREENING_FACTOR_NAMES, SCREENING_PARAM_VALUES, SCREENING_ASCENDING, \
           PROGRESS_FILE, STOP_FILE, \
           ENABLE_CHECKPOINT, CHECKPOINT_DIR, ENABLE_CHART
    
    if os.environ.get('TOOL2_OUTPUT_DIR'):
        OUTPUT_DIR = os.environ['TOOL2_OUTPUT_DIR']
    
    if os.environ.get('TOOL2_ENABLE_FILTER_OPTIMIZATION'):
        ENABLE_FILTER_OPTIMIZATION = (os.environ['TOOL2_ENABLE_FILTER_OPTIMIZATION'] == '1')
    
    if os.environ.get('TOOL2_FILTER_FACTOR_NAMES'):
        FILTER_FACTOR_NAMES = [x.strip() for x in os.environ['TOOL2_FILTER_FACTOR_NAMES'].split(',') if x.strip()]
    
    if os.environ.get('TOOL2_FILTER_PARAM_START'):
        start = int(os.environ.get('TOOL2_FILTER_PARAM_START', 20))
        stop = int(os.environ.get('TOOL2_FILTER_PARAM_STOP', 250))
        step = int(os.environ.get('TOOL2_FILTER_PARAM_STEP', 10))
        FILTER_PARAM_VALUES = list(range(start, stop + 1, step))
    
    if os.environ.get('TOOL2_FILTER_RULES'):
        FILTER_RULES = [x.strip() for x in os.environ['TOOL2_FILTER_RULES'].split(',') if x.strip()]
    
    if os.environ.get('TOOL2_FILTER_KEEP_CONDITIONS'):
        FILTER_KEEP_CONDITIONS = [x.strip().lower() == 'true' for x in os.environ['TOOL2_FILTER_KEEP_CONDITIONS'].split(',')]
    
    if os.environ.get('TOOL2_FILTER_FACTOR_TYPES'):
        FILTER_FACTOR_TYPES = [x.strip() for x in os.environ['TOOL2_FILTER_FACTOR_TYPES'].split(',') if x.strip()]
    
    if os.environ.get('TOOL2_SCREENING_FACTOR_NAMES'):
        SCREENING_FACTOR_NAMES = [x.strip() for x in os.environ['TOOL2_SCREENING_FACTOR_NAMES'].split(',') if x.strip()]
    
    if os.environ.get('TOOL2_SCREENING_PARAM_START'):
        start = int(os.environ.get('TOOL2_SCREENING_PARAM_START', 10))
        stop = int(os.environ.get('TOOL2_SCREENING_PARAM_STOP', 100))
        step = int(os.environ.get('TOOL2_SCREENING_PARAM_STEP', 5))
        SCREENING_PARAM_VALUES = list(range(start, stop + 1, step))
    
    if os.environ.get('TOOL2_SCREENING_ASCENDING'):
        SCREENING_ASCENDING = [x.strip().lower() == 'true' for x in os.environ['TOOL2_SCREENING_ASCENDING'].split(',')]
    
    if os.environ.get('TOOL2_FACTOR_COMBINE_MODE'):
        FACTOR_COMBINE_MODE = os.environ['TOOL2_FACTOR_COMBINE_MODE']

    if os.environ.get('TOOL2_PROGRESS_FILE'):
        PROGRESS_FILE = os.environ['TOOL2_PROGRESS_FILE']

    if os.environ.get('TOOL2_STOP_FILE'):
        STOP_FILE = os.environ['TOOL2_STOP_FILE']

    if os.environ.get('TOOL2_ENABLE_CHECKPOINT') is not None:
        ENABLE_CHECKPOINT = (os.environ['TOOL2_ENABLE_CHECKPOINT'] == '1')

    if os.environ.get('TOOL2_CHECKPOINT_DIR'):
        CHECKPOINT_DIR = os.environ['TOOL2_CHECKPOINT_DIR']
    else:
        CHECKPOINT_DIR = ''

    if os.environ.get('TOOL2_ENABLE_CHART') is not None:
        ENABLE_CHART = (os.environ['TOOL2_ENABLE_CHART'] == '1')

    # 修复 B5-5: 校验因子参数范围非空，防止反转的 start/stop 导致空 range 静默跳过搜索
    if not list(FILTER_PARAM_VALUES):
        raise ValueError(
            "FILTER_PARAM_VALUES 为空，请检查 TOOL2_FILTER_PARAM_START/STOP/STEP "
            "（需 start <= stop 且 step > 0）"
        )
    if not list(SCREENING_PARAM_VALUES):
        raise ValueError(
            "SCREENING_PARAM_VALUES 为空，请检查 TOOL2_SCREENING_PARAM_START/STOP/STEP "
            "（需 start <= stop 且 step > 0）"
        )

    # 修复：因子名称格式转换 - 将 Alpha_XXX 转换为 Alpha_factors.Alpha_XXX
    def _normalize_factor_name(name):
        if name.startswith('Alpha_') and not name.startswith('Alpha_factors.'):
            return f'Alpha_factors.{name}'
        return name
    
    FILTER_FACTOR_NAMES = [_normalize_factor_name(n) for n in FILTER_FACTOR_NAMES]
    SCREENING_FACTOR_NAMES = [_normalize_factor_name(n) for n in SCREENING_FACTOR_NAMES]

    # 修复 C-2: 启用过滤因子优化但未选择任何因子时抛异常，而非静默回退到硬编码默认
    # 原实现：FILTER_FACTOR_NAMES = ['MaxDrawdown', 'Drawdown'] 作为模块级默认，
    # 用户清空 UI 多选后 env var 为空字符串，os.environ.get 返回 falsy，
    # 导致模块级默认仍生效，用户误以为用自定义因子实际跑的是默认因子。
    if ENABLE_FILTER_OPTIMIZATION and not FILTER_FACTOR_NAMES:
        raise ValueError(
            "修复 C-2: 启用了过滤因子优化但未选择任何过滤因子。"
            "请在 UI 中至少选择一个因子，或关闭 ENABLE_FILTER_OPTIMIZATION。"
        )

    # 确保输出目录存在
    os.makedirs(OUTPUT_DIR, exist_ok=True)

    combine_desc = '与config因子取并集' if FACTOR_COMBINE_MODE == 'union' else '覆盖同类同名因子(保留config其他因子)'
    logger.info(f"因子组合模式: {combine_desc}")

    if ENABLE_FILTER_OPTIMIZATION:
        eff_filter_factor_names = FILTER_FACTOR_NAMES
        eff_filter_param_values = FILTER_PARAM_VALUES
        eff_filter_rules = FILTER_RULES
        eff_filter_keep_conditions = FILTER_KEEP_CONDITIONS
        eff_filter_factor_types = FILTER_FACTOR_TYPES
        eff_screening_factor_names = []
        eff_screening_param_values = []
        eff_screening_ascending = []
    else:
        eff_filter_factor_names = []
        eff_filter_param_values = []
        eff_filter_rules = []
        eff_filter_keep_conditions = []
        eff_filter_factor_types = []
        # 筛选模式：SCREENING_FACTOR_NAMES 为空时从 config 读取
        if SCREENING_FACTOR_NAMES:
            eff_screening_factor_names = SCREENING_FACTOR_NAMES
        else:
            eff_screening_factor_names = [factor[0] for factor in config.screening_factors]
        eff_screening_param_values = SCREENING_PARAM_VALUES
        eff_screening_ascending = SCREENING_ASCENDING

    # 创建优化器并加载数据（仅一次磁盘 I/O）
    optimizer = SimpleFactorOptimizer(config=config, target_metric='sharpe_ratio')
    fund_data = optimizer.load_data()

    # 计算总迭代次数（每个参数组合算一次）
    total_iterations = 0
    if ENABLE_FILTER_OPTIMIZATION:
        total_iterations = len(eff_filter_factor_names) * len(eff_filter_factor_types) * \
                          len(eff_filter_keep_conditions) * len(eff_filter_rules) * \
                          len(list(eff_filter_param_values))
    else:
        total_iterations = len(eff_screening_factor_names) * len(eff_screening_ascending) * \
                          len(list(eff_screening_param_values))

    logger.info(f"预计总迭代次数: {total_iterations}")
    _progress.set_total(total_iterations)
    _progress.advance(0, "初始化")

    # 断点续传：构建 CheckpointManager（若启用）
    checkpoint = None
    if ENABLE_CHECKPOINT:
        from tools.checkpoint_manager import CheckpointManager

        ckpt_dir = CHECKPOINT_DIR if CHECKPOINT_DIR else os.path.join(OUTPUT_DIR, "checkpoint")
        os.makedirs(ckpt_dir, exist_ok=True)
        ckpt_path = os.path.join(ckpt_dir, "tool2_checkpoint.json")

        # 任务签名：因子列表/类型/规则变更后忽略旧 checkpoint
        if ENABLE_FILTER_OPTIMIZATION:
            sig = CheckpointManager.build_task_signature(
                factor_names=eff_filter_factor_names,
                factor_types=eff_filter_factor_types,
                filter_rules=eff_filter_rules,
                keep_conditions=eff_filter_keep_conditions,
                target_metric='sharpe_ratio',
                combine_mode=FACTOR_COMBINE_MODE,
            )
        else:
            sig = CheckpointManager.build_task_signature(
                factor_names=eff_screening_factor_names,
                factor_types=['screening'],
                filter_rules=['N/A'],
                keep_conditions=['N/A'],
                target_metric='sharpe_ratio',
                combine_mode=FACTOR_COMBINE_MODE,
            )

        checkpoint = CheckpointManager(ckpt_path, task_signature=sig)

        # 保存运行参数配置（供 UI 复用）
        # 从参数列表推算 start/stop/step（列表可能是 list(range(...))，无 .start/.stop 属性）
        _filter_params = eff_filter_param_values
        _screening_params = eff_screening_param_values
        _fp_start = _filter_params[0] if _filter_params else 0
        _fp_stop = _filter_params[-1] if _filter_params else 0
        _fp_step = (_filter_params[1] - _filter_params[0]) if len(_filter_params) >= 2 else 1
        _sp_start = _screening_params[0] if _screening_params else 0
        _sp_stop = _screening_params[-1] if _screening_params else 0
        _sp_step = (_screening_params[1] - _screening_params[0]) if len(_screening_params) >= 2 else 1

        run_config = {
            "mode": "filter" if ENABLE_FILTER_OPTIMIZATION else "screening",
            "combine_mode": FACTOR_COMBINE_MODE,
            "factor_names": eff_filter_factor_names if ENABLE_FILTER_OPTIMIZATION else eff_screening_factor_names,
            "param_start": _fp_start if ENABLE_FILTER_OPTIMIZATION else _sp_start,
            "param_stop": _fp_stop if ENABLE_FILTER_OPTIMIZATION else _sp_stop,
            "param_step": _fp_step if ENABLE_FILTER_OPTIMIZATION else _sp_step,
            "filter_rules": eff_filter_rules if ENABLE_FILTER_OPTIMIZATION else [],
            "keep_conditions": eff_filter_keep_conditions if ENABLE_FILTER_OPTIMIZATION else [],
            "factor_types": eff_filter_factor_types if ENABLE_FILTER_OPTIMIZATION else [],
            "ascending": eff_screening_ascending if not ENABLE_FILTER_OPTIMIZATION else [],
            "enable_chart": ENABLE_CHART,
        }
        checkpoint.set_run_config(run_config)
        logger.info("💾 运行参数配置已保存到 checkpoint")

        # 计算 checkpoint 已覆盖的迭代数（用于日志 + 进度调整）
        finished_keys = set(checkpoint.keys())
        logger.info("=" * 60)
        logger.info(f"⏯️  断点续传已启用: {ckpt_path}")
        logger.info(f"  已完成参数组合: {len(finished_keys)}/{total_iterations}")
        if len(finished_keys) > 0:
            skipped = sum(1 for k in finished_keys
                         if (ENABLE_FILTER_OPTIMIZATION and k[0] in eff_filter_factor_names) or
                            (not ENABLE_FILTER_OPTIMIZATION and k[0] in eff_screening_factor_names))
            logger.info(f"  预计本次跳过: {skipped} 个评估（直接复用历史结果）")
        logger.info("=" * 60)

    all_results = []

    try:
        if ENABLE_FILTER_OPTIMIZATION:
            logger.info("=" * 60)
            logger.info("【模式：过滤因子优化】开始执行过滤因子优化（前置过滤和后置过滤）")
            logger.info("筛选因子配置：使用 config.py 中的配置")
            logger.info(f"筛选因子列表: {[f[0] for f in config.screening_factors]}")

            for factor_name in eff_filter_factor_names:
                for factor_type in eff_filter_factor_types:
                    for keep_condition in eff_filter_keep_conditions:
                        for filter_rule in eff_filter_rules:
                            if _should_stop():
                                logger.info("检测到停止信号，终止优化")
                                return

                            if _pause_event is not None:
                                # M2-1 修复: wait() 加 timeout，暂停期间也能响应停止信号
                                # 原 bug: _pause_event.wait() 无 timeout，暂停期间无法响应停止信号
                                while not _pause_event.wait(timeout=1.0):
                                    if _should_stop():
                                        logger.info("暂停期间检测到停止信号，终止优化")
                                        return
                                if _should_stop():
                                    logger.info("检测到停止信号，终止优化")
                                    return

                            logger.info(f"开始优化过滤因子: {factor_name} | 类型: {factor_type} | 规则: {filter_rule} | 保留: {keep_condition}")

                            results_df, csv_path, image_path = run_simple_optimization(
                                factor_name=factor_name,
                                param_values=eff_filter_param_values,
                                target_metric='sharpe_ratio',
                                factor_type=factor_type,
                                filter_rule=filter_rule,
                                keep_condition=keep_condition,
                                output_dir=OUTPUT_DIR,
                                fund_data=fund_data,
                                optimizer=optimizer,
                                checkpoint=checkpoint,  # 断点续传
                                enable_chart=ENABLE_CHART,  # 图表开关
                            )

                            logger.info(f"过滤因子 {factor_name} (type={factor_type}, keep={keep_condition}) 完成 → {csv_path}")

                            results_df['filter_rule'] = filter_rule
                            results_df['keep_condition'] = keep_condition
                            results_df['factor_type'] = factor_type
                            all_results.append(results_df)

                            # evaluate_single_factor 内部已自动更新进度，此处无需 advance
                            if _should_stop():
                                logger.info("检测到停止信号，终止优化")
                                return
        else:
            logger.info("=" * 60)
            logger.info("【模式：筛选因子优化】开始执行筛选因子优化（用于排序选股）")
            logger.info(f"前置过滤因子: {[f[0] for f in config.pre_filter_factors]}")
            logger.info(f"后置过滤因子: {[f[0] for f in config.post_filter_factors]}")

            for factor_name in eff_screening_factor_names:
                for ascending in eff_screening_ascending:
                    if _should_stop():
                        logger.info("检测到停止信号，终止优化")
                        return

                    if _pause_event is not None:
                        # M2-1 修复: wait() 加 timeout，暂停期间也能响应停止信号
                        while not _pause_event.wait(timeout=1.0):
                            if _should_stop():
                                logger.info("暂停期间检测到停止信号，终止优化")
                                return
                        if _should_stop():
                            logger.info("检测到停止信号，终止优化")
                            return

                    logger.info(f"开始优化筛选因子: {factor_name} | 排序: {'升序' if ascending else '降序'}")

                    results_df, csv_path, image_path = run_simple_optimization(
                        factor_name=factor_name,
                        param_values=eff_screening_param_values,
                        target_metric='sharpe_ratio',
                        factor_type='screening',
                        keep_condition=None,
                        ascending=ascending,
                        output_dir=OUTPUT_DIR,
                        fund_data=fund_data,
                        optimizer=optimizer,
                        checkpoint=checkpoint,  # 断点续传
                        enable_chart=ENABLE_CHART,  # 图表开关
                    )

                    logger.info(f"筛选因子 {factor_name} (ascending={ascending}) 完成 → {csv_path}")

                    results_df['filter_rule'] = 'N/A'
                    results_df['keep_condition'] = 'N/A'
                    results_df['factor_type'] = 'screening'
                    all_results.append(results_df)

                    if _should_stop():
                        logger.info("检测到停止信号，终止优化")
                        return

        # 生成汇总 CSV
        if all_results:
            summary_df = pd.concat(all_results, ignore_index=True)
            sort_col = 'sharpe_ratio' if 'sharpe_ratio' in summary_df.columns else 'cumulative_net_value'
            summary_df = summary_df.sort_values(sort_col, ascending=False).reset_index(drop=True)

            timestamp = datetime.now().strftime('%Y%m%d_%H%M%S')
            summary_csv_path = os.path.join(OUTPUT_DIR, f'所有因子汇总_{timestamp}.csv')
            summary_df.to_csv(summary_csv_path, index=False, encoding='utf-8-sig')

            logger.info("=" * 60)
            logger.info("所有因子优化完成！")
            logger.info(f"汇总CSV文件已保存: {summary_csv_path}")
            logger.info(f"共汇总 {len(summary_df)} 条结果，按 {sort_col} 倒序排序")

            top10_cols = ['factor_name', 'factor_param', sort_col, 'annual_return', 'max_drawdown']
            display_cols = [c for c in top10_cols if c in summary_df.columns]
            logger.info("\n前10名结果:\n" + summary_df[display_cols].head(10).to_string(index=False))
        else:
            logger.warning("所有因子优化完成，但没有结果数据，无法生成汇总CSV文件")

    finally:
        optimizer.restore_cache()


if __name__ == '__main__':
    main()

