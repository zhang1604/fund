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
import logging
import copy
from datetime import datetime
from pathlib import Path
import warnings

warnings.filterwarnings('ignore', category=FutureWarning)
warnings.filterwarnings('ignore', category=DeprecationWarning)

# 添加项目根目录到Python路径
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

# 设置中文字体
matplotlib.rcParams['font.sans-serif'] = ['SimHei', 'Microsoft YaHei']
matplotlib.rcParams['axes.unicode_minus'] = False

# 配置日志
logger = logging.getLogger('tool3_param_optimizer')
logger.setLevel(logging.INFO)
if not logger.handlers:
    _handler = logging.StreamHandler()
    _handler.setFormatter(logging.Formatter('%(asctime)s [%(levelname)s] %(message)s', datefmt='%H:%M:%S'))
    logger.addHandler(_handler)

# 导入必要的模块
import config
from program.step1_prepare_data import prepare_data
from program.step2_calculate_factors import calc_factors
from program.step3_select_fund import load_from_hdf, calculate_capital_growth, optimize_fund_data_index, build_slim_fund_data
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
OFFSET_RANGE = range(0, 5, 1)

# ====================================================================================================

# 创建输出目录（修复 5.1: 使用 Path 确保跨平台兼容性）
program_name = 'test'
output_dir = str(Path(__file__).resolve().parent.parent / 'data' / 'tool3结果' / program_name)
os.makedirs(output_dir, exist_ok=True)


class Tool3Progress:
    """线程安全的进度追踪器，供 UI 轮询读取。"""
    def __init__(self):
        import threading
        self._lock = threading.Lock()
        self._current = 0
        self._total = 0
        self._stage = ''

    def set_total(self, total: int):
        """设置总迭代次数（在 main 开始时调用）。"""
        with self._lock:
            self._total = total
            self._current = 0

    def advance(self, count: int = 1, stage: str = ''):
        """推进进度（每次迭代后调用）。"""
        with self._lock:
            self._current += count
            if stage:
                self._stage = stage

    def update(self, current: int, total: int, stage: str = ''):
        """直接设置进度（兼容旧接口）。"""
        with self._lock:
            self._current = current
            self._total = total
            if stage:
                self._stage = stage

    def get(self) -> tuple[int, int, str]:
        """返回 (current, total, stage)。"""
        with self._lock:
            return (self._current, self._total, self._stage)


_progress = Tool3Progress()


def get_progress() -> tuple[int, int, str]:
    """供 UI 轮询读取进度。"""
    return _progress.get()


# 控制事件（由 UI 通过 set_control_events 注入）
# 修复: 原实现无停止机制，UI 停止按钮只清状态不杀线程，强制解锁后线程继续跑污染缓存
_stop_event = None


def set_control_events(stop_event=None, pause_event=None):
    """由 UI 设置停止事件，用于控制优化循环。"""
    global _stop_event
    _stop_event = stop_event


def _should_stop() -> bool:
    """优化循环调用，判断是否收到停止信号。"""
    return _stop_event is not None and _stop_event.is_set()

# ====================================================================================================


class TempConfig:
    """
    临时配置对象（修复 5.3: 从匿名内部类提升为模块级类，添加属性声明提升类型安全）

    用于参数优化时创建配置副本，避免修改原始 config 模块。
    """
    # 持仓配置
    holding_period: int
    max_holding_count: int
    reallocate_funds: bool
    offset_list: list
    min_shares: int
    enable_min_shares: bool
    keep_holding_on_empty: bool
    # 因子配置
    factor_config: dict
    # 资金和费用配置
    initial_usdt: float
    spot_c_rate: float
    # 数据配置
    fund_path: str
    data_config: dict
    backtest_time_config: dict
    # 策略配置
    backtest_name: str


class ParameterOptimizer:
    """参数优化器"""

    def __init__(self, base_config, fund_data=None, checkpoint_manager=None):
        """
        初始化参数优化器

        Parameters:
        base_config (module): 基础配置模块
        fund_data (dict): 预加载的基金数据（可选，传入时跳过 load_fund_data）
        checkpoint_manager: 可选的 CheckpointManager 实例，用于断点续传（修复 H-4）
        """
        self.base_config = base_config
        self.results = []  # 仅存储指标，不存储 capital_curve（修复 2.1）
        self._capital_curves = {}  # 独立存储 capital_curve，绘图后释放（修复 2.1/2.3）
        self._next_curve_id = 0
        self.fund_data = None
        # 修复 P1-3: HDF 缓存备份路径（load_fund_data 会覆盖主缓存，结束后恢复）
        self._cache_file = None
        self._cache_backup = None
        # 修复 B6-13: cache_guard 上下文实例（load_fund_data 启动，restore_cache 结束）
        self._cache_guard_cm = None
        # 修复 H-4: CheckpointManager 实例（可选），用于断点续传
        self.checkpoint_manager = checkpoint_manager
        # 修复 4.4: 不在 __init__ 强制加载，改为延迟加载或复用传入的数据
        if fund_data is not None:
            self.fund_data = fund_data
            logger.info(f"复用预加载的基金数据: {len(fund_data)} 只基金")
        else:
            self.load_fund_data()

    def load_fund_data(self):
        """
        加载基金数据并验证缓存一致性

        修复 1.2: 调用 prepare_data + calc_factors 确保缓存与当前 config.py 一致
        修复 1.1/2.2: 加载后由 run_backtest 通过 fund_data 参数复用，避免重复磁盘 I/O
        修复 P1-3: 覆盖主缓存前先备份，结束后通过 restore_cache() 恢复，防止中断污染
        修复 B6-13: 备份/恢复逻辑委托 tools.cache_guard.cache_guard，
                    同时升级获得 C-1 .ok 原子标志（原 tool3 缺失此保护）
        """
        # 延迟导入避免循环依赖
        from tools.cache_guard import cache_guard

        fund_path = getattr(self.base_config, 'fund_path', 'data/fund-in-candle-csv')
        fund_data_file = os.path.join(fund_path, 'cache', 'fund_data_with_factors.h5')

        # 修复 P1-3 + B6-13: 委托 cache_guard 备份主缓存
        # cache_guard 提供 C-1 .ok 原子标志 + H-5 恢复失败强制重算
        self._cache_file = fund_data_file
        self._cache_guard_cm = cache_guard(fund_data_file, config_module=self.base_config)
        # 手动 __enter__ 启动备份生命周期；restore_cache() 中 __exit__ 结束
        self._cache_backup = self._cache_guard_cm.__enter__()

        # 修复 1.2: 确保缓存与当前 config 一致
        logger.info("验证并准备数据缓存（确保与当前 config 一致）...")
        prepare_data(self.base_config)
        calc_factors(self.base_config)

        logger.info(f"加载基金数据: {fund_data_file}")
        self.fund_data = load_from_hdf(fund_data_file)
        # 修复 B5-2: 空基金数据短路，防止后续网格搜索产生无意义结果
        if not self.fund_data:
            logger.error(f"加载基金数据为空: {fund_data_file}，无法继续参数优化")
            raise RuntimeError("基金数据为空，无法进行参数优化（load_from_hdf 返回 {}）")
        # P1-1: 设置 DatetimeIndex，让回测调仓日过滤走 searchsorted 快路径（O(log n)）
        optimize_fund_data_index(self.fund_data)
        logger.info(f"成功加载 {len(self.fund_data)} 只基金的数据")

    def restore_cache(self):
        """修复 P1-3 + B6-13: 委托 cache_guard 恢复主缓存，防止迭代过程污染下游工具

        cache_guard 内部已实现（无需本方法重复逻辑）:
        - C-1: .ok 原子标志校验备份完整性，无标志视为中断残留并重算
        - H-5: 恢复失败时强制重算（calc_factors），不能保持污染状态
        - 无备份文件: 直接重算主缓存

        本方法仅触发 cache_guard 上下文的 __exit__；若 __init__ 时复用了传入的
        fund_data（未走 load_fund_data 路径），则 _cache_guard_cm 为 None，直接返回。
        """
        cm = getattr(self, '_cache_guard_cm', None)
        if cm is None:
            return  # 无备份生命周期（如复用传入 fund_data 的场景）
        self._cache_guard_cm = None  # 防止重复 __exit__
        try:
            cm.__exit__(None, None, None)
        except RuntimeError:
            # cache_guard 的 __exit__ 已尝试重算；若重算也失败，向上抛
            raise
    
    def _create_temp_config(self):
        """
        创建临时配置对象

        修复 1.4: 使用 deepcopy 替代浅拷贝，防止因子列表交叉污染
        修复 5.3: TempConfig 提升为模块级类，添加属性声明提升类型安全

        Returns:
            TempConfig: 临时配置对象
        """
        temp_config = TempConfig()

        # 复制基础配置的所有属性
        temp_config.holding_period = self.base_config.holding_period
        temp_config.max_holding_count = self.base_config.max_holding_count
        temp_config.reallocate_funds = self.base_config.reallocate_funds
        temp_config.offset_list = self.base_config.offset_list.copy() if hasattr(self.base_config, 'offset_list') else [0]
        # 修复 1.4: deepcopy 防止因子元组列表交叉污染
        temp_config.factor_config = {
            'screening_factors': copy.deepcopy(self.base_config.factor_config.get('screening_factors', [])),
            'pre_filter_factors': copy.deepcopy(self.base_config.factor_config.get('pre_filter_factors', [])),
            'post_filter_factors': copy.deepcopy(self.base_config.factor_config.get('post_filter_factors', [])),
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
        运行单次回测（纯内存数据流，无磁盘 I/O）

        修复 1.1/3.1: 传入 self.fund_data 避免每次迭代从磁盘重新加载
        修复 3.2: skip_chart=True 跳过 Plotly HTML 生成
        修复 3.3: verbose=False 抑制回测内部冗余输出
        修复 4.2: 异常使用 logger.exception 记录完整堆栈
        修复 5.4: 移除多余的 performance_results 字典

        Parameters:
        config_params (dict): 配置参数

        Returns:
        dict: 回测结果，失败返回 None
        """
        # 停止信号检查（UI 停止按钮）：收到则立即退出，避免继续回测
        if _should_stop():
            return None

        temp_config = self._create_temp_config()

        for key, value in config_params.items():
            setattr(temp_config, key, value)

        try:
            # 修复 1.1/3.1: 传入内存中的 fund_data，避免磁盘重载
            # P1-2: 列裁剪，避免回测热循环 .copy() 复制全部因子列
            slim_fund_data = build_slim_fund_data(self.fund_data, temp_config.factor_config)
            capital_result = calculate_capital_growth(
                temp_config,
                offset=config_params.get('offset', 0),
                fund_data=slim_fund_data,
                verbose=False,  # 修复 3.3: 抑制回测内部海量输出
            )

            capital_df = capital_result[0] if isinstance(capital_result, tuple) else capital_result

            if capital_df.empty:
                return None

            # 修复 3.2: skip_chart=True 避免每次迭代生成 Plotly HTML
            # 修复 5.4: 直接传 capital_df，移除多余的 performance_results 字典
            evaluation_results = evaluate_strategy_detailed(
                capital_df, None, temp_config, None, None, skip_chart=True
            )
            eval_result = evaluation_results['evaluation']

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

            if eval_result['max_drawdown'] != 0:
                result['score'] = eval_result['annual_return'] / abs(eval_result['max_drawdown'])
            else:
                result['score'] = eval_result['annual_return']

            # 修复 2.1: capital_curve 分离到独立字典，self.results 只存指标
            # 绘图方法通过 capital_curve_id 引用，绘图完成后释放
            curve_id = self._next_curve_id
            self._next_curve_id += 1
            self._capital_curves[curve_id] = capital_df
            result['capital_curve_id'] = curve_id
            # 保留 capital_curve 引用用于本轮绘图（绘图方法会从 results 提取）
            result['capital_curve'] = capital_df

            return result

        except Exception as e:
            # 修复 4.2: 使用 logger.exception 记录完整堆栈，而非静默吞没
            logger.exception(f"回测失败 (config={config_params}): {e}")
            return None

    # 修复 H-4: Checkpoint 断点续传辅助方法
    def _checkpoint_key(self, param_name: str, param_value) -> tuple:
        """构造 checkpoint key tuple"""
        return (param_name, param_value)

    def _check_checkpoint(self, param_name: str, param_value):
        """检查 checkpoint 是否有该参数的结果

        Returns:
            dict 或 None：命中返回缓存的结果指标，未命中返回 None
        """
        if self.checkpoint_manager is None:
            return None
        key = self._checkpoint_key(param_name, param_value)
        cached = self.checkpoint_manager.get(key)
        if cached is not None:
            logger.info(f"  [Checkpoint] 命中缓存: {param_name}={param_value}，跳过回测")
            return cached
        return None

    def _save_checkpoint(self, param_name: str, param_value, result: dict):
        """将回测结果存入 checkpoint（含 score + metrics）"""
        if self.checkpoint_manager is None or result is None:
            return
        key = self._checkpoint_key(param_name, param_value)
        metrics = {
            'cumulative_net_value': result.get('cumulative_net_value'),
            'annual_return': result.get('annual_return'),
            'max_drawdown': result.get('max_drawdown'),
            'sharpe_ratio': result.get('sharpe_ratio'),
            'win_rate': result.get('win_rate'),
            'profit_loss_ratio': result.get('profit_loss_ratio'),
        }
        score = result.get('score', 0)
        self.checkpoint_manager.put(key, score, metrics)
        logger.info(f"  [Checkpoint] 已保存: {param_name}={param_value}")

    def _release_capital_curves(self, results):
        """
        绘图后释放 capital_curve 内存（修复 2.3）

        Parameters:
        results (list): 已完成绘图的 result 列表
        """
        for r in results:
            curve_id = r.get('capital_curve_id')
            if curve_id is not None and curve_id in self._capital_curves:
                del self._capital_curves[curve_id]
            # 从 result 中也移除 capital_curve 引用
            if 'capital_curve' in r:
                del r['capital_curve']
    
    def optimize_holding_period(self, period_range):
        """
        优化持仓周期参数
        
        Parameters:
        period_range (list): 持仓周期范围，如 [3, 5, 7, 10, 15, 20]
        """
        logger.info(f"{'='*80}")
        logger.info("开始优化持仓周期参数 (holding_period)")
        logger.info(f"搜索范围: {period_range}")
        logger.info(f"{'='*80}")
        
        results = []

        for period in period_range:
            logger.info(f"测试持仓周期: {period} 天")

            # 修复 H-4: 断点续传 — 检查 checkpoint 是否已有该参数结果
            cached = self._check_checkpoint('holding_period', period)
            if cached is not None:
                # 命中缓存，重建 result 结构（capital_curve 无法缓存，绘图时跳过）
                result = {
                    'config': {
                        'holding_period': period,
                        'max_holding_count': self.base_config.max_holding_count,
                        'reallocate_funds': self.base_config.reallocate_funds,
                        'offset': self.base_config.offset_list[0] if self.base_config.offset_list else 0,
                    },
                    'cumulative_net_value': cached['metrics'].get('cumulative_net_value'),
                    'annual_return': cached['metrics'].get('annual_return'),
                    'max_drawdown': cached['metrics'].get('max_drawdown'),
                    'sharpe_ratio': cached['metrics'].get('sharpe_ratio'),
                    'win_rate': cached['metrics'].get('win_rate'),
                    'profit_loss_ratio': cached['metrics'].get('profit_loss_ratio'),
                    'score': cached.get('score', 0),
                    'capital_curve': None,
                    'capital_curve_id': None,
                }
                results.append(result)
                _progress.advance(1, f"优化持仓周期: {period}天 (缓存命中)")
                continue

            config_params = {
                'holding_period': period,
                'max_holding_count': self.base_config.max_holding_count,
                'reallocate_funds': self.base_config.reallocate_funds,
                'offset': self.base_config.offset_list[0] if self.base_config.offset_list else 0,
            }

            result = self.run_backtest(config_params)

            if result:
                results.append(result)
                # 修复 H-4: 保存到 checkpoint
                self._save_checkpoint('holding_period', period, result)
                logger.info(f"  累计净值: {result['cumulative_net_value']:.2f}, "
                      f"年化收益: {result['annual_return']:.2f}%, "
                      f"最大回撤: {result['max_drawdown']:.2f}%, "
                      f"综合评分: {result['score']:.2f}")

            _progress.advance(1, f"优化持仓周期: {period}天")
        
        # 保存结果
        self.results.extend(results)
        
        # 绘制结果
        self._plot_holding_period_results(results)
        # 修复 2.3: 绘图后释放 capital_curve 内存
        self._release_capital_curves(results)
        
        # 返回最优参数
        if results:
            best_result = max(results, key=lambda x: x['score'])
            logger.info(f"最优持仓周期: {best_result['config']['holding_period']} 天")
            logger.info(f"综合评分: {best_result['score']:.2f}")
            return best_result
        
        return None
    
    def optimize_max_holding_count(self, count_range):
        """
        优化最大持仓基金数量参数
        
        Parameters:
        count_range (list): 最大持仓数量范围，如 [3, 5, 8, 10, 15, 20]
        """
        logger.info(f"{'='*80}")
        logger.info("开始优化最大持仓基金数量参数 (max_holding_count)")
        logger.info(f"搜索范围: {count_range}")
        logger.info(f"{'='*80}")
        
        results = []
        
        for count in count_range:
            logger.info(f"测试最大持仓数量: {count}")

            # 修复 H-4: 断点续传
            cached = self._check_checkpoint('max_holding_count', count)
            if cached is not None:
                result = {
                    'config': {
                        'holding_period': self.base_config.holding_period,
                        'max_holding_count': count,
                        'reallocate_funds': self.base_config.reallocate_funds,
                        'offset': self.base_config.offset_list[0] if self.base_config.offset_list else 0,
                    },
                    'cumulative_net_value': cached['metrics'].get('cumulative_net_value'),
                    'annual_return': cached['metrics'].get('annual_return'),
                    'max_drawdown': cached['metrics'].get('max_drawdown'),
                    'sharpe_ratio': cached['metrics'].get('sharpe_ratio'),
                    'win_rate': cached['metrics'].get('win_rate'),
                    'profit_loss_ratio': cached['metrics'].get('profit_loss_ratio'),
                    'score': cached.get('score', 0),
                    'capital_curve': None,
                    'capital_curve_id': None,
                }
                results.append(result)
                _progress.advance(1, f"优化最大持仓数量: {count} (缓存命中)")
                continue

            config_params = {
                'holding_period': self.base_config.holding_period,
                'max_holding_count': count,
                'reallocate_funds': self.base_config.reallocate_funds,
                'offset': self.base_config.offset_list[0] if self.base_config.offset_list else 0,
            }

            result = self.run_backtest(config_params)

            if result:
                results.append(result)
                # 修复 H-4: 保存到 checkpoint
                self._save_checkpoint('max_holding_count', count, result)
                logger.info(f"  累计净值: {result['cumulative_net_value']:.2f}, "
                      f"年化收益: {result['annual_return']:.2f}%, "
                      f"最大回撤: {result['max_drawdown']:.2f}%, "
                      f"综合评分: {result['score']:.2f}")

            _progress.advance(1, f"优化最大持仓数量: {count}")
        
        # 保存结果
        self.results.extend(results)
        
        # 绘制结果
        self._plot_max_holding_count_results(results)
        # 修复 2.3: 绘图后释放 capital_curve 内存
        self._release_capital_curves(results)
        
        # 返回最优参数
        if results:
            best_result = max(results, key=lambda x: x['score'])
            logger.info(f"最优最大持仓数量: {best_result['config']['max_holding_count']}")
            logger.info(f"综合评分: {best_result['score']:.2f}")
            return best_result
        
        return None
    
    def optimize_reallocate_funds(self):
        """
        优化资金重新分配参数
        """
        logger.info(f"{'='*80}")
        logger.info("开始优化资金重新分配参数 (reallocate_funds)")
        logger.info(f"{'='*80}")
        
        results = []
        options = [True, False]
        
        for reallocate in options:
            logger.info(f"测试资金重新分配: {'启用（满仓）' if reallocate else '禁用（部分仓位）'}")

            # 修复 H-4: 断点续传
            cached = self._check_checkpoint('reallocate_funds', reallocate)
            if cached is not None:
                result = {
                    'config': {
                        'holding_period': self.base_config.holding_period,
                        'max_holding_count': self.base_config.max_holding_count,
                        'reallocate_funds': reallocate,
                        'offset': self.base_config.offset_list[0] if self.base_config.offset_list else 0,
                    },
                    'cumulative_net_value': cached['metrics'].get('cumulative_net_value'),
                    'annual_return': cached['metrics'].get('annual_return'),
                    'max_drawdown': cached['metrics'].get('max_drawdown'),
                    'sharpe_ratio': cached['metrics'].get('sharpe_ratio'),
                    'win_rate': cached['metrics'].get('win_rate'),
                    'profit_loss_ratio': cached['metrics'].get('profit_loss_ratio'),
                    'score': cached.get('score', 0),
                    'capital_curve': None,
                    'capital_curve_id': None,
                }
                results.append(result)
                _progress.advance(1, f"优化资金重新分配: {'启用' if reallocate else '禁用'} (缓存命中)")
                continue

            config_params = {
                'holding_period': self.base_config.holding_period,
                'max_holding_count': self.base_config.max_holding_count,
                'reallocate_funds': reallocate,
                'offset': self.base_config.offset_list[0] if self.base_config.offset_list else 0,
            }

            result = self.run_backtest(config_params)

            if result:
                results.append(result)
                # 修复 H-4: 保存到 checkpoint
                self._save_checkpoint('reallocate_funds', reallocate, result)
                logger.info(f"  累计净值: {result['cumulative_net_value']:.2f}, "
                      f"年化收益: {result['annual_return']:.2f}%, "
                      f"最大回撤: {result['max_drawdown']:.2f}%, "
                      f"综合评分: {result['score']:.2f}")

            _progress.advance(1, f"优化资金重新分配: {'启用' if reallocate else '禁用'}")
        
        # 保存结果
        self.results.extend(results)
        
        # 绘制结果
        self._plot_reallocate_funds_results(results)
        # 修复 2.3: 绘图后释放 capital_curve 内存
        self._release_capital_curves(results)
        
        # 返回最优参数
        if results:
            best_result = max(results, key=lambda x: x['score'])
            logger.info(f"最优资金重新分配: {'启用（满仓）' if best_result['config']['reallocate_funds'] else '禁用（部分仓位）'}")
            logger.info(f"综合评分: {best_result['score']:.2f}")
            return best_result
        
        return None
    
    def optimize_offset_list(self, offset_range):
        """
        优化调仓起始偏移天数参数
        
        Parameters:
        offset_range (list): 偏移天数范围，如 [0, 1, 2, 3, 4]
        """
        logger.info(f"{'='*80}")
        logger.info("开始优化调仓起始偏移天数参数 (offset_list)")
        logger.info(f"搜索范围: {offset_range}")
        logger.info(f"{'='*80}")
        
        results = []
        
        for offset in offset_range:
            logger.info(f"测试偏移天数: {offset}")

            # 修复 H-4: 断点续传 — 检查 checkpoint 是否已有该参数结果
            cached = self._check_checkpoint('offset', offset)
            if cached is not None:
                # 命中缓存，重建 result 结构（capital_curve 无法缓存，绘图时跳过）
                result = {
                    'config': {
                        'holding_period': self.base_config.holding_period,
                        'max_holding_count': self.base_config.max_holding_count,
                        'reallocate_funds': self.base_config.reallocate_funds,
                        'offset': offset,
                    },
                    'cumulative_net_value': cached['metrics'].get('cumulative_net_value'),
                    'annual_return': cached['metrics'].get('annual_return'),
                    'max_drawdown': cached['metrics'].get('max_drawdown'),
                    'sharpe_ratio': cached['metrics'].get('sharpe_ratio'),
                    'win_rate': cached['metrics'].get('win_rate'),
                    'profit_loss_ratio': cached['metrics'].get('profit_loss_ratio'),
                    'score': cached.get('score', 0),
                    'capital_curve': None,
                    'capital_curve_id': None,
                }
                results.append(result)
                _progress.advance(1, f"优化偏移天数: {offset} (缓存命中)")
                continue

            config_params = {
                'holding_period': self.base_config.holding_period,
                'max_holding_count': self.base_config.max_holding_count,
                'reallocate_funds': self.base_config.reallocate_funds,
                'offset': offset,
            }
            
            result = self.run_backtest(config_params)
            
            if result:
                results.append(result)
                # 修复 H-4: 保存到 checkpoint
                self._save_checkpoint('offset', offset, result)
                logger.info(f"  累计净值: {result['cumulative_net_value']:.2f}, "
                      f"年化收益: {result['annual_return']:.2f}%, "
                      f"最大回撤: {result['max_drawdown']:.2f}%, "
                      f"综合评分: {result['score']:.2f}")
            
            _progress.advance(1, f"优化偏移天数: {offset}")
        
        # 保存结果
        self.results.extend(results)
        
        # 绘制结果
        self._plot_offset_list_results(results)
        # 修复 2.3: 绘图后释放 capital_curve 内存
        self._release_capital_curves(results)
        
        # 返回最优参数
        if results:
            best_result = max(results, key=lambda x: x['score'])
            logger.info(f"最优偏移天数: {best_result['config']['offset']}")
            logger.info(f"综合评分: {best_result['score']:.2f}")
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
        logger.info(f"图表已保存到: {filepath}")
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
        logger.info(f"图表已保存到: {filepath}")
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
        logger.info(f"图表已保存到: {filepath}")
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
        logger.info(f"图表已保存到: {filepath}")
        plt.close()
    
    
    def save_results_to_csv(self):
        """保存所有优化结果到CSV文件"""
        if not self.results:
            logger.warning("没有结果可保存")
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
        logger.info(f"结果已保存到: {csv_filepath}")
        
        return csv_filepath
    
    def _get_param_type(self, config):
        """
        获取参数类型

        修复 1.3: 原逻辑错误——所有 config_params 都含 holding_period 和 max_holding_count，
        导致永远命中第一个分支返回 'holding_config'，因子优化结果全部被误归类。

        新逻辑：优先检查 factor_config（因子优化专属字段），
        再检查与 base_config 的差异判断持仓参数优化类型。
        """
        # 优先检查因子配置（因子优化专属）
        if 'factor_config' in config:
            factor_config = config['factor_config']
            # 判断因子配置是否与 base_config 不同
            base_fc = self.base_config.factor_config
            if factor_config.get('pre_filter_factors') != base_fc.get('pre_filter_factors', []):
                if factor_config.get('pre_filter_factors'):
                    return f'pre_filter_{factor_config["pre_filter_factors"][0][0]}'
            if factor_config.get('screening_factors') != base_fc.get('screening_factors', []):
                if factor_config.get('screening_factors'):
                    return f'screening_{factor_config["screening_factors"][0][0]}'
            if factor_config.get('post_filter_factors') != base_fc.get('post_filter_factors', []):
                if factor_config.get('post_filter_factors'):
                    return f'post_filter_{factor_config["post_filter_factors"][0][0]}'

        # 持仓参数优化：通过对比 base_config 判断哪个参数被修改
        if config.get('holding_period') != self.base_config.holding_period:
            return 'holding_period'
        if config.get('max_holding_count') != self.base_config.max_holding_count:
            return 'max_holding_count'
        if config.get('reallocate_funds') != self.base_config.reallocate_funds:
            return 'reallocate_funds'
        if config.get('offset') != self.base_config.offset_list[0]:
            return 'offset'

        return 'unknown'
    
    def generate_report(self):
        """生成优化报告"""
        if not self.results:
            logger.warning("没有结果可生成报告")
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
        
        logger.info(f"报告已保存到: {report_filepath}")
        
        return report_filepath


def main(config_module=None):
    """
    主函数

    修复 5.5: 支持传入 config 模块，便于独立测试；默认使用模块级 config
    修复 H-2: 入口设置随机种子，确保可复现性
    修复 H-3: 入口清除 _stop_event，防止二次运行立即退出
    """
    if config_module is None:
        config_module = config

    # 修复 H-2: 显式设置随机种子，保证同配置多次运行结果一致
    import random as _random
    import numpy as _np
    _random.seed(42)
    _np.random.seed(42)

    # 修复 H-3: 清除上次运行可能残留的 _stop_event 信号
    # 原实现：_stop_event 由 UI 通过 set_control_events 注入，但 main() 从不 clear()，
    # 导致用户点停止后再点运行，_should_stop() 立即返回 True，二次运行秒退。
    if _stop_event is not None and hasattr(_stop_event, 'clear'):
        _stop_event.clear()
        logger.info("已清除上次运行的停止信号")

    logger.info("="*80)
    logger.info("参数迭代搜索程序")
    logger.info("="*80)

    # 修复 C-3: 在网格搜索入口拦截超限 offset，防止未来函数泄露
    # assert_offset_safe 检查 max(offset_list) > MAX_OFFSET_DAYS_HARD_CAP(30) 则抛 ValueError
    from config_base import assert_offset_safe
    if OPT_OFFSET_LIST:
        assert_offset_safe(list(OFFSET_RANGE))
    else:
        # 未启用 offset 优化时，校验 config 的默认 offset_list
        assert_offset_safe(getattr(config_module, 'offset_list', [0]))

    # 计算总迭代次数
    total_iterations = 0

    if OPT_HOLDING_PERIOD:
        total_iterations += len(HOLDING_PERIOD_RANGE)

    if OPT_MAX_HOLDING_COUNT:
        total_iterations += len(MAX_HOLDING_COUNT_RANGE)

    if OPT_REALLOCATE_FUNDS:
        total_iterations += 2

    if OPT_OFFSET_LIST:
        total_iterations += len(OFFSET_RANGE)

    logger.info(f"预计总迭代次数: {total_iterations}")
    _progress.set_total(total_iterations)
    _progress.update(0, total_iterations, "初始化")

    # 修复 H-4: 创建 CheckpointManager，支持断点续传
    # task_signature 基于 config 的关键参数，config 变更时自动失效旧 checkpoint
    from tools.checkpoint_manager import CheckpointManager
    import hashlib as _hashlib
    _sig_parts = [
        f"hp={getattr(config_module, 'holding_period', 14)}",
        f"mc={getattr(config_module, 'max_holding_count', 4)}",
        f"rf={getattr(config_module, 'reallocate_funds', True)}",
        f"ol={getattr(config_module, 'offset_list', [0])}",
        f"fc={getattr(config_module, 'factor_config', {})}",
    ]
    _task_sig = _hashlib.md5("||".join(_sig_parts).encode("utf-8")).hexdigest()
    _checkpoint_path = os.path.join(output_dir, 'tool3_checkpoint.json')

    checkpoint_mgr = CheckpointManager(
        checkpoint_path=_checkpoint_path,
        task_signature=_task_sig,
    )
    logger.info(f"Checkpoint 已加载：{len(checkpoint_mgr)} 条已完成的记录")

    # 创建优化器（传入 checkpoint_manager 启用断点续传）
    optimizer = ParameterOptimizer(config_module, checkpoint_manager=checkpoint_mgr)

    try:
        # 1. 优化持仓周期
        if OPT_HOLDING_PERIOD and not _should_stop():
            optimizer.optimize_holding_period(HOLDING_PERIOD_RANGE)

        # 2. 优化最大持仓数量
        if OPT_MAX_HOLDING_COUNT and not _should_stop():
            optimizer.optimize_max_holding_count(MAX_HOLDING_COUNT_RANGE)

        # 3. 优化资金重新分配
        if OPT_REALLOCATE_FUNDS and not _should_stop():
            optimizer.optimize_reallocate_funds()

        # 4. 优化偏移天数
        if OPT_OFFSET_LIST and not _should_stop():
            optimizer.optimize_offset_list(OFFSET_RANGE)

        # 保存结果
        _progress.update(total_iterations, total_iterations, "保存结果")
        logger.info("" + "="*80)
        logger.info("保存优化结果")
        logger.info("="*80)
        optimizer.save_results_to_csv()
        optimizer.generate_report()

        _progress.update(total_iterations, total_iterations, "完成")
        logger.info("" + "="*80)
        logger.info("参数优化完成")
        logger.info("="*80)
    finally:
        # m32 修复: optimizer 可能在 try 块早期异常时未定义，需检查存在性
        if 'optimizer' in locals():
            # 修复 P1-3: 无论正常结束还是中断/异常，都恢复原始 HDF 缓存
            optimizer.restore_cache()
        if 'checkpoint_mgr' in locals():
            # 修复 H-4: 确保所有 checkpoint 记录落盘
            checkpoint_mgr.flush(force=True)


if __name__ == '__main__':
    main()
