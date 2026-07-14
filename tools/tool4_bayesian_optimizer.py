"""
贝叶斯优化参数搜索程序
使用 Optuna 框架对多参数进行联合优化，找出最优参数组合

与 tool3（逐个参数单独优化）不同，本工具同时优化多个参数，
考虑参数之间的交互作用，通过贝叶斯优化智能搜索最优组合。

核心特性：
1. 优化前自动预计算搜索空间内所有可能的因子参数
2. 多参数联合优化，考虑参数交互作用
3. 支持基础参数（持仓周期、持仓数量、偏移天数）+ 因子参数联合搜索

安装依赖: pip install optuna plotly
"""

import pandas as pd
import numpy as np
import os
import sys
import io
import importlib
import logging
import contextlib
import time
from datetime import datetime
from pathlib import Path
from tqdm import tqdm
import warnings

warnings.filterwarnings('ignore')

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import config
from program.step1_prepare_data import prepare_data
from program.step2_calculate_factors import calc_factors, daily_change
from program.step3_select_fund import load_from_hdf, calculate_capital_growth, optimize_fund_data_index, build_slim_fund_data
from program.step4_simulate_performance import evaluate_strategy_detailed
from program.utils.cache_kit import (
    is_hdf_cache_stale,
    write_hdf_cache_meta,
    compute_config_fingerprint,
    invalidate_hdf_cache,
)

try:
    import optuna
    from optuna.samplers import TPESampler
    optuna.logging.set_verbosity(optuna.logging.WARNING)
except ImportError:
    print("缺少 optuna 库，请先安装: pip install optuna")
    sys.exit(1)

# ====================================================================================================
# 日志配置
# ====================================================================================================

logger = logging.getLogger('fund_rotation.bayesian')
if not logger.handlers:
    _handler = logging.StreamHandler()
    _handler.setFormatter(logging.Formatter('[%(levelname)s] %(message)s'))
    logger.addHandler(_handler)
logger.setLevel(logging.INFO)


class _RestartStudy(Exception):
    """内部信号异常：用户选择删除旧库重新开始"""
    pass


class BayesianProgress:
    """线程安全的进度追踪器，供 UI 轮询读取。

    由 Optuna callback 在每个 trial 完成后更新，UI 通过 get_progress() 读取。
    """
    def __init__(self):
        import threading
        self._lock = threading.Lock()
        self._current = 0
        self._total = 0
        self._best_value = None

    def update(self, current: int, total: int, best_value: float = None):
        with self._lock:
            self._current = current
            self._total = total
            if best_value is not None:
                self._best_value = best_value

    def get(self) -> tuple[int, int, float | None]:
        """返回 (current, total, best_value)。"""
        with self._lock:
            return (self._current, self._total, self._best_value)


_progress = BayesianProgress()


def get_progress() -> tuple[int, int, float | None]:
    """供 UI 轮询读取进度。"""
    return _progress.get()


# 控制事件（由 UI 通过 set_control_events 注入）
# 模块级声明，确保 _objective 在 set_control_events 未调用前引用也不报 NameError
_stop_event = None
_pause_event = None


def _should_stop() -> bool:
    """优化循环调用，判断是否收到停止信号。"""
    return _stop_event is not None and _stop_event.is_set()


def _should_pause() -> bool:
    """判断是否处于暂停状态（pause_event 存在且未 set 表示暂停）。"""
    return _pause_event is not None and not _pause_event.is_set()


def _wait_while_paused(study=None) -> bool:
    """暂停时阻塞等待；收到停止信号则触发 study.stop() 并返回 True。"""
    while _should_pause():
        if _should_stop():
            if study is not None:
                study.stop()
            return True
        time.sleep(0.3)
    return _should_stop()


def set_control_events(stop_event=None, pause_event=None):
    """由 UI 设置停止/暂停事件，用于控制优化循环。"""
    global _stop_event, _pause_event
    _stop_event = stop_event
    _pause_event = pause_event


def _close_study_storage(study):
    """关闭 study 持有的 RDB 连接，释放 SQLite 文件锁（Windows 删除 db 文件前必需）

    load_study() 创建的 RDBStorage 通过 SQLAlchemy 持有打开的 SQLite 连接，
    若不显式关闭，Windows 上 os.remove() 会抛 PermissionError [WinError 32]。

    Optuna 存储结构:
    study._storage → _CachedStorage
    study._storage._backend → RDBStorage
    study._storage._backend.engine → SQLAlchemy Engine
    engine.dispose() → 关闭所有连接，释放文件锁
    """
    try:
        storage = getattr(study, '_storage', None)
        if storage is not None:
            backend = getattr(storage, '_backend', None)
            if backend is not None:
                engine = getattr(backend, 'engine', None)
                if engine is not None:
                    dispose = getattr(engine, 'dispose', None)
                    if callable(dispose):
                        dispose()
                session_cls = getattr(backend, '_scoped_session', None)
                if session_cls is not None:
                    remove = getattr(session_cls, 'remove', None)
                    if callable(remove):
                        remove()
    except Exception:
        # P2-6: 原实现 except: pass 会静默吞掉异常，导致删除 db 文件失败时
        # 无法定位原因（以为是 PermissionError，实际可能是 storage 结构变化）。
        # 改为记录完整堆栈，便于排查。
        logger.exception("关闭 study storage 失败（可能影响后续删除 db 文件）")
    import gc
    gc.collect()


def _safe_remove_db(db_path, max_retries=3, delay=0.5):
    """安全删除 SQLite DB 文件，处理 Windows 文件锁。

    Windows 上 SQLite 文件锁可能在 _close_study_storage 后仍残留（GC 延迟、
    SQLAlchemy 连接池未完全释放）。此函数在删除失败时重试，每次重试前
    强制 gc.collect() 并等待。

    m18 修复: 同时删除 SQLite sidecar 文件（.db-wal / .db-shm），
    否则残留的 WAL/SHM 文件会导致下次加载 study 时状态不一致。

    Parameters:
        db_path: DB 文件路径
        max_retries: 最大重试次数
        delay: 重试间隔（秒）

    Raises:
        PermissionError: 所有重试均失败后抛出原始异常
    """
    import gc
    import time as _time

    if not os.path.exists(db_path):
        # m18 修复: 即使主文件不存在，也清理可能残留的 sidecar 文件
        for suffix in ('-wal', '-shm'):
            sidecar = db_path + suffix
            if os.path.exists(sidecar):
                try:
                    os.remove(sidecar)
                except PermissionError:
                    pass
        return

    # m18 修复: 收集主文件和 sidecar 文件路径
    targets = [db_path]
    for suffix in ('-wal', '-shm'):
        sidecar = db_path + suffix
        if os.path.exists(sidecar):
            targets.append(sidecar)

    last_err = None
    for attempt in range(max_retries):
        remaining = []
        for target in targets:
            try:
                os.remove(target)
            except PermissionError as e:
                last_err = e
                remaining.append(target)
            except FileNotFoundError:
                pass  # 已删除，忽略

        if not remaining:
            return  # 全部删除成功

        # 部分文件仍被锁，重试
        targets = remaining
        logger.debug(
            f"删除 {db_path} 失败（尝试 {attempt + 1}/{max_retries}）: {last_err}"
        )
        # 强制 GC 释放残留 SQLite 连接，然后等待文件锁释放
        gc.collect()
        _time.sleep(delay)

    # 所有重试均失败
    logger.error(
        f"删除 {db_path} 失败，已重试 {max_retries} 次。"
        f"可能仍有进程持有文件锁。"
    )
    raise last_err


def _scan_resume_candidates(output_dir, study_name='fund_rotation_bayesian'):
    """
    扫描指定 output_dir 下所有可用的 Optuna study 断点续传候选。

    用途：tool4 启动时调用，让用户选择是否使用历史缓存参数继续迭代。
    行为：枚举 output_dir 下所有 .db 文件，对每个文件尝试 optuna.load_study，
    返回带元信息的候选列表，按修改时间倒序（最新的在前）。

    Parameters:
        output_dir (str): tool4 的输出目录（包含 bayesian_study.db）
        study_name (str): Optuna study 名（默认 fund_rotation_bayesian）

    Returns:
        list[dict]: 候选列表，每项含
            - db_path: 完整路径
            - study_name: study 名
            - completed: 已完成 trial 数
            - failed: 失败 trial 数
            - best_value: 最优值（None 表示无完成 trial）
            - mtime: 文件修改时间戳
            - mtime_str: 可读时间字符串
            - size_kb: 文件大小 KB
    """
    import glob
    import time as _time

    candidates = []
    if not os.path.isdir(output_dir):
        return candidates

    # 扫描 .db 文件（含 bayesian_study.db 和任何其他 optuna 库）
    for db_path in glob.glob(os.path.join(output_dir, '*.db')):
        study = None
        try:
            storage = f'sqlite:///{db_path}'
            study = optuna.load_study(study_name=study_name, storage=storage)
            completed = sum(1 for t in study.trials
                            if t.state == optuna.trial.TrialState.COMPLETE)
            failed = sum(1 for t in study.trials
                         if t.state == optuna.trial.TrialState.FAIL)
            best_value = None
            try:
                if completed > 0:
                    best_value = float(study.best_value)
            except Exception as e:
                # 修复 B4-3: 记录日志，best_value 获取失败时设为 None
                logger.debug(f"获取 study.best_value 失败（可能无完成 trial）: {e}")
                best_value = None

            mtime = os.path.getmtime(db_path)
            candidates.append({
                'db_path': db_path,
                'study_name': study_name,
                'completed': completed,
                'failed': failed,
                'best_value': best_value,
                'mtime': mtime,
                'mtime_str': _time.strftime('%Y-%m-%d %H:%M:%S', _time.localtime(mtime)),
                'size_kb': os.path.getsize(db_path) / 1024,
            })
        except Exception as e:
            logger.debug(f"扫描 {db_path} 失败：{e}")
            continue
        finally:
            # M4-5 修复: _close_study_storage 必须在 finally 中执行
            # 原 bug: _close_study_storage 在 try 块末尾，前面任何异常（如 best_value 获取）
            # 会跳过关闭，导致 SQLite 锁泄漏
            if study is not None:
                try:
                    _close_study_storage(study)
                except Exception:
                    pass

    # 按修改时间倒序（最新在前）
    candidates.sort(key=lambda x: x['mtime'], reverse=True)
    return candidates


def _format_candidate_info(candidate):
    """格式化候选条目为可读字符串（用于日志和 UI 列表展示）"""
    best_str = (f"{candidate['best_value']:.4f}"
                if candidate['best_value'] is not None else "N/A")
    return (f"{os.path.basename(candidate['db_path'])} | "
            f"已完成={candidate['completed']}, 失败={candidate['failed']}, "
            f"最优={best_str}, 修改时间={candidate['mtime_str']}, "
            f"大小={candidate['size_kb']:.1f}KB")


# ====================================================================================================
# 优化参数配置
# ====================================================================================================

PROGRAM_NAME = 'bayesian_test'
OUTPUT_DIR = f'data\\参数调优结果\\{PROGRAM_NAME}'
os.makedirs(OUTPUT_DIR, exist_ok=True)

N_TRIALS = 151  # 贝叶斯优化迭代次数，次数越多搜索越充分但耗时越长
# P2-2: 并行 trial 数量。_objective 已改为纯内存数据流（self.fund_data 只读共享，
# build_slim_fund_data 列切片返回副本，calculate_capital_growth 不修改入参 fund_data，
# skip_chart=True 规避 matplotlib 非线程安全），故 n_jobs>1 不会引发 HDF 并发读写或
# pyplot 状态机冲突。但 Python GIL 限制下 CPU 密集型任务并行收益有限（主要来自
# pandas/numpy 释放 GIL 的 C 扩展部分），建议先试 n_jobs=2~4 观察加速比。
N_JOBS = 1
# ====================================================================================================
# 搜索空间配置
# 开启的参数会参与联合优化，关闭的参数使用 config.py 中的默认值
# ====================================================================================================

SEARCH_SPACE = {
    'holding_period': {
        'enable': True,
        'type': 'int',
        'low': 10,
        'high': 31,
        'step': 1,
    },
    'max_holding_count': {
        'enable': True,
        'type': 'int',
        'low': 2,
        'high': 5,
        'step': 1,
    },
    'offset': {
        'enable': True,
        'type': 'int',
        'low': 0,
        'high': 30,
        'step': 1,
    },
    'reallocate_funds': {
        'enable': False,
        'type': 'categorical',
        'choices': [True, False],
    },
    'keep_holding_on_empty': {
        'enable': False,
        'type': 'categorical',
        'choices': [True, False],
    },
}


# ====================================================================================================
# 筛选因子搜索空间
# 格式: {因子名称: param_range}
# enable 默认 False，ascending_choices 和 weight_range 使用默认值
# enable=True 时覆盖 config.py 中同名因子，特殊情况可单独设置
# ====================================================================================================

# 筛选因子默认配置
DEFAULT_SF_ENABLE = False  # 默认启用筛选因子
DEFAULT_SF_ASCENDING_CHOICES = [False, True]  # 默认排序方向选项：False=降序(值越大越好)，True=升序(值越小越好)
DEFAULT_SF_WEIGHT_RANGE = (0.1, 1.0, 0.1)  # 默认权重范围：最小值0.1，最大值1.0，步长0.1
# 筛选因子组合数量范围：(最小, 最大)
# (1, 1) = 只尝试单因子组合
# (1, 2) = 尝试单因子和双因子组合
# (1, 3) = 尝试单因子、双因子和三因子组合
# 注意：组合数随因子数量指数增长，3因子组合在90个因子时有 C(90,3)=117480 种
SF_COMBINATION_COUNT_RANGE = (2, 2)

# 前置过滤因子组合数量范围：(最小, 最大)
# 与筛选因子组合范围语义相同，限制前置过滤角色的因子数量
PF_COMBINATION_COUNT_RANGE = (1, 1)

# 后置过滤因子组合数量范围：(最小, 最大)
# 与筛选因子组合范围语义相同，限制后置过滤角色的因子数量
POSTF_COMBINATION_COUNT_RANGE = (1, 1)

# 因子模式：'overlap'（重叠）或 'replace'（覆盖）
# 'overlap': 保留原 config 中的因子，tool4 生成的因子与原因子重叠使用
# 'replace': 用 tool4 生成的因子替换原 config 中同名因子（默认行为）
SF_MODE = 'replace'          # 筛选因子模式
PF_MODE = 'replace'          # 前置过滤因子模式
POSTF_MODE = 'replace'       # 后置过滤因子模式

# 因子组合数硬上限（B6-1: 抽常量，原为魔法数字 120）
# 当 _build_{sf,pf,postf}_combinations 生成的组合数达到此值时，
# 随机采样至该数量以保证覆盖均匀（固定种子 42 保证可复现）。
MAX_FACTOR_COMBINATIONS = 120

_SF_COMBINATIONS = None  # 缓存筛选因子组合，避免重复计算


def _validate_param_range(param_range, factor_name, factor_type='sf'):
    """验证 param_range 参数范围合法性（修复 B5-3）。

    Parameters:
        param_range: 参数范围 tuple/list，格式 (low, high[, step])
        factor_name: 因子名（用于错误信息）
        factor_type: 因子类型（用于错误信息）

    Raises:
        ValueError: param_range 长度 < 2 或 low >= high
    """
    if not hasattr(param_range, '__len__') or len(param_range) < 2:
        raise ValueError(
            f"{factor_type} 因子 {factor_name} 的 param_range 长度不足（至少需 (low, high)），"
            f"实际为 {param_range}"
        )
    low, high = param_range[0], param_range[1]
    if low >= high:
        raise ValueError(
            f"{factor_type} 因子 {factor_name} 的 param_range 下界 >= 上界：({low}, {high})，"
            f"必须 low < high"
        )


def _is_sf_enabled(space):
    if isinstance(space, tuple):
        return True
    return space.get('enable', DEFAULT_SF_ENABLE)


def _get_sf_factor_infos():
    infos = []
    for factor_name, space in SCREENING_FACTOR_SPACE.items():
        if isinstance(space, tuple):
            param_range = space
            ascending_choices = DEFAULT_SF_ASCENDING_CHOICES
            weight_range = DEFAULT_SF_WEIGHT_RANGE
        elif space.get('enable', DEFAULT_SF_ENABLE):
            param_range = space.get('param_range', (10, 40))
            ascending_choices = space.get('ascending_choices', DEFAULT_SF_ASCENDING_CHOICES)
            weight_range = space.get('weight_range', DEFAULT_SF_WEIGHT_RANGE)
        else:
            continue
        # 修复 B5-3: 验证 param_range 合法性
        _validate_param_range(param_range, factor_name, 'sf')
        infos.append((factor_name, param_range, ascending_choices, weight_range))
    return infos


def _build_sf_combinations():
    """
    构建筛选因子组合列表

    根据 SF_COMBINATION_COUNT_RANGE 生成从 min_count 到 max_count 的所有因子组合。
    例如 SF_COMBINATION_COUNT_RANGE = (1, 3) 会生成：
      - 所有单因子组合
      - 所有双因子组合
      - 所有三因子组合

    组合总数上限为 MAX_FACTOR_COMBINATIONS（当前为 120），超过时随机采样并打印警告。
    """
    global _SF_COMBINATIONS
    if _SF_COMBINATIONS is not None:
        return _SF_COMBINATIONS

    from itertools import combinations as itertools_combinations

    infos = _get_sf_factor_infos()
    min_count, max_count = SF_COMBINATION_COUNT_RANGE
    combos = []

    for k in range(min_count, max_count + 1):
        if k == 1:
            # 单因子：直接枚举
            for info in infos:
                combos.append((info,))
        else:
            # 多因子：使用 itertools.combinations
            for combo in itertools_combinations(infos, k):
                combos.append(combo)

        if len(combos) >= MAX_FACTOR_COMBINATIONS:
            logger.warning(
                f"筛选因子组合数已达 {len(combos)} 上限，"
                f"随机采样至 {MAX_FACTOR_COMBINATIONS}（当前 k={k}）"
            )
            # P2-7: 原实现 combos[:120] 只取前 120 个，多因子组合时前 120 个
            # 集中在字典序靠前的因子上，覆盖严重不均。改为随机采样保证均匀覆盖。
            # 用固定种子保证同一配置下采样结果一致（可复现 + 不破坏断点续传一致性）。
            rng = np.random.default_rng(42)
            indices = rng.choice(len(combos), size=MAX_FACTOR_COMBINATIONS, replace=False)
            combos = [combos[i] for i in sorted(indices)]
            break

    logger.info(
        f"筛选因子组合: {len(infos)} 个启用因子, "
        f"组合数量范围 {SF_COMBINATION_COUNT_RANGE}, "
        f"共 {len(combos)} 种组合"
    )

    _SF_COMBINATIONS = combos
    return combos


# ====================================================================================================
# 统一因子池模式辅助函数
# ====================================================================================================

def _is_unified_mode():
    """是否启用统一因子池模式"""
    return USE_UNIFIED_FACTOR_SPACE


def _get_unified_factor_infos(enabled_names):
    """
    获取统一因子池中指定角色启用的因子信息

    Parameters:
        enabled_names (list): 角色启用因子名列表（UNIFIED_SF_ENABLED / UNIFIED_PF_ENABLED / UNIFIED_POSTF_ENABLED）

    Returns:
        list: [(factor_name, param_range), ...]
    """
    if not _is_unified_mode():
        return []
    infos = []
    for factor_name in enabled_names:
        if factor_name not in UNIFIED_FACTOR_SPACE:
            logger.warning(f"统一因子池中未找到因子 {factor_name}（角色启用列表配置错误，已跳过）")
            continue
        param_range = UNIFIED_FACTOR_SPACE[factor_name]
        # 修复 B5-3: 验证 param_range 合法性
        _validate_param_range(param_range, factor_name, 'unified')
        infos.append((factor_name, param_range))
    return infos


def _build_unified_sf_combinations():
    """
    构建统一模式下筛选因子组合列表

    逻辑与 _build_sf_combinations 一致，但数据源来自 UNIFIED_SF_ENABLED + UNIFIED_FACTOR_SPACE。
    返回的 combo 元素结构与旧模式一致：(factor_name, param_range, ascending_choices, weight_range)

    若 UNIFIED_SF_ENABLE=False（筛选角色空间未启用搜索），返回空列表，
    表示筛选角色完全采用 config 配置，不参与搜索。
    """
    global _UNIFIED_SF_COMBINATIONS
    if _UNIFIED_SF_COMBINATIONS is not None:
        return _UNIFIED_SF_COMBINATIONS

    # 筛选角色空间未启用搜索：直接返回空列表
    if not UNIFIED_SF_ENABLE:
        logger.info("统一模式筛选角色空间未启用搜索（UNIFIED_SF_ENABLE=False），采用 config 配置")
        _UNIFIED_SF_COMBINATIONS = []
        return _UNIFIED_SF_COMBINATIONS

    from itertools import combinations as itertools_combinations

    infos = _get_unified_factor_infos(UNIFIED_SF_ENABLED)
    # 给每个因子补齐 ascending_choices 和 weight_range（与旧模式 infos 结构对齐）
    full_infos = [
        (name, pr, UNIFIED_SF_ASCENDING_CHOICES, UNIFIED_SF_WEIGHT_RANGE)
        for name, pr in infos
    ]

    min_count, max_count = SF_COMBINATION_COUNT_RANGE
    combos = []
    for k in range(min_count, max_count + 1):
        if k == 1:
            for info in full_infos:
                combos.append((info,))
        else:
            for combo in itertools_combinations(full_infos, k):
                combos.append(combo)
        if len(combos) >= MAX_FACTOR_COMBINATIONS:
            logger.warning(
                f"统一模式筛选因子组合数已达 {len(combos)} 上限，"
                f"随机采样至 {MAX_FACTOR_COMBINATIONS}（当前 k={k}）"
            )
            rng = np.random.default_rng(42)
            indices = rng.choice(len(combos), size=MAX_FACTOR_COMBINATIONS, replace=False)
            combos = [combos[i] for i in sorted(indices)]
            break

    logger.info(
        f"统一模式筛选因子组合: {len(full_infos)} 个启用因子, "
        f"组合数量范围 {SF_COMBINATION_COUNT_RANGE}, "
        f"共 {len(combos)} 种组合"
    )

    _UNIFIED_SF_COMBINATIONS = combos
    return combos


def _build_unified_pf_combinations():
    """
    构建统一模式下前置过滤因子组合列表

    逻辑与 _build_unified_sf_combinations 一致，但数据源来自 UNIFIED_PF_ENABLED + UNIFIED_FACTOR_SPACE，
    且使用 PF_COMBINATION_COUNT_RANGE 控制组合数量。

    返回的 combo 元素结构：(factor_name, param_range, rule_choices, keep_choices)

    若 UNIFIED_PF_ENABLE=False，返回空列表，表示前置过滤角色完全采用 config 配置。
    """
    global _UNIFIED_PF_COMBINATIONS
    if _UNIFIED_PF_COMBINATIONS is not None:
        return _UNIFIED_PF_COMBINATIONS

    if not UNIFIED_PF_ENABLE:
        logger.info("统一模式前置过滤角色空间未启用搜索（UNIFIED_PF_ENABLE=False），采用 config 配置")
        _UNIFIED_PF_COMBINATIONS = []
        return _UNIFIED_PF_COMBINATIONS

    from itertools import combinations as itertools_combinations

    infos = _get_unified_factor_infos(UNIFIED_PF_ENABLED)
    # 给每个因子补齐 rule_choices 和 keep_choices
    full_infos = [
        (name, pr, UNIFIED_PF_RULE_CHOICES, UNIFIED_PF_KEEP_CHOICES)
        for name, pr in infos
    ]

    min_count, max_count = PF_COMBINATION_COUNT_RANGE
    combos = []
    for k in range(min_count, max_count + 1):
        if k == 1:
            for info in full_infos:
                combos.append((info,))
        else:
            for combo in itertools_combinations(full_infos, k):
                combos.append(combo)
        if len(combos) >= MAX_FACTOR_COMBINATIONS:
            logger.warning(
                f"统一模式前置过滤因子组合数已达 {len(combos)} 上限，"
                f"随机采样至 {MAX_FACTOR_COMBINATIONS}（当前 k={k}）"
            )
            rng = np.random.default_rng(42)
            indices = rng.choice(len(combos), size=MAX_FACTOR_COMBINATIONS, replace=False)
            combos = [combos[i] for i in sorted(indices)]
            break

    logger.info(
        f"统一模式前置过滤因子组合: {len(full_infos)} 个启用因子, "
        f"组合数量范围 {PF_COMBINATION_COUNT_RANGE}, "
        f"共 {len(combos)} 种组合"
    )

    _UNIFIED_PF_COMBINATIONS = combos
    return combos


def _build_unified_postf_combinations():
    """
    构建统一模式下后置过滤因子组合列表

    逻辑与 _build_unified_pf_combinations 一致，但数据源来自 UNIFIED_POSTF_ENABLED + UNIFIED_FACTOR_SPACE，
    且使用 POSTF_COMBINATION_COUNT_RANGE 控制组合数量。

    返回的 combo 元素结构：(factor_name, param_range, rule_choices, keep_choices)

    若 UNIFIED_POSTF_ENABLE=False，返回空列表，表示后置过滤角色完全采用 config 配置。
    """
    global _UNIFIED_POSTF_COMBINATIONS
    if _UNIFIED_POSTF_COMBINATIONS is not None:
        return _UNIFIED_POSTF_COMBINATIONS

    if not UNIFIED_POSTF_ENABLE:
        logger.info("统一模式后置过滤角色空间未启用搜索（UNIFIED_POSTF_ENABLE=False），采用 config 配置")
        _UNIFIED_POSTF_COMBINATIONS = []
        return _UNIFIED_POSTF_COMBINATIONS

    from itertools import combinations as itertools_combinations

    infos = _get_unified_factor_infos(UNIFIED_POSTF_ENABLED)
    # 给每个因子补齐 rule_choices 和 keep_choices
    full_infos = [
        (name, pr, UNIFIED_POSTF_RULE_CHOICES, UNIFIED_POSTF_KEEP_CHOICES)
        for name, pr in infos
    ]

    min_count, max_count = POSTF_COMBINATION_COUNT_RANGE
    combos = []
    for k in range(min_count, max_count + 1):
        if k == 1:
            for info in full_infos:
                combos.append((info,))
        else:
            for combo in itertools_combinations(full_infos, k):
                combos.append(combo)
        if len(combos) >= MAX_FACTOR_COMBINATIONS:
            logger.warning(
                f"统一模式后置过滤因子组合数已达 {len(combos)} 上限，"
                f"随机采样至 {MAX_FACTOR_COMBINATIONS}（当前 k={k}）"
            )
            rng = np.random.default_rng(42)
            indices = rng.choice(len(combos), size=MAX_FACTOR_COMBINATIONS, replace=False)
            combos = [combos[i] for i in sorted(indices)]
            break

    logger.info(
        f"统一模式后置过滤因子组合: {len(full_infos)} 个启用因子, "
        f"组合数量范围 {POSTF_COMBINATION_COUNT_RANGE}, "
        f"共 {len(combos)} 种组合"
    )

    _UNIFIED_POSTF_COMBINATIONS = combos
    return combos


def _build_cache_fingerprint_config():
    """
    构建缓存指纹配置对象（统一模式/旧模式分支）

    修复历史遗漏：旧模式原指纹只含 SCREENING_FACTOR_SPACE，pre/post_filter 变更不触发缓存失效。
    现扩展为三空间。统一模式含 UNIFIED_FACTOR_SPACE + 三角色 ENABLED 列表 + 三角色 ENABLE 开关
    （enable 开关影响哪些因子会被预计算，必须纳入指纹）。
    mode 不影响预计算（只影响采样时是否保留 base 因子），不纳入指纹。
    """
    if _is_unified_mode():
        return {
            'unified_space': UNIFIED_FACTOR_SPACE,
            'sf_enabled': UNIFIED_SF_ENABLED,
            'pf_enabled': UNIFIED_PF_ENABLED,
            'postf_enabled': UNIFIED_POSTF_ENABLED,
            'sf_enable': UNIFIED_SF_ENABLE,
            'pf_enable': UNIFIED_PF_ENABLE,
            'postf_enable': UNIFIED_POSTF_ENABLE,
        }
    return {
        'screening': SCREENING_FACTOR_SPACE,
        'pre_filter': PRE_FILTER_SPACE,
        'post_filter': POST_FILTER_SPACE,
    }


def _build_expected_distributions():
    """
    构造当前配置下 _suggest_params 预期会生成的所有参数分布（P1-9）。

    用于断点续传时与旧 study 的 first_trial.distributions 对比，检测搜索空间是否变化。
    原实现只检查 sf_combo 的 choices 数量，无法发现以下变化导致的续传报错：
      - SEARCH_SPACE 中某参数 low/high/step/choices 变化
      - 启用/禁用因子导致参数键集合变化
      - 因子的 param_range / param_choices / rule_choices 等变化

    Returns:
        dict: {param_name: optuna.distributions.BaseDistribution}
    """
    from optuna.distributions import (
        IntDistribution, FloatDistribution, CategoricalDistribution,
    )

    dists = {}

    # 1. SEARCH_SPACE（holding_period / max_holding_count / offset / reallocate_funds / ...）
    for param_name, space in SEARCH_SPACE.items():
        if not space.get('enable', False):
            continue
        if space['type'] == 'int':
            dists[param_name] = IntDistribution(
                low=space['low'], high=space['high'], step=space.get('step', 1),
            )
        elif space['type'] == 'float':
            dists[param_name] = FloatDistribution(
                low=space['low'], high=space['high'], step=space.get('step', None),
            )
        elif space['type'] == 'categorical':
            dists[param_name] = CategoricalDistribution(choices=space['choices'])

    if _is_unified_mode():
        # === 统一因子池模式 ===
        # 2. 筛选因子组合 + 每个因子的 param/asc/weight（仅 UNIFIED_SF_ENABLE=True 时生成）
        if UNIFIED_SF_ENABLE:
            combos = _build_unified_sf_combinations()
            if combos:
                dists['sf_combo'] = CategoricalDistribution(
                    choices=[str(i) for i in range(len(combos))]
                )
            for factor_name in UNIFIED_SF_ENABLED:
                if factor_name not in UNIFIED_FACTOR_SPACE:
                    continue
                pr = UNIFIED_FACTOR_SPACE[factor_name]
                step = pr[2] if len(pr) > 2 else 1
                dists[f'sf_{factor_name}_param'] = IntDistribution(low=pr[0], high=pr[1], step=step)
                dists[f'sf_{factor_name}_asc'] = CategoricalDistribution(choices=UNIFIED_SF_ASCENDING_CHOICES)
                dists[f'sf_{factor_name}_weight'] = FloatDistribution(
                    low=UNIFIED_SF_WEIGHT_RANGE[0], high=UNIFIED_SF_WEIGHT_RANGE[1], step=0.1,
                )

        # 3. 前置过滤因子（仅 UNIFIED_PF_ENABLE=True 时生成）
        if UNIFIED_PF_ENABLE:
            pf_combos = _build_unified_pf_combinations()
            if pf_combos:
                dists['pf_combo'] = CategoricalDistribution(
                    choices=[str(i) for i in range(len(pf_combos))]
                )
            for factor_name in UNIFIED_PF_ENABLED:
                if factor_name not in UNIFIED_FACTOR_SPACE:
                    continue
                pr = UNIFIED_FACTOR_SPACE[factor_name]
                step = pr[2] if len(pr) > 2 else 1
                dists[f'pf_{factor_name}_param'] = IntDistribution(low=pr[0], high=pr[1], step=step)
                dists[f'pf_{factor_name}_rule'] = CategoricalDistribution(choices=UNIFIED_PF_RULE_CHOICES)
                dists[f'pf_{factor_name}_keep'] = CategoricalDistribution(choices=UNIFIED_PF_KEEP_CHOICES)

        # 4. 后置过滤因子（仅 UNIFIED_POSTF_ENABLE=True 时生成）
        if UNIFIED_POSTF_ENABLE:
            postf_combos = _build_unified_postf_combinations()
            if postf_combos:
                dists['postf_combo'] = CategoricalDistribution(
                    choices=[str(i) for i in range(len(postf_combos))]
                )
            for factor_name in UNIFIED_POSTF_ENABLED:
                if factor_name not in UNIFIED_FACTOR_SPACE:
                    continue
                pr = UNIFIED_FACTOR_SPACE[factor_name]
                step = pr[2] if len(pr) > 2 else 1
                dists[f'postf_{factor_name}_param'] = IntDistribution(low=pr[0], high=pr[1], step=step)
                dists[f'postf_{factor_name}_rule'] = CategoricalDistribution(choices=UNIFIED_POSTF_RULE_CHOICES)
                dists[f'postf_{factor_name}_keep'] = CategoricalDistribution(choices=UNIFIED_POSTF_KEEP_CHOICES)

        return dists

    # === 旧模式（三独立空间） ===
    # 2. 筛选因子组合 + 每个因子的 param/asc/weight
    combos = _build_sf_combinations()
    if combos:
        dists['sf_combo'] = CategoricalDistribution(
            choices=[str(i) for i in range(len(combos))]
        )
    # 注意：sf_{name}_param/asc/weight 是否被采样取决于 sf_combo 选中的组合，
    # 不同组合中的因子不同。这里按所有启用因子生成预期分布，
    # 若旧 study 中某因子从未被采样过（不在 first_trial.distributions 中），会在键集合对比时被发现。
    for factor_name, space in SCREENING_FACTOR_SPACE.items():
        if not _is_sf_enabled(space):
            continue
        if isinstance(space, tuple):
            param_range = space
            ascending_choices = DEFAULT_SF_ASCENDING_CHOICES
            weight_range = DEFAULT_SF_WEIGHT_RANGE
        else:
            param_range = space.get('param_range', (10, 40))
            ascending_choices = space.get('ascending_choices', DEFAULT_SF_ASCENDING_CHOICES)
            weight_range = space.get('weight_range', DEFAULT_SF_WEIGHT_RANGE)
        step = param_range[2] if len(param_range) > 2 else 1
        dists[f'sf_{factor_name}_param'] = IntDistribution(
            low=param_range[0], high=param_range[1], step=step,
        )
        dists[f'sf_{factor_name}_asc'] = CategoricalDistribution(choices=ascending_choices)
        dists[f'sf_{factor_name}_weight'] = FloatDistribution(
            low=weight_range[0], high=weight_range[1], step=0.1,
        )

    # 3. 前置过滤因子
    for factor_name, space in PRE_FILTER_SPACE.items():
        if not space.get('enable', False):
            continue
        dists[f'pf_{factor_name}_param'] = CategoricalDistribution(choices=space['param_choices'])
        dists[f'pf_{factor_name}_rule'] = CategoricalDistribution(choices=space['rule_choices'])
        dists[f'pf_{factor_name}_keep'] = CategoricalDistribution(choices=space['keep_condition_choices'])

    # 4. 后置过滤因子
    for factor_name, space in POST_FILTER_SPACE.items():
        if not space.get('enable', False):
            continue
        dists[f'postf_{factor_name}_param'] = CategoricalDistribution(choices=space['param_choices'])
        dists[f'postf_{factor_name}_rule'] = CategoricalDistribution(choices=space['rule_choices'])
        dists[f'postf_{factor_name}_keep'] = CategoricalDistribution(choices=space['keep_condition_choices'])

    return dists


def _check_search_space_consistency(old_distributions):
    """
    对比旧 study 的参数分布与当前预期分布（P1-9）。

    Parameters:
        old_distributions (dict): first_trial.distributions

    Returns:
        tuple: (is_consistent, detail_str)
            - is_consistent (bool): True 表示一致
            - detail_str (str): 不一致时的详细描述（用于日志）
    """
    expected = _build_expected_distributions()
    old_keys = set(old_distributions.keys())
    expected_keys = set(expected.keys())

    missing = expected_keys - old_keys   # 当前有但旧 study 没有
    extra = old_keys - expected_keys     # 旧 study 有但当前没有
    mismatched = []
    for k in expected_keys & old_keys:
        # 跳过 offset 的具体范围对比：offset 的 high = min(space['high'], holding_period 采样值)，
        # 依赖第一个 trial 的 holding_period 实际采样结果，不同 trial 间可能不同，对比会产生误报
        if k == 'offset':
            continue
        try:
            if old_distributions[k] != expected[k]:
                mismatched.append(k)
        except Exception:
            mismatched.append(k)

    if not missing and not extra and not mismatched:
        return True, ''

    parts = []
    if missing:
        parts.append(f"新增参数键: {sorted(missing)}")
    if extra:
        parts.append(f"已移除参数键: {sorted(extra)}")
    if mismatched:
        parts.append(f"分布范围变化: {sorted(mismatched)}")
    return False, '；'.join(parts)

SCREENING_FACTOR_SPACE = {
    # === 趋势/动量类 ===
    # 'ER': (5, 50, 5),
    # 'PctChange': (5, 60, 5),
    # 'PctChangeMax': (5, 60, 5),
    # 'MaSlope': (10, 60, 5),
    # 'MACDDif': (5, 40, 5),
    # 'AO': (5, 30, 5),
    # 'Rsi': (5, 30, 5),
    # 'Cmo': (10, 30, 5),
    # 'Ichimoku': (20, 60, 5),
    # 'TMV': (10, 40, 5),
    # 'Trend_score': (10, 60, 5),
    # 'Trend_score2': (10, 60, 5),
    # 'Ema7Slope': (5, 30, 5),
    # '9_SharpeMomentum': (5, 30, 5),
    # 'GainLossRatio': (5, 30, 5),
    # 'Alpha101': (10, 40, 5),
    # 'BOP': (10, 30, 5),
    # 'MarketVolumeGrowth': (5, 30, 5),
    # 'SVWapBias': (10, 40, 5),
    # 'VWapBias_Optimized': (10, 40, 5),
    # 'roc': (5, 30, 5),
    # '多头止盈': (5, 30, 5),

    # # === 超买超卖类 ===
    # 'KdjJ': (5, 30, 5),
    # 'Cci': (10, 40, 5),
    # 'Cci_EMA': (10, 40, 5),
    # 'CciBiasDiff': (10, 40, 5),
    # 'CciBiasRatio': (10, 40, 5),
    # 'Z-CCI_EMA': (10, 40, 5),
    # 'BearishComposite': (10, 40, 5),
    # 'BearishCompositeSingle': (10, 40, 5),
    # 'Dmom': (10, 40, 5),
    # 'Hdd': (10, 40, 5),
    # 'Kdj': (5, 30, 5),

    # # === 趋势强度/波动类 ===
    # 'ADX': (10, 40, 5),
    # 'AdxPlus': (10, 40, 5),
    # 'AdxVolWaves': (10, 40, 5),
    # 'ATR': (10, 40, 5),
    # 'AtrCloseRatio': (10, 40, 5),
    # 'NATR_Pct': (10, 40, 5),
    # 'Boll': (10, 40, 5),
    # 'Bolling_v1': (10, 40, 5),
    # 'BOLL_Width': (10, 40, 5),
    # 'Bias': (10, 40, 5),
    # 'BiasSma': (10, 40, 5),

    # # === 成交量/流动性类 ===
    # 'Amv': (10, 40, 5),
    # 'QuoteVolumeMeanQ': (10, 40, 5),
    # 'VolumeUP': (10, 40, 5),
    # 'Volume_RS': (10, 40, 5),
    # 'UpRatio': (10, 40, 5),
    # 'UpTimeRatio': (10, 40, 5),
    # 'UpVolRatio': (10, 40, 5),
    # 'TurnoverRate': (10, 40, 5),
    # 'BreakoutPct': (10, 40, 5),

    # # === 辅助/复合类 ===
    # 'MAAMT': (10, 60, 5),
    # 'MA_Alignment': (10, 60, 5),
    # 'NatGator': (10, 40, 5),
    # 'PctMax': (10, 40, 5),
    # 'PSY': (10, 40, 5),
    # 'Rejection_Max': (5, 30, 5),
    # 'VAB_Peak': (5, 30, 5),
    # 'MaxDrawdown': (10, 40, 5),
    # 'Drawdown': (10, 40, 5),
    # 'ResidualVolatility': (10, 40, 5),

    # === Alpha101 系列 (Alphalens 因子) ===
    # 修复 H-8: 统一为 dict 格式，避免 tuple/dict 类型混淆导致一致性检查误报
   'Alpha_001': {'param_range': (10, 61, 10), 'enable': True},
    'Alpha_002': {'param_range': (10, 61, 10), 'enable': True},
    'Alpha_003': {'param_range': (10, 61, 10), 'enable': True},
    'Alpha_004': {'param_range': (10, 61, 10), 'enable': True},
    'Alpha_005': {'param_range': (10, 61, 10), 'enable': True},
    'Alpha_006': {'param_range': (10, 61, 10), 'enable': True},
    'Alpha_007': {'param_range': (10, 61, 10), 'enable': True},
    # 'Alpha_008': (10, 61, 10),
    # 'Alpha_009': (10, 61, 10),
    # 'Alpha_010': (10, 61, 10),
    # 'Alpha_011': (10, 61, 10),
    # 'Alpha_012': (10, 61, 10),
    # 'Alpha_013': (10, 61, 10),
    # 'Alpha_014': (10, 61, 10),
    # 'Alpha_015': (10, 61, 10),
    # 'Alpha_016': (10, 61, 10),
    # 'Alpha_017': (10, 61, 10),
    # 'Alpha_018': (10, 61, 10),
    # 'Alpha_019': (10, 61, 10),
    # 'Alpha_020': (10, 61, 10),
    # 'Alpha_021': (10, 61, 10),
    # 'Alpha_023': (10, 61, 10),
    # 'Alpha_024': (10, 61, 10),
    # 'Alpha_025': (10, 61, 10),
    # 'Alpha_026': (10, 61, 10),
    # 'Alpha_027': (10, 61, 10),
    # 'Alpha_028': (10, 61, 10),
    # 'Alpha_029': (10, 61, 10),
    # 'Alpha_030': (10, 61, 10),
    # 'Alpha_031': (10, 61, 10),
    # 'Alpha_032': (10, 61, 10),
    # 'Alpha_033': (10, 61, 10),
    # 'Alpha_034': (10, 61, 10),
    # 'Alpha_035': (10, 61, 10),
    # 'Alpha_036': (10, 61, 10),
    # 'Alpha_037': (10, 61, 10),
    # 'Alpha_038': (10, 61, 10),
    # 'Alpha_039': (10, 61, 10),
    # 'Alpha_040': (10, 61, 10),
    # 'Alpha_041': (10, 61, 10),
    # 'Alpha_043': (10, 61, 10),
    # 'Alpha_044': (10, 61, 10),
    # 'Alpha_045': (10, 61, 10),
    # 'Alpha_046': (10, 61, 10),
    # 'Alpha_047': (10, 61, 10),
    # 'Alpha_048': (10, 61, 10),
    # 'Alpha_049': (10, 61, 10),
    # 'Alpha_050': (10, 61, 10),
    # 'Alpha_051': (10, 61, 10),
    # 'Alpha_052': (10, 61, 10),
    # 'Alpha_053': (10, 61, 10),
    # 'Alpha_054': (10, 61, 10),
    # 'Alpha_055': (10, 61, 10),
    # 'Alpha_056': (10, 61, 10),
    # 'Alpha_057': (10, 61, 10),
    # 'Alpha_058': (10, 61, 10),
    # 'Alpha_059': (10, 61, 10),
    # 'Alpha_060': (10, 61, 10),
    # 'Alpha_061': (10, 61, 10),
    # 'Alpha_062': (10, 61, 10),
    # 'Alpha_063': (10, 61, 10),
    # 'Alpha_064': (10, 61, 10),
    # 'Alpha_065': (10, 61, 10),
    # 'Alpha_066': (10, 61, 10),
    # 'Alpha_067': (10, 61, 10),
    # 'Alpha_068': (10, 61, 10),
    # 'Alpha_069': (10, 61, 10),
    # 'Alpha_070': (10, 61, 10),
    # 'Alpha_071': (10, 61, 10),
    # 'Alpha_072': (10, 61, 10),
    # 'Alpha_073': (10, 61, 10),
    # 'Alpha_074': (10, 61, 10),
    # 'Alpha_075': (10, 61, 10),
    # 'Alpha_076': (10, 61, 10),
    # 'Alpha_077': (10, 61, 10),
    # 'Alpha_078': (10, 61, 10),
    # 'Alpha_079': (10, 61, 10),
    # 'Alpha_080': (10, 61, 10),
    # 'Alpha_081': (10, 61, 10),
    # 'Alpha_082': (10, 61, 10),
    # 'Alpha_084': (10, 61, 10),
    # 'Alpha_085': (10, 61, 10),
    # 'Alpha_086': (10, 61, 10),
    # 'Alpha_087': (10, 61, 10),
    # 'Alpha_088': (10, 61, 10),
    # 'Alpha_089': (10, 61, 10),
    # 'Alpha_090': (10, 61, 10),
    # 'Alpha_091': (10, 61, 10),
    # 'Alpha_092': (10, 61, 10),
    # 'Alpha_093': (10, 61, 10),
    # 'Alpha_094': (10, 61, 10),
    # 'Alpha_095': (10, 61, 10),
    # 'Alpha_096': (10, 61, 10),
    # 'Alpha_097': (10, 61, 10),
    # 'Alpha_098': (10, 61, 10),
    # 'Alpha_099': (10, 61, 10),
    # 'Alpha_100': (10, 61, 10),
}

# ====================================================================================================
# 前置过滤因子搜索空间
# 格式: {因子名称: {参数列表, 规则选项, keep_condition选项}}
# enable=True 时覆盖 config.py 中同名因子，enable=False 时跳过
# ====================================================================================================

# ====================================================================================================
# 前置过滤因子搜索空间
# 格式: {因子名称: {参数列表, 规则选项, keep_condition选项}}
# enable=True 时覆盖 config.py 中同名因子，enable=False 时跳过
# ====================================================================================================

PRE_FILTER_SPACE = {
    # # === 风险过滤类 ===
    # 'MaxDrawdown': {
    #     'enable': False,
    #     'param_choices': [10, 20, 30],
    #     'rule_choices': ['pct:<30', 'pct:<50', 'pct:<70', 'pct:<80'],
    #     'keep_condition_choices': [False],
    # },
    # 'Drawdown': {
    #     'enable': False,
    #     'param_choices': [10, 20, 30],
    #     'rule_choices': ['pct:<30', 'pct:<50', 'pct:<70', 'pct:<80'],
    #     'keep_condition_choices': [False],
    # },
    # 'ResidualVolatility': {
    #     'enable': False,
    #     'param_choices': [10, 20, 30],
    #     'rule_choices': ['pct:<30', 'pct:<50', 'pct:<70', 'pct:<80'],
    #     'keep_condition_choices': [False],
    # },
    # 'NATR_Pct': {
    #     'enable': False,
    #     'param_choices': [10, 20, 30],
    #     'rule_choices': ['pct:<30', 'pct:<50', 'pct:<70', 'pct:<80'],
    #     'keep_condition_choices': [False],
    # },
    # 'AtrCloseRatio': {
    #     'enable': False,
    #     'param_choices': [10, 20, 30],
    #     'rule_choices': ['pct:<30', 'pct:<50', 'pct:<70', 'pct:<80'],
    #     'keep_condition_choices': [False],
    # },
    # 'Rejection_Max': {
    #     'enable': False,
    #     'param_choices': [10, 20, 30],
    #     'rule_choices': ['val:==1', 'val:==0'],
    #     'keep_condition_choices': [False],
    # },

    # # === 空头信号过滤类 ===
    # 'BearishCompositeSingle': {
    #     'enable': False,
    #     'param_choices': [10, 20, 30],
    #     'rule_choices': ['pct:<30', 'pct:<50', 'pct:<70'],
    #     'keep_condition_choices': [False],
    # },
    # 'BearishComposite': {
    #     'enable': False,
    #     'param_choices': [10, 20, 30],
    #     'rule_choices': ['pct:<30', 'pct:<50', 'pct:<70'],
    #     'keep_condition_choices': [False],
    # },

    # # === 狂热逃顶过滤 ===
    # 'VAB_Peak': {
    #     'enable': False,
    #     'param_choices': [10, 20, 30],
    #     'rule_choices': ['val:==1', 'val:==0'],
    #     'keep_condition_choices': [False],
    # },
}

# ====================================================================================================
# 后置过滤因子搜索空间
# ====================================================================================================

POST_FILTER_SPACE = {
    # # === 波动性过滤类 ===
    # 'CciBiasRatioStd': {
    #     'enable': False,
    #     'param_choices': [20, 30],
    #     'rule_choices': ['pct:>20 & <80'],
    #     'keep_condition_choices': [True],
    # },
    # 'ILLIQ': {
    #     'enable': False,
    #     'param_choices': [20, 30],
    #     'rule_choices': ['pct:<80'],
    #     'keep_condition_choices': [True],
    # },
    # 'TurnoverRate': {
    #     'enable': False,
    #     'param_choices': [20, 30],
    #     'rule_choices': ['pct:>20 & <80'],
    #     'keep_condition_choices': [True],
    # },
    # 'VAB_Peak': {
    #     'enable': False,
    #     'param_choices': [10, 20, 30],
    #     'rule_choices': ['val:==0'],
    #     'keep_condition_choices': [True],
    # },

    # # === 风险过滤类 ===
    # 'MaxDrawdown': {
    #     'enable': False,
    #     'param_choices': [10, 20, 30],
    #     'rule_choices': ['pct:<50', 'pct:<70', 'pct:<80'],
    #     'keep_condition_choices': [True],
    # },
    # 'Drawdown': {
    #     'enable': False,
    #     'param_choices': [10, 20, 30],
    #     'rule_choices': ['pct:<50', 'pct:<70', 'pct:<80'],
    #     'keep_condition_choices': [True],
    # },
    # 'ResidualVolatility': {
    #     'enable': False,
    #     'param_choices': [10, 20, 30],
    #     'rule_choices': ['pct:<50', 'pct:<70', 'pct:<80'],
    #     'keep_condition_choices': [True],
    # },
    # 'NATR_Pct': {
    #     'enable': False,
    #     'param_choices': [10, 20, 30],
    #     'rule_choices': ['pct:<50', 'pct:<70', 'pct:<80'],
    #     'keep_condition_choices': [True],
    # },
    # 'ATR': {
    #     'enable': False,
    #     'param_choices': [10, 20, 30],
    #     'rule_choices': ['pct:<50', 'pct:<70', 'pct:<80'],
    #     'keep_condition_choices': [True],
    # },
    # 'AtrCloseRatio': {
    #     'enable': False,
    #     'param_choices': [10, 20, 30],
    #     'rule_choices': ['pct:<50', 'pct:<70', 'pct:<80'],
    #     'keep_condition_choices': [True],
    # },

    # # === 空头信号过滤类 ===
    # 'BearishCompositeSingle': {
    #     'enable': False,
    #     'param_choices': [10, 20, 30],
    #     'rule_choices': ['pct:<50', 'pct:<70'],
    #     'keep_condition_choices': [True],
    # },
    # 'BearishComposite': {
    #     'enable': False,
    #     'param_choices': [10, 20, 30],
    #     'rule_choices': ['pct:<50', 'pct:<70'],
    #     'keep_condition_choices': [True],
    # },
    # 'Cci': {
    #     'enable': False,
    #     'param_choices': [10, 20, 30],
    #     'rule_choices': ['val:>-100', 'val:>0'],
    #     'keep_condition_choices': [True],
    # },
    # 'CciBiasDiff': {
    #     'enable': False,
    #     'param_choices': [10, 20, 30],
    #     'rule_choices': ['val:>0', 'pct:<70'],
    #     'keep_condition_choices': [True],
    # },
    # 'Rsi': {
    #     'enable': False,
    #     'param_choices': [10, 20, 30],
    #     'rule_choices': ['val:<70', 'val:<80'],
    #     'keep_condition_choices': [True],
    # },
    # 'KdjJ': {
    #     'enable': False,
    #     'param_choices': [10, 20, 30],
    #     'rule_choices': ['val:<80', 'val:<100'],
    #     'keep_condition_choices': [True],
    # },

    # # === 成交量/流动性类 ===
    # 'QuoteVolumeMeanQ': {
    #     'enable': False,
    #     'param_choices': [10, 20, 30],
    #     'rule_choices': ['pct:>20'],
    #     'keep_condition_choices': [True],
    # },
    # 'VolumeUP': {
    #     'enable': False,
    #     'param_choices': [10, 20, 30],
    #     'rule_choices': ['pct:>20'],
    #     'keep_condition_choices': [True],
    # },
    # 'UpRatio': {
    #     'enable': False,
    #     'param_choices': [10, 20, 30],
    #     'rule_choices': ['pct:>30', 'pct:>50'],
    #     'keep_condition_choices': [True],
    # },
    # 'Amv': {
    #     'enable': False,
    #     'param_choices': [10, 20, 30],
    #     'rule_choices': ['pct:>20', 'pct:>30'],
    #     'keep_condition_choices': [True],
    # },
}

# ====================================================================================================
# 统一因子池配置（可选）
# 开启后，筛选/前置过滤/后置过滤三角色从同一因子集合中选取，避免重复计算
# 通过 USE_UNIFIED_FACTOR_SPACE 开关切换；旧三空间配置保留作为备用
# ====================================================================================================

USE_UNIFIED_FACTOR_SPACE = False  # True=启用统一因子池；False=使用旧三独立空间

# 统一因子池：定义因子 + 连续参数范围一次，三角色通过 ENABLED 列表选用
# 格式: {因子名: (param_low, param_high, step)}
# 三角色共享同一参数范围，避免同一 (因子名, param) 被重复计算
UNIFIED_FACTOR_SPACE = {
    # 'ER': (5, 50, 5),
    # 'MaxDrawdown': (10, 40, 5),
    # 'NATR_Pct': (10, 40, 5),
}

# 三角色启用的因子名列表（从 UNIFIED_FACTOR_SPACE 中选取）
# 同一因子可同时出现在多个角色列表中（如 MaxDrawdown 既作 pre_filter 又作 post_filter）
UNIFIED_SF_ENABLED = []     # 筛选因子启用列表
UNIFIED_PF_ENABLED = []     # 前置过滤因子启用列表
UNIFIED_POSTF_ENABLED = []  # 后置过滤因子启用列表

# 三角色空间启用开关（不启用时该角色完全采用 config 配置，不参与搜索）
# False = 该角色直接用 config.py 的因子配置，不从统一池采样
# True  = 该角色从统一池采样（按下方 MODE 决定与 config 的关系）
UNIFIED_SF_ENABLE = True    # 筛选角色空间启用搜索
UNIFIED_PF_ENABLE = False   # 前置过滤角色空间启用搜索
UNIFIED_POSTF_ENABLE = False  # 后置过滤角色空间启用搜索

# 三角色覆盖/合并模式
# 'replace': 覆盖 config 中同名因子（保留 config 中不同名的因子）
# 'overlap': 与 config 因子合并搜索（保留 config 全部因子 + 统一池采样的因子），即"取并集"
#
# 注意：当某角色 UNIFIED_*_ENABLE=False（未启用搜索）时，该角色直接使用 config.py
# 的原始因子配置，MODE 设置不生效。但取并集的效果仍然存在——config.py 中的因子
# 会被完整保留并参与回测，只是不会从统一池中额外采样新因子。
# 只有当 UNIFIED_*_ENABLE=True 时，overlap 才会在 config 因子的基础上追加统一池
# 采样的因子，形成真正的并集。
UNIFIED_SF_MODE = 'overlap'        # 筛选角色模式（默认取并集）
UNIFIED_PF_MODE = 'overlap'        # 前置过滤角色模式（默认取并集）
UNIFIED_POSTF_MODE = 'overlap'     # 后置过滤角色模式（默认取并集）

# 筛选因子的排序方向和权重范围（统一模式下所有筛选因子共享）
UNIFIED_SF_ASCENDING_CHOICES = [False, True]
UNIFIED_SF_WEIGHT_RANGE = (0.1, 1.0, 0.1)

# 前置过滤因子的过滤规则（保留独立配置，与后置过滤分离）
UNIFIED_PF_RULE_CHOICES = ['pct:<30', 'pct:<50', 'pct:<70', 'pct:<80']
UNIFIED_PF_KEEP_CHOICES = [True, False]

# 后置过滤因子的过滤规则（保留独立配置，与前置过滤分离）
UNIFIED_POSTF_RULE_CHOICES = ['pct:<50', 'pct:<70', 'pct:<80']
UNIFIED_POSTF_KEEP_CHOICES = [True, False]

_UNIFIED_SF_COMBINATIONS = None  # 统一模式下筛选因子组合缓存（与 _SF_COMBINATIONS 独立）
_UNIFIED_PF_COMBINATIONS = None  # 统一模式下前置过滤因子组合缓存
_UNIFIED_POSTF_COMBINATIONS = None  # 统一模式下后置过滤因子组合缓存

# ====================================================================================================
# 优化目标配置
# ====================================================================================================

OPTIMIZATION_TARGET = 'sharpe_ratio'
OPTIMIZATION_DIRECTION = 'maximize'


class BayesianOptimizer:
    """贝叶斯参数优化器"""

    def __init__(self, base_config):
        self.base_config = base_config
        self.fund_data = None
        self.trial_results = []
        self.study = None
        self._load_fund_data()

    def _load_fund_data(self):
        # 修复 P0-2: 与 tool2/tool3 对齐，先 prepare_data + calc_factors 重建主缓存，
        # 确保与当前 config.py 的因子配置一致，避免读到缺列的旧缓存。
        logger.info("验证并准备数据缓存（确保与当前 config 一致）...")
        prepare_data(self.base_config)
        calc_factors(self.base_config)

        fund_path = getattr(self.base_config, 'fund_path', 'data/fund-in-candle-csv')
        fund_data_file = os.path.join(fund_path, 'cache', 'fund_data_with_factors.h5')
        logger.info(f"正在加载基金数据: {fund_data_file}")
        self.fund_data = load_from_hdf(fund_data_file)
        # 修复 B5-2: 空基金数据短路，防止后续贝叶斯优化产生无意义结果
        if not self.fund_data:
            logger.error(f"加载基金数据为空: {fund_data_file}，无法继续贝叶斯优化")
            raise RuntimeError("基金数据为空，无法进行贝叶斯优化（load_from_hdf 返回 {}）")

        # 修复 B5-4: 校验日期单调递增（在 optimize_fund_data_index 排序前检查原始数据），
        # 防止反序数据隐式被排序后掩盖数据源问题
        for _symbol, _df in self.fund_data.items():
            if 'date' in _df.columns and len(_df) > 1:
                _dates = pd.to_datetime(_df['date'])
                if not _dates.is_monotonic_increasing:
                    raise ValueError(
                        f"基金 {_symbol} 的日期列非单调递增（可能存在反序数据），"
                        f"请检查数据源排序。首日期={_dates.iloc[0]}, 末日期={_dates.iloc[-1]}"
                    )

        # P1-1: 设置 DatetimeIndex，让回测调仓日过滤走 searchsorted 快路径（O(log n)）
        optimize_fund_data_index(self.fund_data)
        logger.info(f"成功加载 {len(self.fund_data)} 只基金的数据")

    def _precalculate_factors(self):
        """预计算搜索空间内所有可能的因子参数，避免回测时因子列缺失

        统一因子池模式（USE_UNIFIED_FACTOR_SPACE=True）：三角色从 UNIFIED_FACTOR_SPACE
        选取因子，按 (因子名, 参数集合) 去重计算，同一因子在多角色启用时只计算一次。

        旧模式：三独立空间各自动态遍历，但同样用 factor_params_map 自然去重。
        """
        is_unified = _is_unified_mode()
        logger.info("\n" + "=" * 80)
        logger.info("预计算搜索空间内的因子参数" + ("（统一因子池模式）" if is_unified else ""))
        logger.info("=" * 80)

        fund_path = getattr(self.base_config, 'fund_path', 'data/fund-in-candle-csv')
        temp_hdf_path = os.path.join(fund_path, 'cache', 'fund_data_with_factors_bayesian.h5')
        main_cache_path = os.path.join(fund_path, 'cache', 'fund_data_with_factors.h5')

        # 修复 P0-1 + 历史遗漏: 贝叶斯缓存新鲜度校验。
        # 旧指纹只含 SCREENING_FACTOR_SPACE，pre/post_filter 变更不触发失效；
        # 现扩展为三空间（旧模式）或 UNIFIED_FACTOR_SPACE + 三 ENABLED 列表（统一模式）。
        cache_fingerprint = compute_config_fingerprint(_build_cache_fingerprint_config())

        if not is_hdf_cache_stale(temp_hdf_path, main_cache_path, cache_fingerprint):
            logger.info(
                f"  发现有效贝叶斯缓存 ({os.path.getsize(temp_hdf_path) / 1024 / 1024:.1f} MB)，直接复用"
            )
            self.fund_data = load_from_hdf(temp_hdf_path)
            logger.info(f"  成功加载 {len(self.fund_data)} 只基金的预计算因子数据")

            # P1-1: 设置 DatetimeIndex（抽取为公共函数 optimize_fund_data_index），
            # 让 calculate_capital_growth 中的调仓日过滤能用 searchsorted (O(log n))
            optimize_fund_data_index(self.fund_data)
            logger.info(f"因子预计算完成（缓存复用），内存保留 {len(self.fund_data)} 只基金数据（已建立 date 索引）")
            return

        if os.path.exists(temp_hdf_path):
            logger.info("  贝叶斯缓存已过期（主缓存更新或搜索空间变更），将重新预计算")
            invalidate_hdf_cache(temp_hdf_path)
        else:
            logger.info("  未找到贝叶斯缓存，将从源数据重新预计算因子")

        # 构建去重后的 (factor_name -> set(params)) 计算映射
        # 同一因子名出现在多个空间/角色时，param 集合取并集，计算时只遍历一次
        factor_params_map = {}

        if is_unified:
            # 统一模式：仅对 UNIFIED_*_ENABLE=True 的角色收集因子（未启用角色采用 config 配置，无需预计算）
            # 同一因子名出现在多个角色时，param 集合取并集，计算时只遍历一次
            role_specs = []
            if UNIFIED_SF_ENABLE:
                role_specs.append(UNIFIED_SF_ENABLED)
            if UNIFIED_PF_ENABLE:
                role_specs.append(UNIFIED_PF_ENABLED)
            if UNIFIED_POSTF_ENABLE:
                role_specs.append(UNIFIED_POSTF_ENABLED)
            for role_enabled in role_specs:
                for factor_name in role_enabled:
                    if factor_name not in UNIFIED_FACTOR_SPACE:
                        logger.warning(f"  统一因子池中未找到因子 {factor_name}，已跳过")
                        continue
                    pr = UNIFIED_FACTOR_SPACE[factor_name]
                    if len(pr) == 2:
                        param_list = list(range(pr[0], pr[1] + 1))
                    else:
                        param_list = list(range(pr[0], pr[1] + 1, pr[2]))
                    factor_params_map.setdefault(factor_name, set()).update(param_list)
        else:
            # 旧模式：三空间独立收集，但用 factor_params_map 自然去重
            for factor_name, space in SCREENING_FACTOR_SPACE.items():
                if isinstance(space, tuple):
                    pr = space
                elif space.get('enable', DEFAULT_SF_ENABLE):
                    pr = space.get('param_range', (10, 40))
                else:
                    continue
                if len(pr) == 2:
                    param_list = list(range(pr[0], pr[1] + 1))
                else:
                    param_list = list(range(pr[0], pr[1] + 1, pr[2]))
                factor_params_map.setdefault(factor_name, set()).update(param_list)

            for factor_name, space in PRE_FILTER_SPACE.items():
                if space.get('enable', False):
                    factor_params_map.setdefault(factor_name, set()).update(space['param_choices'])

            for factor_name, space in POST_FILTER_SPACE.items():
                if space.get('enable', False):
                    factor_params_map.setdefault(factor_name, set()).update(space['param_choices'])

        if not factor_params_map:
            logger.info("没有需要预计算的因子")
            return

        # 确保 daily_change 列存在（与主流程 calc_factors 保持一致）
        for symbol, df in self.fund_data.items():
            if 'daily_change' not in df.columns:
                self.fund_data[symbol] = daily_change(df)

        # 按因子名逐个计算（同一因子的所有 param 一次性遍历，避免重复 import）
        for factor_name, param_set in factor_params_map.items():
            param_list = sorted(param_set)
            logger.info(f"  {factor_name}: 计算 {len(param_list)} 个参数 {param_list}")

            # 修复: 因子可能位于 factors/ 或 factors/Alpha_factors/ 子目录,
            # 兼容两种 import 路径, 避免在错误的路径上 continue
            signal_func = None
            candidate_paths = [f'factors.{factor_name}', f'factors.Alpha_factors.{factor_name}']
            for module_path in candidate_paths:
                try:
                    factor_module = importlib.import_module(module_path)
                    signal_func = getattr(factor_module, 'signal')
                    break
                except Exception:
                    continue
            if signal_func is None:
                logger.warning(f"  无法导入因子模块 {factor_name}，已尝试: {candidate_paths}")
                continue

            for symbol, df in tqdm(self.fund_data.items(), desc=f"计算因子 {factor_name}", unit="只"):
                for param in param_list:
                    col_name = f'{factor_name}_{param}'
                    try:
                        df = signal_func(df, param, col_name)
                        # 与 calc_factors 的 pre_filter/factor_calculation/post_filtering 保持一致：
                        # 填充 NaN 为 0，确保贝叶斯缓存的因子值与主缓存完全一致，
                        # 从而保证迭代结果可在独立回测中复现。
                        # （若不 fillna，delete_pre_filter 会将 NaN 基金排除排名并跳过过滤，
                        #  而 calc_factors 填 0 后该基金参与排名且可能被过滤，导致选股不同）
                        df[col_name] = df[col_name].fillna(0)
                    except Exception as e:
                        logging.getLogger('fund_rotation').exception(
                            "计算因子 %s (param=%s) 失败: %s", factor_name, param, e
                        )
                self.fund_data[symbol] = df

        self._save_precalculated_factors()

        # P1-1: 设置 DatetimeIndex（抽取为公共函数 optimize_fund_data_index），
        # 让 calculate_capital_growth 中的调仓日过滤能用 searchsorted (O(log n)) 替代
        # df[df['date'] < date] 的 O(n) 全扫描 + 不必要的 .copy()
        optimize_fund_data_index(self.fund_data)
        logger.info(f"因子预计算完成，内存保留 {len(self.fund_data)} 只基金数据（已建立 date 索引）")

    def _save_precalculated_factors(self):
        """将预计算的因子数据保存到临时HDF文件"""
        fund_path = getattr(self.base_config, 'fund_path', 'data/fund-in-candle-csv')
        cache_dir = os.path.join(fund_path, 'cache')
        os.makedirs(cache_dir, exist_ok=True)
        # 修复 B5-9: 校验贝叶斯缓存目录写权限
        if not os.access(cache_dir, os.W_OK):
            raise PermissionError(f"贝叶斯缓存目录无写权限: {cache_dir}")
        temp_hdf_path = os.path.join(cache_dir, 'fund_data_with_factors_bayesian.h5')

        # 与 calc_factors 保持一致：删除所有基于未来数据的派生列，防止未来函数泄漏
        future_columns = ['下周期每天涨跌幅', '下日_开盘买入涨跌幅', '下日_是否交易', '下日_开盘涨停']

        logger.info(f"保存预计算因子数据到: {temp_hdf_path}")
        try:
            with pd.HDFStore(temp_hdf_path, mode='w', complevel=9, complib='blosc') as store:
                for symbol, df in self.fund_data.items():
                    df_clean = df.drop(columns=[c for c in future_columns if c in df.columns])
                    # P2-1: 改用 format='fixed'（默认），读写速度更快、文件更小。
                    # 原用 format='table' 是为支持 partial query，但本缓存的读取路径
                    # （load_from_hdf → store.get）是整体读取，不需要 table 的查询能力。
                    # table 格式还会对列名/dtype 有限制并增加写入开销。
                    store.put(str(symbol), df_clean, format='fixed')
            logger.info("预计算因子数据已保存")

            # 修复 P0-3 + 历史遗漏: 写入缓存 meta，供下次 _precalculate_factors 校验新鲜度。
            # fingerprint 覆盖所有会被预计算的因子空间（统一模式/旧模式分支）。
            main_cache_path = os.path.join(fund_path, 'cache', 'fund_data_with_factors.h5')
            write_hdf_cache_meta(
                temp_hdf_path,
                main_cache_path,
                compute_config_fingerprint(_build_cache_fingerprint_config()),
            )
        except Exception:
            # M4-4 修复: 改用 logger.exception 记录完整堆栈
            # 原 bug: logger.error(f"...: {e}") 仅记录异常消息，无 traceback，难定位
            logger.exception("保存预计算因子数据失败")

    def _create_temp_config(self, trial_params):
        class TempConfig:
            pass

        tc = TempConfig()
        tc.holding_period = trial_params.get('holding_period', self.base_config.holding_period)
        tc.max_holding_count = trial_params.get('max_holding_count', self.base_config.max_holding_count)
        tc.reallocate_funds = trial_params.get('reallocate_funds', self.base_config.reallocate_funds)
        # m26 修复: offset_list 使用 getattr 保护，避免 AttributeError
        _base_offset_list = getattr(self.base_config, 'offset_list', [0])
        tc.offset_list = [trial_params.get('offset', _base_offset_list[0] if _base_offset_list else 0)]
        tc.initial_usdt = getattr(self.base_config, 'initial_usdt', 10000)
        tc.spot_c_rate = getattr(self.base_config, 'spot_c_rate', 0.001)

        fund_path = getattr(self.base_config, 'fund_path', 'data/fund-in-candle-csv')
        tc.fund_path = fund_path
        # 修复 P2-2: 删除 use_bayesian_cache 死代码。
        # _run_single_backtest 永远传 fund_data=slim_fund_data，calculate_capital_growth
        # 的 fund_data is None 分支不会走到，use_bayesian_cache flag 永不被读取。
        tc.data_config = getattr(self.base_config, 'data_config', {'fund_path': fund_path})

        tc.backtest_time_config = getattr(self.base_config, 'backtest_time_config', {})
        tc.min_shares = getattr(self.base_config, 'min_shares', 100)
        tc.enable_min_shares = getattr(self.base_config, 'enable_min_shares', True)
        tc.keep_holding_on_empty = trial_params.get('keep_holding_on_empty', getattr(self.base_config, 'keep_holding_on_empty', True))
        tc.backtest_name = getattr(self.base_config, 'backtest_name', '贝叶斯优化')

        screening_factors = trial_params.get('screening_factors', self.base_config.factor_config.get('screening_factors', []).copy())
        pre_filter_factors = trial_params.get('pre_filter_factors', self.base_config.factor_config.get('pre_filter_factors', []).copy())
        post_filter_factors = trial_params.get('post_filter_factors', self.base_config.factor_config.get('post_filter_factors', []).copy())

        tc.factor_config = {
            'screening_factors': screening_factors,
            'pre_filter_factors': pre_filter_factors,
            'post_filter_factors': post_filter_factors,
        }

        return tc

    def _run_single_backtest(self, trial_params):
        temp_config = self._create_temp_config(trial_params)
        offset = trial_params.get('offset', 0)

        # === 性能优化: 列裁剪（P1-2，抽取为公共函数 build_slim_fund_data）===
        # 贝叶斯缓存每只基金含 ~1120 个因子列，但单个 trial 只需 5-8 列。
        # 裁剪后避免调仓热循环中每次 .copy() 复制 1120 列的开销。
        slim_fund_data = build_slim_fund_data(self.fund_data, temp_config.factor_config)

        try:
            capital_result = calculate_capital_growth(
                temp_config, offset=offset,
                fund_data=slim_fund_data,  # 裁剪后的数据，大幅减少 .copy() 开销
                verbose=False,
            )
            capital_df = capital_result[0] if isinstance(capital_result, tuple) else capital_result

            if capital_df is None or (isinstance(capital_df, pd.DataFrame) and capital_df.empty):
                return None

            performance_results = {'capital_curve': capital_df}
            evaluation_results = evaluate_strategy_detailed(
                performance_results['capital_curve'], None, temp_config, None, None,
                skip_chart=True,  # 优化器批量调用时跳过图表生成
            )
            eval_result = evaluation_results['evaluation']

            # m21 修复: 浮点数直接比较 != 0 不可靠，改用容差比较
            if abs(eval_result['max_drawdown']) > 1e-10:
                score = eval_result['annual_return'] / abs(eval_result['max_drawdown'])
            else:
                score = eval_result['annual_return']

            result = {
                'params': trial_params,
                'cumulative_net_value': eval_result['cumulative_net_value'],
                'annual_return': eval_result['annual_return'],
                'max_drawdown': eval_result['max_drawdown'],
                'sharpe_ratio': eval_result.get('sharpe_ratio', 0),
                'win_rate': eval_result['win_rate'],
                'profit_loss_ratio': eval_result['profit_loss_ratio'],
                'winning_periods': eval_result['winning_periods'],
                'losing_periods': eval_result['losing_periods'],
                'score': score,
            }

            return result

        except Exception:
            # P1-5: 用 logger.exception 记录完整堆栈，避免静默失败导致问题难定位
            logger.exception(f"Trial 回测失败 (params={trial_params})")
            return None

    def _suggest_params(self, trial):
        params = {}

        for param_name, space in SEARCH_SPACE.items():
            if space.get('enable', False):
                if space['type'] == 'int':
                    # offset 上限不超过 holding_period
                    high = space['high']
                    if param_name == 'offset' and 'holding_period' in params:
                        high = min(high, params['holding_period'])
                    params[param_name] = trial.suggest_int(
                        param_name, space['low'], high, step=space.get('step', 1)
                    )
                elif space['type'] == 'float':
                    params[param_name] = trial.suggest_float(
                        param_name, space['low'], space['high'], step=space.get('step', None)
                    )
                elif space['type'] == 'categorical':
                    params[param_name] = trial.suggest_categorical(param_name, space['choices'])
            else:
                if param_name == 'reallocate_funds':
                    params[param_name] = getattr(self.base_config, 'reallocate_funds', True)
                elif param_name == 'keep_holding_on_empty':
                    params[param_name] = getattr(self.base_config, 'keep_holding_on_empty', True)
                elif param_name == 'holding_period':
                    params[param_name] = getattr(self.base_config, 'holding_period', 10)
                elif param_name == 'max_holding_count':
                    params[param_name] = getattr(self.base_config, 'max_holding_count', 10)
                elif param_name == 'offset':
                    offset_list = getattr(self.base_config, 'offset_list', [0])
                    params[param_name] = offset_list[0] if offset_list else 0

        if _is_unified_mode():
            # === 统一因子池模式 ===
            # 筛选因子：UNIFIED_SF_ENABLE=False 时直接用 config 配置；True 时按 UNIFIED_SF_MODE 决定 replace/overlap
            base_screening = self.base_config.factor_config.get('screening_factors', [])

            if not UNIFIED_SF_ENABLE:
                # 筛选角色空间未启用搜索：完全采用 config 配置
                screening_factors = base_screening.copy()
            else:
                enabled_sf_names = set(UNIFIED_SF_ENABLED)
                if UNIFIED_SF_MODE == 'overlap':
                    screening_factors = base_screening.copy()
                else:  # 'replace'
                    screening_factors = [f for f in base_screening if f[0] not in enabled_sf_names]

                combos = _build_unified_sf_combinations()
                if combos:
                    combo_labels = [str(i) for i in range(len(combos))]
                    combo_choice = trial.suggest_categorical('sf_combo', combo_labels)
                    combo_idx = int(combo_choice)
                    selected_infos = combos[combo_idx]

                    for factor_info in selected_infos:
                        factor_name, param_range, ascending_choices, weight_range = factor_info
                        step = param_range[2] if len(param_range) > 2 else 1
                        param = trial.suggest_int(f'sf_{factor_name}_param', param_range[0], param_range[1], step=step)
                        ascending = trial.suggest_categorical(f'sf_{factor_name}_asc', ascending_choices)
                        weight = trial.suggest_float(f'sf_{factor_name}_weight', weight_range[0], weight_range[1], step=0.1)
                        screening_factors.append((factor_name, ascending, param, weight))

            params['screening_factors'] = screening_factors

            # 前置过滤因子：UNIFIED_PF_ENABLE=False 时直接用 config；True 时按组合选择
            base_pre_filter = self.base_config.factor_config.get('pre_filter_factors', [])

            if not UNIFIED_PF_ENABLE:
                pre_filter_factors = base_pre_filter.copy()
            else:
                enabled_pf_names = set(UNIFIED_PF_ENABLED)
                if UNIFIED_PF_MODE == 'overlap':
                    pre_filter_factors = base_pre_filter.copy()
                else:  # 'replace'
                    pre_filter_factors = [f for f in base_pre_filter if f[0] not in enabled_pf_names]

                # 修复: 使用组合选择，限制因子数量
                pf_combos = _build_unified_pf_combinations()
                if pf_combos:
                    pf_combo_labels = [str(i) for i in range(len(pf_combos))]
                    pf_combo_choice = trial.suggest_categorical('pf_combo', pf_combo_labels)
                    pf_combo_idx = int(pf_combo_choice)
                    selected_pf_infos = pf_combos[pf_combo_idx]

                    for factor_info in selected_pf_infos:
                        factor_name, param_range, rule_choices, keep_choices = factor_info
                        step = param_range[2] if len(param_range) > 2 else 1
                        param = trial.suggest_int(f'pf_{factor_name}_param', param_range[0], param_range[1], step=step)
                        rule = trial.suggest_categorical(f'pf_{factor_name}_rule', rule_choices)
                        keep = trial.suggest_categorical(f'pf_{factor_name}_keep', keep_choices)
                        pre_filter_factors.append((factor_name, param, rule, keep))

            params['pre_filter_factors'] = pre_filter_factors

            # 后置过滤因子：UNIFIED_POSTF_ENABLE=False 时直接用 config；True 时按组合选择
            base_post_filter = self.base_config.factor_config.get('post_filter_factors', [])

            if not UNIFIED_POSTF_ENABLE:
                post_filter_factors = base_post_filter.copy()
            else:
                enabled_postf_names = set(UNIFIED_POSTF_ENABLED)
                if UNIFIED_POSTF_MODE == 'overlap':
                    post_filter_factors = base_post_filter.copy()
                else:  # 'replace'
                    post_filter_factors = [f for f in base_post_filter if f[0] not in enabled_postf_names]

                # 修复: 使用组合选择，限制因子数量
                postf_combos = _build_unified_postf_combinations()
                if postf_combos:
                    postf_combo_labels = [str(i) for i in range(len(postf_combos))]
                    postf_combo_choice = trial.suggest_categorical('postf_combo', postf_combo_labels)
                    postf_combo_idx = int(postf_combo_choice)
                    selected_postf_infos = postf_combos[postf_combo_idx]

                    for factor_info in selected_postf_infos:
                        factor_name, param_range, rule_choices, keep_choices = factor_info
                        step = param_range[2] if len(param_range) > 2 else 1
                        param = trial.suggest_int(f'postf_{factor_name}_param', param_range[0], param_range[1], step=step)
                        rule = trial.suggest_categorical(f'postf_{factor_name}_rule', rule_choices)
                        keep = trial.suggest_categorical(f'postf_{factor_name}_keep', keep_choices)
                        post_filter_factors.append((factor_name, param, rule, keep))

            params['post_filter_factors'] = post_filter_factors

            return params

        # === 旧模式（三独立空间） ===
        # 筛选因子
        enabled_sf_names = {k for k, v in SCREENING_FACTOR_SPACE.items() if _is_sf_enabled(v)}
        base_screening = self.base_config.factor_config.get('screening_factors', [])

        if SF_MODE == 'overlap':
            screening_factors = base_screening.copy()
        else:
            screening_factors = [f for f in base_screening if f[0] not in enabled_sf_names]

        combos = _build_sf_combinations()
        if combos:
            combo_labels = [str(i) for i in range(len(combos))]
            combo_choice = trial.suggest_categorical('sf_combo', combo_labels)
            combo_idx = int(combo_choice)
            selected_infos = combos[combo_idx]

            for factor_info in selected_infos:
                factor_name, param_range, ascending_choices, weight_range = factor_info
                step = param_range[2] if len(param_range) > 2 else 1
                param = trial.suggest_int(f'sf_{factor_name}_param', param_range[0], param_range[1], step=step)
                ascending = trial.suggest_categorical(f'sf_{factor_name}_asc', ascending_choices)
                weight = trial.suggest_float(f'sf_{factor_name}_weight', weight_range[0], weight_range[1], step=0.1)
                screening_factors.append((factor_name, ascending, param, weight))

        params['screening_factors'] = screening_factors

        # 前置过滤因子
        enabled_pf_names = {k for k, v in PRE_FILTER_SPACE.items() if v.get('enable', False)}
        base_pre_filter = self.base_config.factor_config.get('pre_filter_factors', [])

        if PF_MODE == 'overlap':
            pre_filter_factors = base_pre_filter.copy()
        else:
            pre_filter_factors = [f for f in base_pre_filter if f[0] not in enabled_pf_names]

        for factor_name, space in PRE_FILTER_SPACE.items():
            if not space.get('enable', False):
                continue

            param = trial.suggest_categorical(f'pf_{factor_name}_param', space['param_choices'])
            rule = trial.suggest_categorical(f'pf_{factor_name}_rule', space['rule_choices'])
            keep = trial.suggest_categorical(f'pf_{factor_name}_keep', space['keep_condition_choices'])
            pre_filter_factors.append((factor_name, param, rule, keep))

        params['pre_filter_factors'] = pre_filter_factors

        # 后置过滤因子
        enabled_postf_names = {k for k, v in POST_FILTER_SPACE.items() if v.get('enable', False)}
        base_post_filter = self.base_config.factor_config.get('post_filter_factors', [])

        if POSTF_MODE == 'overlap':
            post_filter_factors = base_post_filter.copy()
        else:
            post_filter_factors = [f for f in base_post_filter if f[0] not in enabled_postf_names]

        for factor_name, space in POST_FILTER_SPACE.items():
            if not space.get('enable', False):
                continue

            param = trial.suggest_categorical(f'postf_{factor_name}_param', space['param_choices'])
            rule = trial.suggest_categorical(f'postf_{factor_name}_rule', space['rule_choices'])
            keep = trial.suggest_categorical(f'postf_{factor_name}_keep', space['keep_condition_choices'])
            post_filter_factors.append((factor_name, param, rule, keep))

        params['post_filter_factors'] = post_filter_factors

        return params

    def _prompt_resume(self, db_path, completed, remaining, extra_options=None):
        """
        检测到断点续传数据时，询问用户是否使用

        Parameters:
            db_path (str): SQLite 数据库路径
            completed (int): 已完成 trial 数
            remaining (int): 剩余 trial 数（<=0 表示已全部完成）
            extra_options (list): 额外选项，如 [('restart', '删除历史，从头重新优化')]

        Returns:
            str: 'resume' / 'restart' / 'abort'
        """
        # UI 模式 / 非交互式环境：避免卡死在 input()，根据环境变量自动决策
        import sys as _sys
        is_ui_mode = os.environ.get('TOOL_UI_MODE', '') == '1'
        force_restart = os.environ.get('BAYESIAN_FORCE_RESTART', '') == '1'
        ignore_history = os.environ.get('TOOL4_RESUME_CHOICE', '') == 'new'
        is_non_tty = not _sys.stdin.isatty()

        if is_ui_mode or is_non_tty or force_restart or ignore_history:
            if force_restart or ignore_history:
                logger.info(
                    f"自动选择: 删除历史，从头重新优化 "
                    f"(已完成 {completed} trials, 剩余 {remaining} trials)"
                )
                return 'restart'
            logger.info(
                f"自动选择: 继续优化（保留历史数据）"
                f"(已完成 {completed} trials, 剩余 {remaining} trials)"
            )
            return 'resume'

        print("\n" + "=" * 80)
        print(f"检测到断点续传数据: {db_path}")
        print(f"  已完成: {completed} trials")
        if remaining > 0:
            print(f"  剩余:   {remaining} trials")
        else:
            print("  状态:   已全部完成")
        print("=" * 80)

        options = []
        extra_resume_keys = {k for k, _ in (extra_options or [])}
        if remaining > 0 and 'resume' not in extra_resume_keys:
            # 还有未完成的 trials，且 extra_options 中没有 resume，显示默认"继续优化"选项
            options.append(('resume', '继续优化（保留历史数据）'))
        if extra_options:
            options.extend(extra_options)
        options.append(('abort', '取消运行'))

        print("\n请选择操作:")
        for i, (_, desc) in enumerate(options, 1):
            print(f"  [{i}] {desc}")

        while True:
            try:
                choice = input(f"\n请输入选项 (1-{len(options)}): ").strip()
                idx = int(choice) - 1
                if 0 <= idx < len(options):
                    key, _ = options[idx]
                    return key
                print(f"无效选项，请输入 1-{len(options)}")
            except (ValueError, EOFError, KeyboardInterrupt):
                print("\n操作已取消")
                return 'abort'

    def _prompt_resume_candidate(self, candidates):
        """
        启动时断点续传候选选择：让用户从 candidates 列表里挑一个历史 study 继续，
        或选择 'new' 忽略历史。

        三种调用场景：
        1. UI 模式：检查 env TOOL4_RESUME_CHOICE（UI widget 写入）。
           值为 'new' / '0' / '' → 忽略历史；其他值如 '1','2' 选对应候选；
           完整路径 → 选该路径对应的候选。
        2. force_restart_env=True：返回 'new'（不弹窗，避免与 BAYESIAN_FORCE_RESTART 冲突）。
        3. 命令行非 TTY：默认选最新的候选（most_recent），保证批处理可重入。
        4. 命令行 TTY 交互：列选项 + input()。

        Parameters:
            candidates (list[dict]): _scan_resume_candidates 返回的候选列表

        Returns:
            str | dict: 'new' 忽略历史；或某个候选 dict
        """
        import sys as _sys

        # 1) UI 模式：env 决策
        choice = os.environ.get('TOOL4_RESUME_CHOICE', '').strip()
        if choice:
            # m17 修复: choice 已通过 if choice: 过滤空字符串，'' 不可达，移除
            if choice in ('new', '0'):
                return 'new'
            # 数字索引
            if choice.isdigit():
                idx = int(choice) - 1
                if 0 <= idx < len(candidates):
                    return candidates[idx]
            # 完整路径匹配
            for c in candidates:
                if os.path.normpath(c['db_path']) == os.path.normpath(choice):
                    return c
            logger.warning(f"TOOL4_RESUME_CHOICE='{choice}' 无匹配候选，按 new 处理")
            return 'new'

        # 2) force_restart 模式：不使用历史
        if os.environ.get('BAYESIAN_FORCE_RESTART', '') == '1':
            return 'new'

        # 3) 非 TTY：默认选最新（最可能是上次的运行）
        if not _sys.stdin.isatty():
            logger.info(f"非交互模式：自动选择最新候选 {_format_candidate_info(candidates[0])}")
            return candidates[0]

        # 4) 交互模式：列选项 + input
        while True:
            try:
                user_input = input(
                    f"\n请选择 (0-{len(candidates)}): "
                ).strip()
                if user_input in ('0', 'new'):
                    return 'new'
                idx = int(user_input) - 1
                if 0 <= idx < len(candidates):
                    return candidates[idx]
                print(f"无效选项，请输入 0-{len(candidates)}")
            except (ValueError, EOFError, KeyboardInterrupt):
                print("\n操作已取消，按 new 处理")
                return 'new'

    def _check_bayesian_cache_consistency(self, bayesian_hdf_path):
        """
        检查贝叶斯缓存与当前配置的一致性

        检查项：
        0. source_mtime 校验（最重要）：贝叶斯缓存的 source（主缓存）是否已更新
        1. 基金数量是否一致
        2. 日期范围是否一致（与 config.backtest_time_config 对比）
        3. 所需因子列是否存在于缓存中

        修复 C-5: 原实现只检查 1/2/3，遗漏 source_mtime 校验，导致主缓存更新后
        续传仍加载旧贝叶斯缓存，违反"贝叶斯缓存必须跟随主缓存更新"的硬约束。

        Returns:
            bool: True = 需要重新预计算，False = 缓存可用
        """
        try:
            # 修复 C-5: 0. 先做 source_mtime 校验（最重要）
            # 贝叶斯缓存的 source 是主缓存 fund_data_with_factors.h5
            # 若主缓存已更新（mtime 变大），贝叶斯缓存必须重算
            # 修复 H-7: 补充 config_fingerprint 校验，搜索空间变化时触发重算
            from program.utils.cache_kit import is_hdf_cache_stale, compute_config_fingerprint
            main_cache_path = os.path.join(
                getattr(self.base_config, 'fund_path', 'data/fund-in-candle-csv'),
                'cache', 'fund_data_with_factors.h5'
            )
            if os.path.exists(main_cache_path):
                current_fp = compute_config_fingerprint(_build_cache_fingerprint_config())
                if is_hdf_cache_stale(bayesian_hdf_path, main_cache_path, config_fingerprint=current_fp):
                    logger.warning(
                        "[缓存检查] 贝叶斯缓存过期（source_mtime 或 config_fingerprint 变更），需重算"
                    )
                    return True

            # 加载缓存数据进行检查
            cached_data = load_from_hdf(bayesian_hdf_path)
            cache_fund_count = len(cached_data)

            # 1. 检查基金数量（与原始 market_data.h5 对比）
            market_hdf_path = os.path.join(
                getattr(self.base_config, 'fund_path', 'data/fund-in-candle-csv'),
                'cache', 'market_data.h5'
            )
            if os.path.exists(market_hdf_path):
                market_data = load_from_hdf(market_hdf_path)
                market_fund_count = len(market_data)
                if cache_fund_count != market_fund_count:
                    logger.warning(
                        f"[缓存检查] 基金数量不一致: 缓存={cache_fund_count}, market_data={market_fund_count}"
                    )
                    return True

            # 2. 检查日期范围
            if cached_data:
                sample_df = next(iter(cached_data.values()))
                # P1-10: 统一转为 pd.Timestamp，避免 date 列为字符串时
                # 与 expected_start/end (Timestamp) 比较报 TypeError 或得到错误结果
                cache_min_date = pd.Timestamp(sample_df['date'].min())
                cache_max_date = pd.Timestamp(sample_df['date'].max())

                # 与 config.backtest_time_config 对比
                time_config = getattr(self.base_config, 'backtest_time_config', {})
                expected_start = pd.Timestamp(time_config.get('start_date', '2021-01-01'))
                expected_end = pd.Timestamp(time_config.get('end_date', '2025-12-31'))

                # 允许 3 天误差（节假日调整）
                if cache_min_date > expected_start + pd.Timedelta(days=3):
                    logger.warning(
                        f"[缓存检查] 起始日期不一致: 缓存={cache_min_date}, 期望={expected_start}"
                    )
                    return True
                if cache_max_date < expected_end - pd.Timedelta(days=3):
                    logger.warning(
                        f"[缓存检查] 结束日期不一致: 缓存={cache_max_date}, 期望={expected_end}"
                    )
                    return True

            # 3. 检查所需因子列是否存在
            required_cols = set()
            for factor_name, space in SCREENING_FACTOR_SPACE.items():
                if not _is_sf_enabled(space):
                    continue
                if isinstance(space, tuple):
                    param_range = space
                else:
                    param_range = space.get('param_range', (10, 40))

                step = param_range[2] if len(param_range) > 2 else 1
                if len(param_range) == 2:
                    param_low, param_high = param_range
                else:
                    param_low, param_high, step = param_range

                for param in range(param_low, param_high + 1, step):
                    required_cols.add(f'{factor_name}_{param}')

            # 检查缓存中是否包含所有必需因子列
            if cached_data and required_cols:
                sample_df = next(iter(cached_data.values()))
                missing_cols = required_cols - set(sample_df.columns)
                if missing_cols:
                    logger.warning(
                        f"[缓存检查] 缺少 {len(missing_cols)} 个因子列: {list(missing_cols)[:5]}..."
                    )
                    return True

            logger.info("[缓存检查] 贝叶斯缓存一致性检查通过")
            return False

        except Exception as e:
            logger.warning(f"[缓存检查] 检查失败，将重新预计算: {e}")
            return True

    def _restore_trial_results(self, study):
        """
        从 SQLite study 恢复历史 trial 结果到 self.trial_results

        断点续传时调用，确保 save_results 能保存完整的历史+新增结果，
        而非仅保存重启后的部分。
        """
        restored = 0
        existing_numbers = {r.get('trial_number') for r in self.trial_results}

        for trial in study.trials:
            if trial.state != optuna.trial.TrialState.COMPLETE:
                continue
            if trial.number in existing_numbers:
                continue

            backtest_result = trial.user_attrs.get('backtest_result', None)
            if backtest_result is None:
                # 旧版 trial（user_attrs 中的数据在本次修复前保存）无法恢复回测指标
                continue

            # M4-1 修复: 用 .get() 安全取值，缺字段时跳过该 trial 而非 KeyError 中断整个恢复
            # 原 bug: 直接 `backtest_result['cumulative_net_value']` 等索引，
            # 旧版 trial 的 backtest_result 可能缺字段（如 score 是后来加的），
            # KeyError 中断整个 _restore_trial_results，导致断点续传完全失效
            required_keys = (
                'cumulative_net_value', 'annual_return', 'max_drawdown',
                'sharpe_ratio', 'win_rate', 'profit_loss_ratio', 'score',
            )
            missing = [k for k in required_keys if k not in backtest_result]
            if missing:
                logger.warning(
                    f"Trial #{trial.number} 的 backtest_result 缺少字段 {missing}，跳过恢复"
                )
                continue

            result = {
                'trial_number': trial.number,
                'cumulative_net_value': backtest_result['cumulative_net_value'],
                'annual_return': backtest_result['annual_return'],
                'max_drawdown': backtest_result['max_drawdown'],
                'sharpe_ratio': backtest_result['sharpe_ratio'],
                'win_rate': backtest_result['win_rate'],
                'profit_loss_ratio': backtest_result['profit_loss_ratio'],
                'score': backtest_result['score'],
                'params': backtest_result.get('params', {}),
            }
            self.trial_results.append(result)
            restored += 1

        logger.info(f"从 SQLite 恢复了 {restored} 条历史 trial 结果（总计 {len(self.trial_results)} 条）")
        return restored

    def _objective(self, trial):
        # 检查停止/暂停信号（UI 控制按钮）
        # 修复: 原实现 set_control_events 设置了事件但 _objective 从不检查，
        # 导致 UI 停止/暂停按钮完全无效，优化跑完所有 N_TRIALS 才停。
        if _should_stop():
            trial.study.stop()
            raise optuna.TrialPruned()
        if _should_pause():
            if _wait_while_paused(trial.study):
                raise optuna.TrialPruned()

        logger.info(f"Trial #{trial.number} 开始采样参数...")
        params = self._suggest_params(trial)

        # 修复: 仅显示参与搜索的基础参数；固定的参数已在启动日志列明，避免让人误以为
        # 禁用搜索的 持仓/数量/偏移 仍在被 Optuna 迭代。
        searched_base_parts = []
        if SEARCH_SPACE.get('holding_period', {}).get('enable', False):
            searched_base_parts.append(f"持仓={params.get('holding_period', '-')}")
        if SEARCH_SPACE.get('max_holding_count', {}).get('enable', False):
            searched_base_parts.append(f"数量={params.get('max_holding_count', '-')}")
        if SEARCH_SPACE.get('offset', {}).get('enable', False):
            searched_base_parts.append(f"偏移={params.get('offset', '-')}")
        if searched_base_parts:
            base_log = "、".join(searched_base_parts)
            logger.info(f"Trial #{trial.number} 回测中（{base_log}）...")
        else:
            logger.info(f"Trial #{trial.number} 回测中（基础参数已固定，仅搜索因子参数）...")
        with contextlib.redirect_stdout(io.StringIO()):
            result = self._run_single_backtest(params)

            if result is None:
                return float('-inf') if OPTIMIZATION_DIRECTION == 'maximize' else float('inf')

            result['trial_number'] = trial.number
            self.trial_results.append(result)

            # 将回测指标存入 trial.user_attrs，断点续传时可从 SQLite 恢复
            # 注意: numpy float32/int64 不能被 json.dumps 序列化，必须转 Python 原生类型
            def _to_native(v):
                if isinstance(v, (np.floating, np.integer)):
                    return v.item()
                if isinstance(v, np.ndarray):
                    return v.tolist()
                return v

            def _to_native_params(p):
                if isinstance(p, dict):
                    return {k: _to_native_params(v) for k, v in p.items()}
                if isinstance(p, (list, tuple)):
                    return [_to_native_params(x) for x in p]
                return _to_native(p)

            trial.set_user_attr('backtest_result', {
                'cumulative_net_value': _to_native(result['cumulative_net_value']),
                'annual_return': _to_native(result['annual_return']),
                'max_drawdown': _to_native(result['max_drawdown']),
                'sharpe_ratio': _to_native(result['sharpe_ratio']),
                'win_rate': _to_native(result['win_rate']),
                'profit_loss_ratio': _to_native(result['profit_loss_ratio']),
                'score': _to_native(result['score']),
                'params': _to_native_params(result.get('params', {})),
            })

            target_value = result.get(OPTIMIZATION_TARGET, 0)

        # Trial 摘要在 redirect_stdout 块外打印，用户可见
        # 修复: 统一模式下从 UNIFIED_SF_ENABLED 取因子名集合；旧模式下保留原逻辑。
        # 原实现统一模式仍读 SCREENING_FACTOR_SPACE（文件默认值，可能为空或含过期因子），
        # 导致 sf_str 过滤不出任何因子，trial 摘要看不到本次搜索的因子。
        if _is_unified_mode():
            sf_names = set(UNIFIED_SF_ENABLED) if UNIFIED_SF_ENABLE else set()
        else:
            sf_names = {k for k, v in SCREENING_FACTOR_SPACE.items()
                         if isinstance(v, tuple) or (isinstance(v, dict) and v.get('enable', False))}
        sf_str = ', '.join([f"{f[0]}({f[2]},{f[3]})" for f in params.get('screening_factors', [])
                           if f[0] in sf_names])
        # 修复: 摘要中基础参数仅展示参与搜索的项；固定的不重复打印（启动日志已列明）。
        base_summary_parts = []
        if SEARCH_SPACE.get('holding_period', {}).get('enable', False):
            base_summary_parts.append(f"周期={params.get('holding_period', '-')}")
        if SEARCH_SPACE.get('max_holding_count', {}).get('enable', False):
            base_summary_parts.append(f"持仓={params.get('max_holding_count', '-')}")
        if SEARCH_SPACE.get('offset', {}).get('enable', False):
            base_summary_parts.append(f"偏移={params.get('offset', '-')}")
        base_summary = (" | " + " | ".join(base_summary_parts)) if base_summary_parts else ""
        logger.info(
            f"Trial #{trial.number:3d} | "
            f"{OPTIMIZATION_TARGET}={target_value:.4f} | "
            f"净值={result['cumulative_net_value']:.2f} | "
            f"年化={result['annual_return']:.2f}% | "
            f"回撤={result['max_drawdown']:.2f}% | "
            f"夏普={result['sharpe_ratio']:.2f}"
            f"{base_summary}"
            f"{' | 因子=' + sf_str if sf_str else ''}"
        )

        return target_value

    def optimize(self, n_trials=None):
        n_trials = n_trials or N_TRIALS

        logger.info("\n" + "=" * 80)
        logger.info("贝叶斯优化参数搜索 (Optuna TPE)")
        logger.info("=" * 80)

        enabled_params = [k for k, v in SEARCH_SPACE.items() if v.get('enable', False)]
        # 修复: 统一模式下从 UNIFIED_*_ENABLED 读取真实搜索的因子列表，
        # 旧 SCREENING_FACTOR_SPACE 在统一模式下是文件默认值（可能含已注释/过期因子），
        # 会让启动日志显示与实际预计算/搜索完全不同的因子，误导用户。
        if _is_unified_mode():
            enabled_sf = list(UNIFIED_SF_ENABLED) if UNIFIED_SF_ENABLE else []
            enabled_pf = list(UNIFIED_PF_ENABLED) if UNIFIED_PF_ENABLE else []
            enabled_postf = list(UNIFIED_POSTF_ENABLED) if UNIFIED_POSTF_ENABLE else []
            active_sf_mode = UNIFIED_SF_MODE
            active_pf_mode = UNIFIED_PF_MODE
            active_postf_mode = UNIFIED_POSTF_MODE
            mode_label = "统一因子池模式"
        else:
            enabled_sf = [k for k, v in SCREENING_FACTOR_SPACE.items() if isinstance(v, tuple) or v.get('enable', False)]
            enabled_pf = [k for k, v in PRE_FILTER_SPACE.items() if v.get('enable', False)]
            enabled_postf = [k for k, v in POST_FILTER_SPACE.items() if v.get('enable', False)]
            active_sf_mode = SF_MODE
            active_pf_mode = PF_MODE
            active_postf_mode = POSTF_MODE
            mode_label = "独立空间模式"

        # 修复: 列出未参与搜索的基础参数及其固定值（来自 base_config），
        # 让用户明确这些参数不会被 Optuna 采样，避免把 trial 日志里的 持仓/数量/偏移
        # 误认为是在被迭代。
        fixed_base_params = {}
        for param_name, space in SEARCH_SPACE.items():
            if space.get('enable', False):
                continue
            if param_name == 'holding_period':
                fixed_base_params[param_name] = getattr(self.base_config, 'holding_period', 10)
            elif param_name == 'max_holding_count':
                fixed_base_params[param_name] = getattr(self.base_config, 'max_holding_count', 10)
            elif param_name == 'offset':
                offset_list = getattr(self.base_config, 'offset_list', [0])
                fixed_base_params[param_name] = offset_list[0] if offset_list else 0
            elif param_name == 'reallocate_funds':
                fixed_base_params[param_name] = getattr(self.base_config, 'reallocate_funds', True)
            elif param_name == 'keep_holding_on_empty':
                fixed_base_params[param_name] = getattr(self.base_config, 'keep_holding_on_empty', True)

        logger.info(f"优化目标: {OPTIMIZATION_TARGET} ({OPTIMIZATION_DIRECTION})")
        logger.info(f"搜索次数: {n_trials}")
        logger.info(f"并行度: {N_JOBS}")
        logger.info(f"因子配置模式: {mode_label}")
        logger.info(f"基础参数搜索: {enabled_params}")
        if fixed_base_params:
            logger.info(f"基础参数固定(未参与搜索, 取自 config): {fixed_base_params}")
        logger.info(f"筛选因子搜索: {enabled_sf} (模式: {active_sf_mode})")
        logger.info(f"前置过滤搜索: {enabled_pf} (模式: {active_pf_mode})")
        logger.info(f"后置过滤搜索: {enabled_postf} (模式: {active_postf_mode})")
        logger.info("=" * 80)

        # SQLite 持久化存储，支持断点续传（放在因子预计算之前）
        # 修复 B5-10: 规范化 db_path 为绝对路径，防止相对路径导致 study 定位失败
        db_path = os.path.normpath(os.path.abspath(os.path.join(OUTPUT_DIR, 'bayesian_study.db')))
        storage = f'sqlite:///{db_path}'

        # === 启动时扫描断点续传文件（新增）===
        # 在加载固定路径 study 之前，先扫描 OUTPUT_DIR 下所有可用候选。
        # 如果用户指定了 TOOL4_RESUME_CHOICE（UI 模式下由 widget 写入），
        # 或命令行动作指定了 --resume-db，则使用该候选；否则弹窗让用户选择。
        # C8 修复后: _prompt_resume_candidate 内部解析 TOOL4_RESUME_CHOICE，
        # 所以这里不再需要单独读取 resume_choice 变量
        force_restart_env = os.environ.get('BAYESIAN_FORCE_RESTART', '') == '1'
        candidates = _scan_resume_candidates(OUTPUT_DIR)

        # 过滤掉与目标 db_path 重复的，避免重复处理
        candidates = [c for c in candidates if os.path.normpath(c['db_path']) != os.path.normpath(db_path)]

        # C8 修复: 移除 `not resume_choice` 条件
        # 原 bug: UI 模式下 tool4_ui 设置 TOOL4_RESUME_CHOICE 环境变量后 resume_choice 非空，
        # 导致 _prompt_resume_candidate 永远不被调用，用户选的候选 db_path 完全失效。
        # _prompt_resume_candidate 内部会解析 TOOL4_RESUME_CHOICE 并返回对应候选 dict，
        # 所以应在所有情况下都调用它（只要不是 force_restart 且有候选）。
        if candidates and not force_restart_env:
            # 存在其他历史 study 候选，提示用户选择
            logger.info("\n" + "-" * 80)
            logger.info(f"检测到 {len(candidates)} 个历史断点续传文件（来自 {OUTPUT_DIR}）：")
            for i, c in enumerate(candidates, 1):
                logger.info(f"  [{i}] {_format_candidate_info(c)}")
            logger.info("  [0] 不使用历史缓存，从头开始新 study")
            logger.info("-" * 80)

            decision = self._prompt_resume_candidate(candidates)
            if decision == 'new':
                logger.info("选择：忽略历史缓存，从头开始新 study")
                # 删除默认 db_path（如果存在），确保从头开始
                if os.path.exists(db_path):
                    logger.info(f"删除默认 study DB: {db_path}")
                    _safe_remove_db(db_path)
            elif decision and isinstance(decision, dict):
                # 用户选择某个候选；用其 db_path 替换当前 db_path/storage
                # 注意：optuna.load_study 通过 storage URL 定位 study，
                # 所以最简单的方式是把当前 db_path 替换为该候选的 db_path。
                logger.info(f"选择：使用历史缓存 {decision['db_path']}")
                logger.info(f"  已完成 trials: {decision['completed']}, 最优: {decision['best_value']}")
                db_path = decision['db_path']
                storage = f'sqlite:///{db_path}'
                # 用 env 标记，让后续 load_study 用同一个路径
                os.environ['TOOL4_ACTIVE_DB_PATH'] = db_path

        # 环境变量 BAYESIAN_FORCE_RESTART=1 时强制删除旧 DB，全新运行
        if os.environ.get('BAYESIAN_FORCE_RESTART', '') == '1':
            if os.path.exists(db_path):
                logger.info(f"强制重启模式：删除旧 DB: {db_path}")
                _safe_remove_db(db_path)

        study = None
        resume_decision = None

        # 尝试加载已有 study（断点续传）
        try:
            study = optuna.load_study(
                study_name='fund_rotation_bayesian',
                storage=storage,
            )
            completed = len([t for t in study.trials if t.state == optuna.trial.TrialState.COMPLETE])
            remaining = n_trials - completed

            # === 搜索空间一致性检查（P1-9）===
            # 原实现只检查 sf_combo 的 choices 数量，无法发现 SEARCH_SPACE 参数范围变化、
            # 因子启用/禁用、因子 param_choices 变化等导致的续传报错。
            # 改为对比所有参数键集合 + 每个参数的分布范围。
            if completed > 0:
                first_trial = study.trials[0]
                is_consistent, detail = _check_search_space_consistency(
                    first_trial.distributions
                )
                if not is_consistent:
                    logger.warning(
                        f"搜索空间不一致（{detail}）。"
                        f"这通常是因为修改了 SEARCH_SPACE 或因子配置。"
                    )
                    choice = self._prompt_resume(
                        db_path, completed, remaining,
                        extra_options=[('restart', '删除历史，使用新搜索空间重新优化')]
                    )
                    if choice == 'resume':
                        logger.warning("继续续传可能会报错，建议选择重新开始")
                    elif choice == 'restart':
                        _close_study_storage(study)
                        _safe_remove_db(db_path)
                        logger.info(f"已删除旧库: {db_path}")
                        raise _RestartStudy()
                    else:
                        logger.info("用户取消运行")
                        self.study = study
                        return study

            if remaining <= 0:
                logger.info(f"Study 已完成 {completed} trials（>= 目标 {n_trials}）")
                # 已完成，询问用户选择：追加更多 trials / 删除历史重新开始
                choice = self._prompt_resume(
                    db_path, completed, remaining,
                    extra_options=[
                        ('restart', '删除历史，从头重新优化'),
                        ('resume', f'保留历史，追加 {n_trials} 个新 trials'),
                    ]
                )
                if choice == 'resume':
                    # 用户选择保留历史并追加新 trials
                    logger.info(
                        f"[追加优化] 已完成 {completed} trials，"
                        f"追加 {n_trials} trials（用户设置的迭代次数），"
                        f"预计总 trials: {completed + n_trials}"
                    )
                    resume_decision = 'resume'
                elif choice == 'restart':
                    _close_study_storage(study)
                    _safe_remove_db(db_path)
                    logger.info(f"已删除旧库: {db_path}")
                    raise _RestartStudy()
                else:
                    logger.info("用户取消运行")
                    self.study = study
                    return study
            else:
                # 还有未完成 trials，询问是否续传
                choice = self._prompt_resume(db_path, completed, remaining)
                if choice == 'resume':
                    # 修复：保留用户传入的 n_trials（允许调整迭代次数），而非用 remaining 覆盖
                    # Optuna 的 study.optimize(n_trials=X) 会新增 X 个 trials，
                    # 所以直接使用用户传入的 n_trials，不需要计算 remaining
                    logger.info(
                        f"[断点续传] 已完成 {completed} trials，"
                        f"追加 {n_trials} trials（用户设置的迭代次数），"
                        f"预计总 trials: {completed + n_trials}"
                    )
                    resume_decision = 'resume'
                elif choice == 'restart':
                    _close_study_storage(study)
                    _safe_remove_db(db_path)
                    logger.info(f"已删除旧库，从头开始: {db_path}")
                    raise _RestartStudy()
                else:
                    logger.info("用户取消运行")
                    self.study = study
                    return study
        except _RestartStudy:
            resume_decision = 'restart'
        except Exception:
            # C9 修复: 记录完整堆栈，避免历史 trials 静默丢失
            # 原 bug: except Exception 无任何日志，_restore_trial_results KeyError 或
            # load_study 数据库损坏时全部降级为 'new'，丢弃所有历史 trials 且无告警
            logger.exception("加载历史 study 失败，将创建新 study（历史 trials 可能丢失）")
            resume_decision = 'new'

        # === 断点续传确认完成，开始因子预计算 ===

        # 如果是续传，检查是否需要重新预计算因子（用户可能修改了配置）
        if resume_decision == 'resume':
            bayesian_hdf_path = os.path.join(
                getattr(self.base_config, 'fund_path', 'data/fund-in-candle-csv'),
                'cache', 'fund_data_with_factors_bayesian.h5'
            )
            if os.path.exists(bayesian_hdf_path):
                # === 贝叶斯缓存一致性检查 ===
                should_recompute = self._check_bayesian_cache_consistency(bayesian_hdf_path)

                if should_recompute:
                    logger.warning("[断点续传] 贝叶斯缓存与当前配置不一致，需要重新预计算因子")
                    self._precalculate_factors()
                else:
                    logger.info("[断点续传] 检测到已有的贝叶斯缓存，跳过因子预计算")
                    # 直接从缓存加载 fund_data 到内存
                    self.fund_data = load_from_hdf(bayesian_hdf_path)
                    # P1-1: 续传分支也需设置 DatetimeIndex，否则回测走 O(n) 慢路径
                    optimize_fund_data_index(self.fund_data)
                    logger.info(f"[断点续传] 已从缓存加载 {len(self.fund_data)} 只基金数据")

                # 恢复历史 trial 结果
                study = optuna.load_study(
                    study_name='fund_rotation_bayesian',
                    storage=storage,
                )
                restored = self._restore_trial_results(study)
                if restored == 0 and completed > 0:
                    logger.warning(
                        f"旧版 SQLite 库中有 {completed} 个 trials 但无法恢复回测指标，"
                        f"建议删除 {db_path} 后重新运行"
                    )
            else:
                # 缓存丢失，需要重新预计算
                logger.warning("[断点续传] 贝叶斯缓存丢失，需要重新预计算因子")
                self._precalculate_factors()
                study = optuna.load_study(
                    study_name='fund_rotation_bayesian',
                    storage=storage,
                )
                restored = self._restore_trial_results(study)
        else:
            # 重新开始或首次运行：预计算因子
            self._precalculate_factors()

            # 创建新 study
            sampler = TPESampler(seed=42)
            study = optuna.create_study(
                direction=OPTIMIZATION_DIRECTION,
                sampler=sampler,
                study_name='fund_rotation_bayesian',
                storage=storage,
                load_if_exists=True,
            )
            logger.info(f"[新 Study] SQLite 存储: {db_path}")

        # 恢复 fund_data（如果预计算后被释放了）
        if self.fund_data is None:
            bayesian_hdf_path = os.path.join(
                getattr(self.base_config, 'fund_path', 'data/fund-in-candle-csv'),
                'cache', 'fund_data_with_factors_bayesian.h5'
            )
            if os.path.exists(bayesian_hdf_path):
                self.fund_data = load_from_hdf(bayesian_hdf_path)
                # P1-1: 续传分支也需设置 DatetimeIndex，否则回测走 O(n) 慢路径
                optimize_fund_data_index(self.fund_data)

        # catch=(Exception,): 单个 trial 失败时记录为 failed 而非终止整个优化
        # show_progress_bar: UI/非 TTY 模式下关闭 tqdm 进度条，避免 I/O 阻塞
        is_ui_or_non_tty = os.environ.get('TOOL_UI_MODE', '') == '1' or not sys.stdin.isatty()
        logger.info(f"开始贝叶斯优化迭代（n_trials={n_trials}, n_jobs={N_JOBS}）...")

        # 修复 C-4: 接入 Optuna callback，每个 trial 完成后更新 _progress
        # 原实现：BayesianProgress 类已定义 update() 方法，但整个优化流程从不调用，
        # 导致 UI 进度条永远显示"正在准备数据..."，用户误以为卡死。
        def _progress_callback(study, trial):
            try:
                completed = len([t for t in study.trials
                                 if t.state == optuna.trial.TrialState.COMPLETE])
                best = study.best_value if study.best_trial is not None else None
                _progress.update(current=completed, total=n_trials, best_value=best)
            except Exception:
                pass  # 进度更新失败不应影响优化主流程

        # 优化开始前先初始化进度
        _progress.update(current=0, total=n_trials, best_value=None)

        study.optimize(self._objective, n_trials=n_trials, n_jobs=N_JOBS,
                       callbacks=[_progress_callback],
                       show_progress_bar=not is_ui_or_non_tty, catch=(Exception,))

        # 优化完成后更新进度为 100%
        # C10 修复: study.best_trial 在无完成 trial 时抛 RuntimeError 而非返回 None
        try:
            best_val = study.best_value if study.best_trial is not None else None
        except RuntimeError:
            best_val = None
        _progress.update(current=n_trials, total=n_trials, best_value=best_val)

        self.study = study

        logger.info("\n" + "=" * 80)
        logger.info("贝叶斯优化完成")
        logger.info("=" * 80)

        # C10 修复: 检查是否有已完成的 trial，避免 study.best_value 在无完成 trial 时抛 RuntimeError
        # 原 bug: 用户立即点"停止"或 stop_event 在第一个 trial 完成前终止时，
        # study.best_value 抛 RuntimeError 导致 optimize() 异常退出
        completed_trials = [t for t in study.trials
                            if t.state == optuna.trial.TrialState.COMPLETE]
        if not completed_trials:
            logger.warning("无已完成的 trial，跳过最优结果输出")
            return study

        logger.info(f"最优 Trial #{study.best_trial.number}")
        logger.info(f"最优 {OPTIMIZATION_TARGET}: {study.best_value:.4f}")
        logger.info("最优参数:")
        for k, v in study.best_params.items():
            logger.info(f"  {k}: {v}")

        return study

    def save_results(self):
        if not self.trial_results:
            logger.info("没有结果可保存")
            return

        timestamp = datetime.now().strftime('%Y%m%d_%H%M%S')

        all_data = []
        for r in self.trial_results:
            row = {
                'trial_number': r.get('trial_number', 0),
                'cumulative_net_value': r['cumulative_net_value'],
                'annual_return': r['annual_return'],
                'max_drawdown': r['max_drawdown'],
                'sharpe_ratio': r['sharpe_ratio'],
                'win_rate': r['win_rate'],
                'profit_loss_ratio': r['profit_loss_ratio'],
                'score': r['score'],
            }
            for k, v in r['params'].items():
                if k not in ('screening_factors', 'pre_filter_factors', 'post_filter_factors'):
                    row[k] = v
                else:
                    row[k] = str(v)
            all_data.append(row)

        df = pd.DataFrame(all_data)
        df = df.sort_values(OPTIMIZATION_TARGET, ascending=(OPTIMIZATION_DIRECTION == 'minimize')).reset_index(drop=True)

        csv_path = os.path.join(OUTPUT_DIR, f'bayesian_results_{timestamp}.csv')
        df.to_csv(csv_path, index=False, encoding='utf-8-sig')
        logger.info(f"所有结果已保存: {csv_path}")

        top10_path = os.path.join(OUTPUT_DIR, f'bayesian_top10_{timestamp}.csv')
        df.head(10).to_csv(top10_path, index=False, encoding='utf-8-sig')
        logger.info(f"Top 10 结果已保存: {top10_path}")

        if self.study:
            best_params_path = os.path.join(OUTPUT_DIR, f'bayesian_best_params_{timestamp}.txt')
            with open(best_params_path, 'w', encoding='utf-8') as f:
                f.write("=" * 80 + "\n")
                f.write("贝叶斯优化最优参数报告\n")
                f.write("=" * 80 + "\n\n")
                f.write(f"生成时间: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}\n")
                f.write(f"优化目标: {OPTIMIZATION_TARGET}\n")
                f.write(f"最优值: {self.study.best_value:.4f}\n")
                f.write(f"总试验次数: {len(self.trial_results)}\n\n")

                f.write("-" * 80 + "\n")
                f.write("最优参数\n")
                f.write("-" * 80 + "\n")
                for k, v in self.study.best_params.items():
                    f.write(f"  {k}: {v}\n")

                best_trial_result = None
                for r in self.trial_results:
                    if r.get('trial_number') == self.study.best_trial.number:
                        best_trial_result = r
                        break

                if best_trial_result:
                    f.write("\n" + "-" * 80 + "\n")
                    f.write("最优回测指标\n")
                    f.write("-" * 80 + "\n")
                    f.write(f"  累计净值: {best_trial_result['cumulative_net_value']:.4f}\n")
                    f.write(f"  年化收益率: {best_trial_result['annual_return']:.2f}%\n")
                    f.write(f"  最大回撤: {best_trial_result['max_drawdown']:.2f}%\n")
                    f.write(f"  夏普比率: {best_trial_result['sharpe_ratio']:.4f}\n")
                    f.write(f"  胜率: {best_trial_result['win_rate']:.2f}%\n")
                    f.write(f"  盈亏收益比: {best_trial_result['profit_loss_ratio']:.2f}\n")
                    f.write(f"  综合评分: {best_trial_result['score']:.4f}\n")

                f.write("\n" + "-" * 80 + "\n")
                f.write("Top 10 参数组合\n")
                f.write("-" * 80 + "\n")
                for i, row in df.head(10).iterrows():
                    f.write(f"\n排名 {i + 1}:\n")
                    for col in df.columns:
                        f.write(f"  {col}: {row[col]}\n")

            logger.info(f"最优参数报告已保存: {best_params_path}")

        return csv_path

    def generate_optuna_plots(self):
        if not self.study:
            logger.info("没有优化结果，无法生成图表")
            return
        # m25 修复: 检查 trial 数量，空 study 无法生成图表
        if len(self.study.trials) == 0:
            logger.info("没有完成的 trial，无法生成图表")
            return

        timestamp = datetime.now().strftime('%Y%m%d_%H%M%S')

        try:
            # optuna.visualization.* 内部依赖 plotly；缺失时其调用会抛异常被外层 except 捕获。
            fig_history = optuna.visualization.plot_optimization_history(self.study)
            history_path = os.path.join(OUTPUT_DIR, f'optuna_history_{timestamp}.html')
            fig_history.write_html(history_path)
            logger.info(f"优化历史图已保存: {history_path}")

            if len(self.study.trials) > 1:
                try:
                    fig_importance = optuna.visualization.plot_param_importances(self.study)
                    importance_path = os.path.join(OUTPUT_DIR, f'optuna_importance_{timestamp}.html')
                    fig_importance.write_html(importance_path)
                    logger.info(f"参数重要性图已保存: {importance_path}")
                except Exception:
                    logger.warning("参数重要性图生成失败（可能试验次数不足）")

            try:
                fig_slice = optuna.visualization.plot_slice(self.study)
                slice_path = os.path.join(OUTPUT_DIR, f'optuna_slice_{timestamp}.html')
                fig_slice.write_html(slice_path)
                logger.info(f"参数关系图已保存: {slice_path}")
            except Exception:
                logger.warning("参数关系图生成失败")

            try:
                fig_parallel = optuna.visualization.plot_parallel_coordinate(self.study)
                parallel_path = os.path.join(OUTPUT_DIR, f'optuna_parallel_{timestamp}.html')
                fig_parallel.write_html(parallel_path)
                logger.info(f"平行坐标图已保存: {parallel_path}")
            except Exception:
                logger.warning("平行坐标图生成失败")

        except ImportError:
            logger.warning("缺少 plotly 库，无法生成交互式图表。安装: pip install plotly")


def _build_run_config():
    """构建 tool4 的运行参数配置（供 checkpoint 保存）"""
    run_config = {
        "mode": "unified" if USE_UNIFIED_FACTOR_SPACE else "old",
        "n_trials": N_TRIALS,
        "n_jobs": N_JOBS,
        "output_dir": OUTPUT_DIR,
        "search_space": SEARCH_SPACE,
    }

    if USE_UNIFIED_FACTOR_SPACE:
        run_config.update({
            "unified_factor_space": UNIFIED_FACTOR_SPACE,
            "unified_sf_enabled": UNIFIED_SF_ENABLED,
            "unified_pf_enabled": UNIFIED_PF_ENABLED,
            "unified_postf_enabled": UNIFIED_POSTF_ENABLED,
            "unified_sf_enable": UNIFIED_SF_ENABLE,
            "unified_pf_enable": UNIFIED_PF_ENABLE,
            "unified_postf_enable": UNIFIED_POSTF_ENABLE,
            "unified_sf_mode": UNIFIED_SF_MODE,
            "unified_pf_mode": UNIFIED_PF_MODE,
            "unified_postf_mode": UNIFIED_POSTF_MODE,
            "unified_sf_ascending_choices": UNIFIED_SF_ASCENDING_CHOICES,
            "unified_sf_weight_range": UNIFIED_SF_WEIGHT_RANGE,
            "unified_pf_rule_choices": UNIFIED_PF_RULE_CHOICES,
            "unified_pf_keep_choices": UNIFIED_PF_KEEP_CHOICES,
            "unified_postf_rule_choices": UNIFIED_POSTF_RULE_CHOICES,
            "unified_postf_keep_choices": UNIFIED_POSTF_KEEP_CHOICES,
            "sf_combination_count_range": SF_COMBINATION_COUNT_RANGE,
            "pf_combination_count_range": PF_COMBINATION_COUNT_RANGE,
            "postf_combination_count_range": POSTF_COMBINATION_COUNT_RANGE,
        })
    else:
        run_config.update({
            "screening_factor_space": SCREENING_FACTOR_SPACE,
            "pre_filter_space": PRE_FILTER_SPACE,
            "post_filter_space": POST_FILTER_SPACE,
            "sf_combination_count_range": SF_COMBINATION_COUNT_RANGE,
        })

    return run_config


def _save_run_config(ckpt_path=None):
    """保存运行参数配置到 checkpoint"""
    try:
        from tools.checkpoint_manager import CheckpointManager

        if ckpt_path is None:
            ckpt_dir = os.path.join(OUTPUT_DIR, "checkpoint")
            os.makedirs(ckpt_dir, exist_ok=True)
            ckpt_path = os.path.join(ckpt_dir, "tool4_checkpoint.json")

        run_config = _build_run_config()
        task_signature = _build_cache_fingerprint_config()
        ckpt = CheckpointManager(ckpt_path, task_signature=str(task_signature))
        ckpt.set_run_config(run_config)
        logger.info(f"💾 运行参数配置已保存到 checkpoint: {ckpt_path}")
        return ckpt
    except Exception as e:
        logger.warning(f"保存 checkpoint 失败: {e}")
        return None


def main():
    logger.info("=" * 80)
    logger.info("贝叶斯优化参数搜索程序 (Optuna)")
    logger.info("=" * 80)

    # 保存运行参数配置（供 UI 下次复用）
    _save_run_config()

    optimizer = BayesianOptimizer(config)
    optimizer.optimize()
    optimizer.save_results()
    optimizer.generate_optuna_plots()

    logger.info("\n" + "=" * 80)
    logger.info("全部完成！")
    logger.info("=" * 80)


if __name__ == '__main__':
    main()
