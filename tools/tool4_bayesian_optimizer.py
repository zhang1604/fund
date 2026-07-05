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
from datetime import datetime
from pathlib import Path
from tqdm import tqdm
import warnings

warnings.filterwarnings('ignore')

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import config
from program.step1_prepare_data import prepare_data
from program.step2_calculate_factors import calc_factors, factor_calculation, pre_filter, post_filtering, daily_change
from program.step3_select_fund import load_from_hdf, calculate_capital_growth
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
        pass
    import gc
    gc.collect()


# ====================================================================================================
# 优化参数配置
# ====================================================================================================

PROGRAM_NAME = 'bayesian_test'
OUTPUT_DIR = f'data\\参数调优结果\\{PROGRAM_NAME}'
os.makedirs(OUTPUT_DIR, exist_ok=True)

N_TRIALS = 151  # 贝叶斯优化迭代次数，次数越多搜索越充分但耗时越长
N_JOBS = 1      # 并行 trial 数量（设为 >1 可加速，但需注意 HDF 文件并发读取问题）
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

_SF_COMBINATIONS = None  # 缓存筛选因子组合，避免重复计算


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

    组合总数上限为 120，超过时截断并打印警告。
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

        if len(combos) >= 120:
            logger.warning(
                f"筛选因子组合数已达 {len(combos)} 上限，"
                f"截断至 120（当前 k={k}）"
            )
            combos = combos[:120]
            break

    logger.info(
        f"筛选因子组合: {len(infos)} 个启用因子, "
        f"组合数量范围 {SF_COMBINATION_COUNT_RANGE}, "
        f"共 {len(combos)} 种组合"
    )

    _SF_COMBINATIONS = combos
    return combos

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
   'Alpha_001': (10, 61, 10),
    'Alpha_002': (10, 61, 10),
    'Alpha_003': (10, 61, 10),
    'Alpha_004': (10, 61, 10),
    'Alpha_005': (10, 61, 10),
    'Alpha_006': (10, 61, 10),
    'Alpha_007': (10, 61, 10),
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
        logger.info(f"成功加载 {len(self.fund_data)} 只基金的数据")

    def _precalculate_factors(self):
        """预计算搜索空间内所有可能的因子参数，避免回测时因子列缺失"""
        logger.info("\n" + "=" * 80)
        logger.info("预计算搜索空间内的因子参数")
        logger.info("=" * 80)

        fund_path = getattr(self.base_config, 'fund_path', 'data/fund-in-candle-csv')
        temp_hdf_path = os.path.join(fund_path, 'cache', 'fund_data_with_factors_bayesian.h5')
        main_cache_path = os.path.join(fund_path, 'cache', 'fund_data_with_factors.h5')

        # 修复 P0-1: 贝叶斯缓存新鲜度校验。
        # 主缓存（fund_data_with_factors.h5）较新或 SCREENING_FACTOR_SPACE 变更时，
        # 贝叶斯缓存视为过期，强制重新预计算，避免迭代结果与回测结果不一致。
        sf_fingerprint = compute_config_fingerprint(SCREENING_FACTOR_SPACE)

        if not is_hdf_cache_stale(temp_hdf_path, main_cache_path, sf_fingerprint):
            logger.info(
                f"  发现有效贝叶斯缓存 ({os.path.getsize(temp_hdf_path) / 1024 / 1024:.1f} MB)，直接复用"
            )
            self.fund_data = load_from_hdf(temp_hdf_path)
            logger.info(f"  成功加载 {len(self.fund_data)} 只基金的预计算因子数据")

            # 性能优化: 为每只基金设置 date 为 DatetimeIndex（保留 date 列），
            # 让 calculate_capital_growth 中的调仓日过滤能用 searchsorted (O(log n))
            for symbol, df in self.fund_data.items():
                if 'date' in df.columns and not isinstance(df.index, pd.DatetimeIndex):
                    df = df.copy()
                    df['date'] = pd.to_datetime(df['date'])
                    df = df.sort_values('date').set_index('date', drop=False)
                    self.fund_data[symbol] = df
            logger.info(f"因子预计算完成（缓存复用），内存保留 {len(self.fund_data)} 只基金数据（已建立 date 索引）")
            return

        if os.path.exists(temp_hdf_path):
            logger.info("  贝叶斯缓存已过期（主缓存更新或搜索空间变更），将重新预计算")
            invalidate_hdf_cache(temp_hdf_path)
        else:
            logger.info("  未找到贝叶斯缓存，将从源数据重新预计算因子")

        # 构建当前搜索空间所需的全部因子列名
        required_cols = set()
        for factor_name, space in SCREENING_FACTOR_SPACE.items():
            if isinstance(space, tuple):
                if len(space) == 2:
                    param_low, param_high = space
                    param_list = list(range(param_low, param_high + 1))
                else:
                    param_low, param_high, step = space
                    param_list = list(range(param_low, param_high + 1, step))
            elif space.get('enable', DEFAULT_SF_ENABLE):
                pr = space.get('param_range', (10, 40))
                if len(pr) == 2:
                    param_low, param_high = pr
                    param_list = list(range(param_low, param_high + 1))
                else:
                    param_low, param_high, step = pr
                    param_list = list(range(param_low, param_high + 1, step))
            else:
                continue
            for param in param_list:
                required_cols.add(f'{factor_name}_{param}')

        factors_to_calc = []

        for factor_name, space in SCREENING_FACTOR_SPACE.items():
            if isinstance(space, tuple):
                if len(space) == 2:
                    param_low, param_high = space
                    param_list = list(range(param_low, param_high + 1))
                else:
                    param_low, param_high, step = space
                    param_list = list(range(param_low, param_high + 1, step))
            elif space.get('enable', DEFAULT_SF_ENABLE):
                pr = space.get('param_range', (10, 40))
                if len(pr) == 2:
                    param_low, param_high = pr
                    param_list = list(range(param_low, param_high + 1))
                else:
                    param_low, param_high, step = pr
                    param_list = list(range(param_low, param_high + 1, step))
            else:
                continue
            factors_to_calc.append(('screening', factor_name, param_list))

        for factor_name, space in PRE_FILTER_SPACE.items():
            if space.get('enable', False):
                factors_to_calc.append(('pre_filter', factor_name, space['param_choices']))

        for factor_name, space in POST_FILTER_SPACE.items():
            if space.get('enable', False):
                factors_to_calc.append(('post_filter', factor_name, space['param_choices']))

        if not factors_to_calc:
            logger.info("没有需要预计算的因子")
            return

        # 确保 daily_change 列存在（与主流程 calc_factors 保持一致）
        for symbol, df in self.fund_data.items():
            if 'daily_change' not in df.columns:
                self.fund_data[symbol] = daily_change(df)

        for factor_type, factor_name, param_list in factors_to_calc:
            logger.info(f"  {factor_name}: 强制重新计算 {len(param_list)} 个参数 {param_list}")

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
                        df[col_name] = df[col_name].fillna(0)
                    except Exception as e:
                        logging.getLogger('fund_rotation').exception(
                            "计算因子 %s (param=%s) 失败: %s", factor_name, param, e
                        )
                self.fund_data[symbol] = df

        self._save_precalculated_factors()

        # 性能优化: 为每只基金设置 date 为 DatetimeIndex（保留 date 列），
        # 让 calculate_capital_growth 中的调仓日过滤能用 searchsorted (O(log n)) 替代
        # df[df['date'] < date] 的 O(n) 全扫描 + 不必要的 .copy()
        for symbol, df in self.fund_data.items():
            if 'date' in df.columns and not isinstance(df.index, pd.DatetimeIndex):
                df = df.copy()
                df['date'] = pd.to_datetime(df['date'])
                df = df.sort_values('date').set_index('date', drop=False)
                self.fund_data[symbol] = df
        logger.info(f"因子预计算完成，内存保留 {len(self.fund_data)} 只基金数据（已建立 date 索引）")

    def _save_precalculated_factors(self):
        """将预计算的因子数据保存到临时HDF文件"""
        fund_path = getattr(self.base_config, 'fund_path', 'data/fund-in-candle-csv')
        cache_dir = os.path.join(fund_path, 'cache')
        os.makedirs(cache_dir, exist_ok=True)
        temp_hdf_path = os.path.join(cache_dir, 'fund_data_with_factors_bayesian.h5')

        # 与 calc_factors 保持一致：删除所有基于未来数据的派生列，防止未来函数泄漏
        future_columns = ['下周期每天涨跌幅', '下日_开盘买入涨跌幅', '下日_是否交易', '下日_开盘涨停']

        logger.info(f"保存预计算因子数据到: {temp_hdf_path}")
        try:
            with pd.HDFStore(temp_hdf_path, mode='w', complevel=9, complib='blosc') as store:
                for symbol, df in self.fund_data.items():
                    df_clean = df.drop(columns=[c for c in future_columns if c in df.columns])
                    store.put(str(symbol), df_clean, format='table')
            logger.info("预计算因子数据已保存")

            # 修复 P0-3: 写入缓存 meta，供下次 _precalculate_factors 校验新鲜度。
            # source=主缓存 mtime + fingerprint=SCREENING_FACTOR_SPACE，任一变更即失效。
            main_cache_path = os.path.join(fund_path, 'cache', 'fund_data_with_factors.h5')
            write_hdf_cache_meta(
                temp_hdf_path,
                main_cache_path,
                compute_config_fingerprint(SCREENING_FACTOR_SPACE),
            )
        except Exception as e:
            logger.error(f"保存预计算因子数据失败: {e}")

    def _create_temp_config(self, trial_params):
        class TempConfig:
            pass

        tc = TempConfig()
        tc.holding_period = trial_params.get('holding_period', self.base_config.holding_period)
        tc.max_holding_count = trial_params.get('max_holding_count', self.base_config.max_holding_count)
        tc.reallocate_funds = trial_params.get('reallocate_funds', self.base_config.reallocate_funds)
        tc.offset_list = [trial_params.get('offset', self.base_config.offset_list[0] if self.base_config.offset_list else 0)]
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

        # === 性能优化: 列裁剪 ===
        # 贝叶斯缓存每只基金含 ~1120 个因子列，但单个 trial 只需 5-8 列。
        # 裁剪后避免调仓热循环中每次 .copy() 复制 1120 列的开销。
        needed_cols = {'date', 'close'}

        for factor_info in trial_params.get('screening_factors', []):
            fn, _, fp, _ = factor_info
            needed_cols.add(f'{fn}_{fp}' if fp is not None and fp != 0 else fn)

        for factor_info in trial_params.get('pre_filter_factors', []):
            fn, fp, _, _ = factor_info
            needed_cols.add(f'{fn}_{fp}' if fp is not None and fp != 0 else fn)

        for factor_info in trial_params.get('post_filter_factors', []):
            fn, fp, _, _ = factor_info
            needed_cols.add(f'{fn}_{fp}' if fp is not None and fp != 0 else fn)

        if self.fund_data:
            sample_df = next(iter(self.fund_data.values()))
            if 'name' in sample_df.columns:
                needed_cols.add('name')

        slim_fund_data = {}
        for symbol, df in self.fund_data.items():
            available = [c for c in needed_cols if c in df.columns]
            if available:
                slim_fund_data[symbol] = df[available]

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

            if eval_result['max_drawdown'] != 0:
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

        except Exception as e:
            logger.debug(f"  回测失败: {str(e)}")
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

        # 筛选因子
        enabled_sf_names = {k for k, v in SCREENING_FACTOR_SPACE.items() if _is_sf_enabled(v)}
        base_screening = self.base_config.factor_config.get('screening_factors', [])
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
        # 非交互式环境（stdin 不是 TTY 或 BAYESIAN_FORCE_RESTART=1）自动选择继续优化
        # 避免后台运行时卡死在 input()
        import sys as _sys
        if not _sys.stdin.isatty() or os.environ.get('BAYESIAN_FORCE_RESTART', '') == '1':
            logger.info(
                f"检测到非交互式环境，自动选择继续优化 "
                f"(已完成 {completed} trials, 剩余 {remaining} trials)"
            )
            return 'resume'

        print("\n" + "=" * 80)
        print(f"检测到断点续传数据: {db_path}")
        print(f"  已完成: {completed} trials")
        if remaining > 0:
            print(f"  剩余:   {remaining} trials")
        else:
            print(f"  状态:   已全部完成")
        print("=" * 80)

        options = [
            ('resume', '继续优化（保留历史数据）'),
        ]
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

    def _check_bayesian_cache_consistency(self, bayesian_hdf_path):
        """
        检查贝叶斯缓存与当前配置的一致性

        检查项：
        1. 基金数量是否一致
        2. 日期范围是否一致（与 config.backtest_time_config 对比）
        3. 所需因子列是否存在于缓存中

        Returns:
            bool: True = 需要重新预计算，False = 缓存可用
        """
        try:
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
                cache_min_date = sample_df['date'].min()
                cache_max_date = sample_df['date'].max()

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

            logger.info(f"[缓存检查] 贝叶斯缓存一致性检查通过")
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
        params = self._suggest_params(trial)

        # 静默运行回测（所有 stdout 输出重定向丢弃）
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
        # 修复: 筛选因子名称过滤条件改为同时匹配 tuple 和 dict 类型
        sf_names = {k for k, v in SCREENING_FACTOR_SPACE.items()
                    if isinstance(v, tuple) or (isinstance(v, dict) and v.get('enable', False))}
        sf_str = ', '.join([f"{f[0]}({f[2]},{f[3]})" for f in params.get('screening_factors', [])
                           if f[0] in sf_names])
        logger.info(
            f"Trial #{trial.number:3d} | "
            f"{OPTIMIZATION_TARGET}={target_value:.4f} | "
            f"净值={result['cumulative_net_value']:.2f} | "
            f"年化={result['annual_return']:.2f}% | "
            f"回撤={result['max_drawdown']:.2f}% | "
            f"夏普={result['sharpe_ratio']:.2f} | "
            f"周期={params.get('holding_period', '-')} | "
            f"持仓={params.get('max_holding_count', '-')} | "
            f"偏移={params.get('offset', '-')}"
            f"{' | 因子=' + sf_str if sf_str else ''}"
        )

        return target_value

    def optimize(self, n_trials=None):
        n_trials = n_trials or N_TRIALS

        logger.info("\n" + "=" * 80)
        logger.info("贝叶斯优化参数搜索 (Optuna TPE)")
        logger.info("=" * 80)

        enabled_params = [k for k, v in SEARCH_SPACE.items() if v.get('enable', False)]
        enabled_sf = [k for k, v in SCREENING_FACTOR_SPACE.items() if isinstance(v, tuple) or v.get('enable', False)]
        enabled_pf = [k for k, v in PRE_FILTER_SPACE.items() if v.get('enable', False)]
        enabled_postf = [k for k, v in POST_FILTER_SPACE.items() if v.get('enable', False)]

        logger.info(f"优化目标: {OPTIMIZATION_TARGET} ({OPTIMIZATION_DIRECTION})")
        logger.info(f"搜索次数: {n_trials}")
        logger.info(f"并行度: {N_JOBS}")
        logger.info(f"基础参数搜索: {enabled_params}")
        logger.info(f"筛选因子搜索: {enabled_sf}")
        logger.info(f"前置过滤搜索: {enabled_pf}")
        logger.info(f"后置过滤搜索: {enabled_postf}")
        logger.info("=" * 80)

        # SQLite 持久化存储，支持断点续传（放在因子预计算之前）
        db_path = os.path.join(OUTPUT_DIR, 'bayesian_study.db')
        storage = f'sqlite:///{db_path}'

        # 环境变量 BAYESIAN_FORCE_RESTART=1 时强制删除旧 DB，全新运行
        if os.environ.get('BAYESIAN_FORCE_RESTART', '') == '1':
            if os.path.exists(db_path):
                logger.info(f"强制重启模式：删除旧 DB: {db_path}")
                os.remove(db_path)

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

            # === 搜索空间一致性检查 ===
            # 如果参数分布变化（如因子组合数变化），续传会报错，需要提示用户
            if completed > 0:
                current_combos = _build_sf_combinations()
                current_combo_count = len(current_combos)

                # 获取第一个 trial 的 sf_combo 参数分布
                first_trial = study.trials[0]
                sf_combo_dist = first_trial.distributions.get('sf_combo', None)
                if sf_combo_dist is not None:
                    old_combo_count = len(sf_combo_dist.choices)
                    if old_combo_count != current_combo_count:
                        logger.warning(
                            f"搜索空间不一致: 旧 study 中 sf_combo 有 {old_combo_count} 种组合，"
                            f"当前有 {current_combo_count} 种组合。"
                            f"这通常是因为修改了因子配置。"
                        )
                        choice = self._prompt_resume(
                            db_path, completed, remaining,
                            extra_options=[('restart', '删除历史，使用新搜索空间重新优化')]
                        )
                        if choice == 'resume':
                            logger.warning("继续续传可能会报错，建议选择重新开始")
                        elif choice == 'restart':
                            _close_study_storage(study)
                            os.remove(db_path)
                            logger.info(f"已删除旧库: {db_path}")
                            raise _RestartStudy()
                        else:
                            logger.info("用户取消运行")
                            self.study = study
                            return study

            if remaining <= 0:
                logger.info(f"Study 已完成 {completed} trials（>= 目标 {n_trials}）")
                # 已完成，询问是否重新开始
                choice = self._prompt_resume(
                    db_path, completed, remaining,
                    extra_options=[('restart', '删除历史，从头重新优化')]
                )
                if choice == 'resume':
                    self._restore_trial_results(study)
                    self.study = study
                    return study
                elif choice == 'restart':
                    _close_study_storage(study)
                    os.remove(db_path)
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
                    logger.info(f"[断点续传] 已完成 {completed} trials，还需 {remaining} trials")
                    resume_decision = 'resume'
                    n_trials = remaining
                elif choice == 'restart':
                    _close_study_storage(study)
                    os.remove(db_path)
                    logger.info(f"已删除旧库，从头开始: {db_path}")
                    raise _RestartStudy()
                else:
                    logger.info("用户取消运行")
                    self.study = study
                    return study
        except _RestartStudy:
            resume_decision = 'restart'
        except Exception:
            # 首次运行或其他错误：创建新 study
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
                    logger.info(f"[断点续传] 检测到已有的贝叶斯缓存，跳过因子预计算")
                    # 直接从缓存加载 fund_data 到内存
                    self.fund_data = load_from_hdf(bayesian_hdf_path)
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

        # catch=(Exception,): 单个 trial 失败时记录为 failed 而非终止整个优化
        study.optimize(self._objective, n_trials=n_trials, n_jobs=N_JOBS,
                       show_progress_bar=True, catch=(Exception,))

        self.study = study

        logger.info("\n" + "=" * 80)
        logger.info("贝叶斯优化完成")
        logger.info("=" * 80)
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

        timestamp = datetime.now().strftime('%Y%m%d_%H%M%S')

        try:
            import plotly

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


def main():
    logger.info("=" * 80)
    logger.info("贝叶斯优化参数搜索程序 (Optuna)")
    logger.info("=" * 80)

    optimizer = BayesianOptimizer(config)
    study = optimizer.optimize()
    optimizer.save_results()
    optimizer.generate_optuna_plots()

    logger.info("\n" + "=" * 80)
    logger.info("全部完成！")
    logger.info("=" * 80)


if __name__ == '__main__':
    main()
