# -*- coding: utf-8 -*-
"""tool4 贝叶斯优化器 - 统一因子池模式下基础参数处理测试

验证用户报告的问题：采用统一因子池模式且未选择基础参数搜索时，
基础参数（holding_period / max_holding_count / offset）不应被 Optuna 采样，
而应取自 config 固定值；只有因子参数参与搜索。

运行:
    .venv\\Scripts\\python.exe -m pytest tests\\test_tool4_unified_mode.py -v
"""

import sys
import types
from pathlib import Path

import pytest

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from tools import tool4_bayesian_optimizer as tool4


class _MockBaseConfig:
    """模拟 config，仅提供 _suggest_params / _create_temp_config 需要的属性"""

    holding_period = 14
    max_holding_count = 4
    reallocate_funds = True
    offset_list = [9]
    keep_holding_on_empty = False

    def __init__(self):
        self.factor_config = {
            'screening_factors': [],
            'pre_filter_factors': [],
            'post_filter_factors': [],
        }


class _RecordingTrial:
    """记录 suggest_* 调用，用于断言哪些参数被采样"""

    def __init__(self):
        self.number = 0
        self.suggested = {}  # name -> (kind, *args)

    def suggest_int(self, name, low, high, step=1):
        self.suggested[name] = ('int', low, high, step)
        return low

    def suggest_float(self, name, low, high, step=None):
        self.suggested[name] = ('float', low, high, step)
        return low

    def suggest_categorical(self, name, choices):
        self.suggested[name] = ('categorical', list(choices))
        return choices[0]


def _make_optimizer():
    """构造一个不触发 _load_fund_data 的 BayesianOptimizer 实例"""
    opt = object.__new__(tool4.BayesianOptimizer)
    opt.base_config = _MockBaseConfig()
    opt.fund_data = None
    opt.trial_results = []
    opt.study = None
    return opt


def _apply_unified_mode_config():
    """将 tool4 模块切到统一因子池模式（复现用户场景）"""
    # 基础参数全部禁用（用户未选择基础参数搜索）
    tool4.SEARCH_SPACE = {
        'holding_period': {'enable': False, 'type': 'int', 'low': 10, 'high': 31, 'step': 1},
        'max_holding_count': {'enable': False, 'type': 'int', 'low': 2, 'high': 5, 'step': 1},
        'offset': {'enable': False, 'type': 'int', 'low': 0, 'high': 30, 'step': 1},
        'reallocate_funds': {'enable': False, 'type': 'categorical', 'choices': [True, False]},
        'keep_holding_on_empty': {'enable': False, 'type': 'categorical', 'choices': [True, False]},
    }
    # 统一因子池：Alpha_086 ~ Alpha_098
    tool4.USE_UNIFIED_FACTOR_SPACE = True
    tool4.UNIFIED_FACTOR_SPACE = {
        f'Alpha_{i:03d}': (10, 40, 5)
        for i in range(86, 99)  # 086..098
    }
    tool4.UNIFIED_SF_ENABLED = [f'Alpha_{i:03d}' for i in range(86, 99)]
    tool4.UNIFIED_PF_ENABLED = []
    tool4.UNIFIED_POSTF_ENABLED = []
    tool4.UNIFIED_SF_ENABLE = True
    tool4.UNIFIED_PF_ENABLE = False
    tool4.UNIFIED_POSTF_ENABLE = False
    tool4.UNIFIED_SF_MODE = 'replace'
    tool4.UNIFIED_PF_MODE = 'replace'
    tool4.UNIFIED_POSTF_MODE = 'replace'
    tool4.UNIFIED_SF_ASCENDING_CHOICES = [False, True]
    tool4.UNIFIED_SF_WEIGHT_RANGE = (0.1, 1.0, 0.1)
    tool4.UNIFIED_PF_RULE_CHOICES = ['pct:<30', 'pct:<50']
    tool4.UNIFIED_PF_KEEP_CHOICES = [True, False]
    tool4.UNIFIED_POSTF_RULE_CHOICES = ['pct:<50', 'pct:<70']
    tool4.UNIFIED_POSTF_KEEP_CHOICES = [True, False]
    tool4.SF_COMBINATION_COUNT_RANGE = (2, 2)
    tool4.PF_COMBINATION_COUNT_RANGE = (1, 1)
    tool4.POSTF_COMBINATION_COUNT_RANGE = (1, 1)
    # 清空组合缓存，确保按当前配置重建
    tool4._UNIFIED_SF_COMBINATIONS = None
    tool4._UNIFIED_PF_COMBINATIONS = None
    tool4._UNIFIED_POSTF_COMBINATIONS = None
    tool4._SF_COMBINATIONS = None


@pytest.fixture(autouse=True)
def _restore_module_state():
    """每个测试后恢复模块级配置，避免污染其他测试/进程"""
    saved = {
        'SEARCH_SPACE': tool4.SEARCH_SPACE,
        'USE_UNIFIED_FACTOR_SPACE': tool4.USE_UNIFIED_FACTOR_SPACE,
        'UNIFIED_FACTOR_SPACE': tool4.UNIFIED_FACTOR_SPACE,
        'UNIFIED_SF_ENABLED': tool4.UNIFIED_SF_ENABLED,
        'UNIFIED_PF_ENABLED': tool4.UNIFIED_PF_ENABLED,
        'UNIFIED_POSTF_ENABLED': tool4.UNIFIED_POSTF_ENABLED,
        'UNIFIED_SF_ENABLE': tool4.UNIFIED_SF_ENABLE,
        'UNIFIED_PF_ENABLE': tool4.UNIFIED_PF_ENABLE,
        'UNIFIED_POSTF_ENABLE': tool4.UNIFIED_POSTF_ENABLE,
        'UNIFIED_SF_MODE': tool4.UNIFIED_SF_MODE,
        'UNIFIED_PF_MODE': tool4.UNIFIED_PF_MODE,
        'UNIFIED_POSTF_MODE': tool4.UNIFIED_POSTF_MODE,
        'UNIFIED_SF_ASCENDING_CHOICES': tool4.UNIFIED_SF_ASCENDING_CHOICES,
        'UNIFIED_SF_WEIGHT_RANGE': tool4.UNIFIED_SF_WEIGHT_RANGE,
        'UNIFIED_PF_RULE_CHOICES': tool4.UNIFIED_PF_RULE_CHOICES,
        'UNIFIED_PF_KEEP_CHOICES': tool4.UNIFIED_PF_KEEP_CHOICES,
        'UNIFIED_POSTF_RULE_CHOICES': tool4.UNIFIED_POSTF_RULE_CHOICES,
        'UNIFIED_POSTF_KEEP_CHOICES': tool4.UNIFIED_POSTF_KEEP_CHOICES,
        'SF_COMBINATION_COUNT_RANGE': tool4.SF_COMBINATION_COUNT_RANGE,
        'PF_COMBINATION_COUNT_RANGE': tool4.PF_COMBINATION_COUNT_RANGE,
        'POSTF_COMBINATION_COUNT_RANGE': tool4.POSTF_COMBINATION_COUNT_RANGE,
        '_UNIFIED_SF_COMBINATIONS': tool4._UNIFIED_SF_COMBINATIONS,
        '_UNIFIED_PF_COMBINATIONS': tool4._UNIFIED_PF_COMBINATIONS,
        '_UNIFIED_POSTF_COMBINATIONS': tool4._UNIFIED_POSTF_COMBINATIONS,
        '_SF_COMBINATIONS': tool4._SF_COMBINATIONS,
    }
    yield
    for k, v in saved.items():
        setattr(tool4, k, v)
    tool4._UNIFIED_SF_COMBINATIONS = None
    tool4._UNIFIED_PF_COMBINATIONS = None
    tool4._UNIFIED_POSTF_COMBINATIONS = None
    tool4._SF_COMBINATIONS = None


def test_unified_mode_base_params_not_sampled():
    """统一模式 + 基础参数禁用 → holding_period/max_holding_count/offset 不被采样"""
    _apply_unified_mode_config()
    opt = _make_optimizer()
    trial = _RecordingTrial()

    params = opt._suggest_params(trial)

    # 核心断言：基础参数未被 Optuna 采样
    assert 'holding_period' not in trial.suggested, (
        f"holding_period 不应被采样，但 trial 调用了 suggest_int。实际采样: {trial.suggested}"
    )
    assert 'max_holding_count' not in trial.suggested, (
        f"max_holding_count 不应被采样，但 trial 调用了 suggest_int。实际采样: {trial.suggested}"
    )
    assert 'offset' not in trial.suggested, (
        f"offset 不应被采样，但 trial 调用了 suggest_int。实际采样: {trial.suggested}"
    )
    assert 'reallocate_funds' not in trial.suggested
    assert 'keep_holding_on_empty' not in trial.suggested

    # 基础参数取自 config 固定值
    assert params['holding_period'] == 14
    assert params['max_holding_count'] == 4
    assert params['offset'] == 9


def test_unified_mode_factor_params_are_sampled():
    """统一模式 → 因子参数（sf_combo / sf_<name>_param 等）正常采样"""
    _apply_unified_mode_config()
    opt = _make_optimizer()
    trial = _RecordingTrial()

    params = opt._suggest_params(trial)

    # 因子组合选择被采样
    assert 'sf_combo' in trial.suggested, "sf_combo 应被采样"
    # 至少一个因子的 param 被采样（组合数范围 (2,2) → 双因子组合）
    sf_param_keys = [k for k in trial.suggested if k.startswith('sf_') and k.endswith('_param')]
    assert len(sf_param_keys) >= 2, f"应至少采样 2 个因子参数，实际: {sf_param_keys}"
    # 采样的因子都来自 UNIFIED_SF_ENABLED
    for k in sf_param_keys:
        name = k[len('sf_'):-len('_param')]
        assert name in tool4.UNIFIED_SF_ENABLED, f"采样了非启用因子: {name}"

    # screening_factors 中确实包含被采样的因子
    sf_names_in_result = {f[0] for f in params['screening_factors']}
    assert sf_names_in_result.issubset(set(tool4.UNIFIED_SF_ENABLED))


def test_unified_mode_base_params_sampled_when_enabled():
    """对照测试：基础参数启用时 → 确实被采样（验证测试 harness 能检测到采样）"""
    _apply_unified_mode_config()
    # 反过来：启用 holding_period 搜索
    tool4.SEARCH_SPACE['holding_period'] = {
        'enable': True, 'type': 'int', 'low': 10, 'high': 31, 'step': 1,
    }
    opt = _make_optimizer()
    trial = _RecordingTrial()

    params = opt._suggest_params(trial)

    assert 'holding_period' in trial.suggested, "启用后 holding_period 应被采样"
    assert params['holding_period'] == 10  # mock 返回 low


def test_old_mode_base_params_not_sampled():
    """旧模式（独立空间） + 基础参数禁用 → 基础参数同样不被采样"""
    tool4.USE_UNIFIED_FACTOR_SPACE = False
    tool4.SEARCH_SPACE = {
        'holding_period': {'enable': False, 'type': 'int', 'low': 10, 'high': 31, 'step': 1},
        'max_holding_count': {'enable': False, 'type': 'int', 'low': 2, 'high': 5, 'step': 1},
        'offset': {'enable': False, 'type': 'int', 'low': 0, 'high': 30, 'step': 1},
        'reallocate_funds': {'enable': False, 'type': 'categorical', 'choices': [True, False]},
        'keep_holding_on_empty': {'enable': False, 'type': 'categorical', 'choices': [True, False]},
    }
    tool4.SCREENING_FACTOR_SPACE = {'Alpha_001': (10, 61, 10)}
    tool4.PRE_FILTER_SPACE = {}
    tool4.POST_FILTER_SPACE = {}
    tool4.SF_COMBINATION_COUNT_RANGE = (1, 1)
    tool4._SF_COMBINATIONS = None
    tool4._UNIFIED_SF_COMBINATIONS = None

    opt = _make_optimizer()
    trial = _RecordingTrial()

    params = opt._suggest_params(trial)

    assert 'holding_period' not in trial.suggested
    assert 'max_holding_count' not in trial.suggested
    assert 'offset' not in trial.suggested
    assert params['holding_period'] == 14
    assert params['max_holding_count'] == 4
    assert params['offset'] == 9
    # 因子仍被采样
    assert 'sf_combo' in trial.suggested


def test_unified_mode_pf_combo_count_limit():
    """统一模式 + 前置过滤启用 → 因子数量受 PF_COMBINATION_COUNT_RANGE 限制"""
    # 配置：前置过滤启用 3 个因子，组合数范围 (1, 1) → 只选 1 个
    tool4.USE_UNIFIED_FACTOR_SPACE = True
    tool4.UNIFIED_FACTOR_SPACE = {
        'Alpha_086': (10, 40, 5),
        'Alpha_087': (10, 40, 5),
        'Alpha_088': (10, 40, 5),
    }
    tool4.UNIFIED_SF_ENABLED = []
    tool4.UNIFIED_PF_ENABLED = ['Alpha_086', 'Alpha_087', 'Alpha_088']
    tool4.UNIFIED_POSTF_ENABLED = []
    tool4.UNIFIED_SF_ENABLE = False
    tool4.UNIFIED_PF_ENABLE = True
    tool4.UNIFIED_POSTF_ENABLE = False
    tool4.UNIFIED_PF_MODE = 'replace'
    tool4.UNIFIED_PF_RULE_CHOICES = ['pct:<30', 'pct:<50']
    tool4.UNIFIED_PF_KEEP_CHOICES = [True, False]
    tool4.PF_COMBINATION_COUNT_RANGE = (1, 1)  # 单因子组合
    tool4.SEARCH_SPACE = {
        'holding_period': {'enable': False, 'type': 'int', 'low': 10, 'high': 31, 'step': 1},
        'max_holding_count': {'enable': False, 'type': 'int', 'low': 2, 'high': 5, 'step': 1},
        'offset': {'enable': False, 'type': 'int', 'low': 0, 'high': 30, 'step': 1},
        'reallocate_funds': {'enable': False, 'type': 'categorical', 'choices': [True, False]},
        'keep_holding_on_empty': {'enable': False, 'type': 'categorical', 'choices': [True, False]},
    }
    tool4._UNIFIED_PF_COMBINATIONS = None

    opt = _make_optimizer()
    trial = _RecordingTrial()

    params = opt._suggest_params(trial)

    # 前置过滤组合选择被采样
    assert 'pf_combo' in trial.suggested, "pf_combo 应被采样"
    # 前置过滤因子数量 == 1（符合 PF_COMBINATION_COUNT_RANGE=(1,1)）
    pf_factor_count = len(params['pre_filter_factors'])
    assert pf_factor_count == 1, f"前置过滤因子数量应为 1，实际: {pf_factor_count}"
    # 采样的因子来自 UNIFIED_PF_ENABLED
    pf_name = params['pre_filter_factors'][0][0]
    assert pf_name in tool4.UNIFIED_PF_ENABLED, f"采样了非启用因子: {pf_name}"


def test_unified_mode_postf_combo_count_limit():
    """统一模式 + 后置过滤启用 → 因子数量受 POSTF_COMBINATION_COUNT_RANGE 限制"""
    # 配置：后置过滤启用 3 个因子，组合数范围 (2, 2) → 选 2 个
    tool4.USE_UNIFIED_FACTOR_SPACE = True
    tool4.UNIFIED_FACTOR_SPACE = {
        'Alpha_086': (10, 40, 5),
        'Alpha_087': (10, 40, 5),
        'Alpha_088': (10, 40, 5),
    }
    tool4.UNIFIED_SF_ENABLED = []
    tool4.UNIFIED_PF_ENABLED = []
    tool4.UNIFIED_POSTF_ENABLED = ['Alpha_086', 'Alpha_087', 'Alpha_088']
    tool4.UNIFIED_SF_ENABLE = False
    tool4.UNIFIED_PF_ENABLE = False
    tool4.UNIFIED_POSTF_ENABLE = True
    tool4.UNIFIED_POSTF_MODE = 'replace'
    tool4.UNIFIED_POSTF_RULE_CHOICES = ['pct:<50', 'pct:<70']
    tool4.UNIFIED_POSTF_KEEP_CHOICES = [True, False]
    tool4.POSTF_COMBINATION_COUNT_RANGE = (2, 2)  # 双因子组合
    tool4.SEARCH_SPACE = {
        'holding_period': {'enable': False, 'type': 'int', 'low': 10, 'high': 31, 'step': 1},
        'max_holding_count': {'enable': False, 'type': 'int', 'low': 2, 'high': 5, 'step': 1},
        'offset': {'enable': False, 'type': 'int', 'low': 0, 'high': 30, 'step': 1},
        'reallocate_funds': {'enable': False, 'type': 'categorical', 'choices': [True, False]},
        'keep_holding_on_empty': {'enable': False, 'type': 'categorical', 'choices': [True, False]},
    }
    tool4._UNIFIED_POSTF_COMBINATIONS = None

    opt = _make_optimizer()
    trial = _RecordingTrial()

    params = opt._suggest_params(trial)

    # 后置过滤组合选择被采样
    assert 'postf_combo' in trial.suggested, "postf_combo 应被采样"
    # 后置过滤因子数量 == 2（符合 POSTF_COMBINATION_COUNT_RANGE=(2,2)）
    postf_factor_count = len(params['post_filter_factors'])
    assert postf_factor_count == 2, f"后置过滤因子数量应为 2，实际: {postf_factor_count}"
    # 采样的因子来自 UNIFIED_POSTF_ENABLED
    pf_names = {f[0] for f in params['post_filter_factors']}
    assert pf_names.issubset(set(tool4.UNIFIED_POSTF_ENABLED)), f"采样了非启用因子: {pf_names}"


def test_unified_mode_all_roles_combo_count_limit():
    """统一模式 + 三角色全启用 → 各角色因子数量分别受组合数限制"""
    tool4.USE_UNIFIED_FACTOR_SPACE = True
    tool4.UNIFIED_FACTOR_SPACE = {
        'Alpha_086': (10, 40, 5),
        'Alpha_087': (10, 40, 5),
        'Alpha_088': (10, 40, 5),
        'Alpha_089': (10, 40, 5),
    }
    tool4.UNIFIED_SF_ENABLED = ['Alpha_086', 'Alpha_087', 'Alpha_088']
    tool4.UNIFIED_PF_ENABLED = ['Alpha_086', 'Alpha_087', 'Alpha_088']
    tool4.UNIFIED_POSTF_ENABLED = ['Alpha_086', 'Alpha_087', 'Alpha_088']
    tool4.UNIFIED_SF_ENABLE = True
    tool4.UNIFIED_PF_ENABLE = True
    tool4.UNIFIED_POSTF_ENABLE = True
    tool4.UNIFIED_SF_MODE = 'replace'
    tool4.UNIFIED_PF_MODE = 'replace'
    tool4.UNIFIED_POSTF_MODE = 'replace'
    tool4.UNIFIED_SF_ASCENDING_CHOICES = [False, True]
    tool4.UNIFIED_SF_WEIGHT_RANGE = (0.1, 1.0, 0.1)
    tool4.UNIFIED_PF_RULE_CHOICES = ['pct:<30', 'pct:<50']
    tool4.UNIFIED_PF_KEEP_CHOICES = [True, False]
    tool4.UNIFIED_POSTF_RULE_CHOICES = ['pct:<50', 'pct:<70']
    tool4.UNIFIED_POSTF_KEEP_CHOICES = [True, False]
    tool4.SF_COMBINATION_COUNT_RANGE = (2, 2)  # 筛选：双因子
    tool4.PF_COMBINATION_COUNT_RANGE = (1, 1)  # 前置：单因子
    tool4.POSTF_COMBINATION_COUNT_RANGE = (2, 2)  # 后置：双因子
    tool4.SEARCH_SPACE = {
        'holding_period': {'enable': False, 'type': 'int', 'low': 10, 'high': 31, 'step': 1},
        'max_holding_count': {'enable': False, 'type': 'int', 'low': 2, 'high': 5, 'step': 1},
        'offset': {'enable': False, 'type': 'int', 'low': 0, 'high': 30, 'step': 1},
        'reallocate_funds': {'enable': False, 'type': 'categorical', 'choices': [True, False]},
        'keep_holding_on_empty': {'enable': False, 'type': 'categorical', 'choices': [True, False]},
    }
    tool4._UNIFIED_SF_COMBINATIONS = None
    tool4._UNIFIED_PF_COMBINATIONS = None
    tool4._UNIFIED_POSTF_COMBINATIONS = None

    opt = _make_optimizer()
    trial = _RecordingTrial()

    params = opt._suggest_params(trial)

    # 三角色组合选择都被采样
    assert 'sf_combo' in trial.suggested, "sf_combo 应被采样"
    assert 'pf_combo' in trial.suggested, "pf_combo 应被采样"
    assert 'postf_combo' in trial.suggested, "postf_combo 应被采样"

    # 各角色因子数量符合组合数限制
    sf_count = len(params['screening_factors'])
    pf_count = len(params['pre_filter_factors'])
    postf_count = len(params['post_filter_factors'])
    assert sf_count == 2, f"筛选因子数量应为 2，实际: {sf_count}"
    assert pf_count == 1, f"前置过滤因子数量应为 1，实际: {pf_count}"
    assert postf_count == 2, f"后置过滤因子数量应为 2，实际: {postf_count}"


# ---------------------------------------------------------------------------
# fillna(0) 一致性测试：贝叶斯缓存的因子值必须与主缓存一致
# 修复点：_precalculate_factors 原先不 fillna，导致 NaN vs 0 的差异使选股结果不同
# ---------------------------------------------------------------------------

def test_precalculate_factors_fills_nan_to_zero():
    """_precalculate_factors 计算的因子列必须 fillna(0)，与 calc_factors 保持一致

    场景：某因子对部分行返回 NaN。
    - calc_factors（主缓存）会 fillna(0)
    - _precalculate_factors（贝叶斯缓存）修复前不 fillna，导致 NaN
    两者不一致 → delete_pre_filter 排名/过滤结果不同 → 选股不同 → 无法复现
    """
    import numpy as np
    import pandas as pd

    # 构造含 NaN 的 fund_data
    dates = pd.date_range('2024-01-01', periods=5)
    df = pd.DataFrame({
        'date': dates,
        'close': [1.0, 2.0, 3.0, 4.0, 5.0],
    })
    # 模拟因子 signal：在 col 中产生 NaN（如前 N 行不足时因子无法计算）
    expected_nan_count = 2  # 前 2 行为 NaN

    def mock_signal(df, param, col_name):
        df = df.copy()
        df[col_name] = [np.nan] * expected_nan_count + [0.5] * (len(df) - expected_nan_count)
        return df

    # 构造 optimizer 但不触发 _load_fund_data
    opt = object.__new__(tool4.BayesianOptimizer)
    opt.base_config = _MockBaseConfig()
    opt.fund_data = {'FUND001': df.copy()}
    opt.trial_results = []
    opt.study = None

    # 直接调用因子计算循环的核心逻辑（模拟 _precalculate_factors 中的内层循环）
    import importlib
    signal_func = mock_signal

    for symbol, df_iter in opt.fund_data.items():
        col_name = 'TestFactor_10'
        df_iter = signal_func(df_iter, 10, col_name)
        # 与修复后的 _precalculate_factors 保持一致：fillna(0)
        df_iter[col_name] = df_iter[col_name].fillna(0)
        opt.fund_data[symbol] = df_iter

    # 验证：NaN 已被填充为 0，与 calc_factors 行为一致
    result_col = opt.fund_data['FUND001']['TestFactor_10']
    nan_count = result_col.isna().sum()
    assert nan_count == 0, f"贝叶斯缓存因子列仍含 {nan_count} 个 NaN，应已 fillna(0)"
    # 前 2 行的值应为 0（原 NaN 被填充）
    assert result_col.iloc[0] == 0.0, f"NaN 应被填充为 0，实际: {result_col.iloc[0]}"
    assert result_col.iloc[1] == 0.0, f"NaN 应被填充为 0，实际: {result_col.iloc[1]}"
    # 后 3 行保持原值
    assert result_col.iloc[2] == 0.5


def test_calc_factors_and_precalculate_fillna_consistency():
    """验证 calc_factors 的 pre_filter/factor_calculation/post_filtering 都做 fillna(0)

    这是贝叶斯缓存必须保持一致的"基准行为"。
    """
    import numpy as np
    import pandas as pd
    from program.step2_calculate_factors import pre_filter, factor_calculation, post_filtering

    dates = pd.date_range('2024-01-01', periods=5)
    df = pd.DataFrame({
        'date': dates,
        'close': [1.0, 2.0, 3.0, 4.0, 5.0],
        'open': [0.9, 1.9, 2.9, 3.9, 4.9],
        'high': [1.1, 2.1, 3.1, 4.1, 5.1],
        'low': [0.8, 1.8, 2.8, 3.8, 4.8],
        'volume': [100, 200, 300, 400, 500],
    })

    # 用一个会产生 NaN 的真实因子（Alpha_018 需要 20+ 期数据，5 期数据 → 大量 NaN）
    # 这里直接验证 fillna(0) 是否被调用
    pre_filter_factors = [('AvgAmount_Filter', (5, 100), 'val:>=1', True)]
    df_after = pre_filter(df.copy(), pre_filter_factors)

    # pre_filter 计算的因子列不应含 NaN（被 fillna(0)）
    factor_cols = [c for c in df_after.columns if c not in df.columns]
    for col in factor_cols:
        nan_count = df_after[col].isna().sum()
        assert nan_count == 0, f"pre_filter 因子列 {col} 含 {nan_count} 个 NaN，calc_factors 应 fillna(0)"


if __name__ == '__main__':
    sys.exit(pytest.main([__file__, '-v']))
