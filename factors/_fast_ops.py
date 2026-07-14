"""
factors/_fast_ops.py

97 个 Alpha 因子共用的 11 个时序算子的 numpy 加速实现.

加速要点:
  - TsRank   : numpy 滑动窗 + 窗口末位比较, 不再 per-window 构造 pd.Series
  - DecayLinear : numpy 滑动加权和
  - TsArgmax / TsArgmin : numpy 滑动窗 + axis-wise argmax/argmin
  - TsZscore / TsStd / TsMean / TsMax / TsMin : 改用 bottleneck.move_*
  - Delay / Delta : shift/diff
  - Mul / Add / Sub / Div : 纯向量化, 不变

所有算子入参出参与原 def 版本**完全一致**.

方案: C-1b (公式不变, 仅替换 apply 实现)
"""
import numpy as np
import pandas as pd
# m35 修复: sliding_window_view 需要 numpy>=1.20，添加版本检查
_np_version = tuple(int(x) for x in np.__version__.split('.')[:2])
if _np_version < (1, 20):
    raise ImportError(
        f"factors/_fast_ops.py 需要 numpy>=1.20（sliding_window_view），"
        f"当前版本: {np.__version__}，请升级: pip install 'numpy>=1.20'"
    )
from numpy.lib.stride_tricks import sliding_window_view


def TsRank(x, d):
    """滚动窗口内, 末位值的平均排名 / 窗口中非 nan 个数.
    原: pd.Series(v).rank(method='average').iloc[-1] / len(v), raw=False
    实现: 对滑动窗的每行, 末位值与窗口内非 nan 元素比较, 计算 average rank.
    """
    arr = np.asarray(x.values if isinstance(x, pd.Series) else x, dtype=np.float64)
    n = len(arr)
    out = np.full(n, np.nan, dtype=np.float64)
    if d < 1 or n < d:
        return pd.Series(out, index=x.index if isinstance(x, pd.Series) else None)
    if d == 1:
        out[:] = np.where(np.isnan(arr), np.nan, 1.0)
        return pd.Series(out, index=x.index if isinstance(x, pd.Series) else None)
    windows = sliding_window_view(arr, d)  # (n-d+1, d)
    last = windows[:, -1]                  # (n-d+1,)
    valid = ~np.isnan(windows)
    n_valid = valid.sum(axis=1)            # (n-d+1,)
    # 把 nan 当作不参与比较, 用 a-b 不安全的 trick: nan < anything == False, anything < nan == False
    lt = (windows < last[:, None]) & valid
    eq = (windows == last[:, None]) & valid
    n_lt = lt.sum(axis=1)
    n_eq = eq.sum(axis=1)
    avg_rank = n_lt + (n_eq + 1) / 2.0
    with np.errstate(invalid='ignore', divide='ignore'):
        result = np.where(n_valid == 0, np.nan, avg_rank / n_valid)
    result = np.where(np.isnan(last), np.nan, result)
    out[d - 1:] = result
    return pd.Series(out, index=x.index if isinstance(x, pd.Series) else None)


def DecayLinear(x, d):
    """加权线性衰减: w = [1, 2, ..., d], 输出 = sum(w * v) / sum(w)."""
    arr = np.asarray(x.values if isinstance(x, pd.Series) else x, dtype=float)
    n = len(arr)
    if d < 1 or n == 0:
        return pd.Series(np.full(n, np.nan), index=x.index if isinstance(x, pd.Series) else None)
    w = np.arange(1, d + 1, dtype=float)
    w_sum = w.sum()
    out = np.full(n, np.nan, dtype=float)
    if n >= d:
        windows = sliding_window_view(arr, d)
        weighted_sum = (windows * w).sum(axis=1)
        out[d - 1:] = weighted_sum / w_sum
    return pd.Series(out, index=x.index if isinstance(x, pd.Series) else None)


def TsArgmax(x, d):
    """滚动窗口内, 最大值的索引位置 (窗口内 0..d-1, 与 np.argmax 一致)."""
    arr = np.asarray(x.values if isinstance(x, pd.Series) else x, dtype=float)
    n = len(arr)
    if d < 1 or n == 0:
        return pd.Series(np.full(n, np.nan), index=x.index if isinstance(x, pd.Series) else None)
    out = np.full(n, np.nan, dtype=float)
    if n >= d:
        windows = sliding_window_view(arr, d)
        out[d - 1:] = np.argmax(windows, axis=1)
    return pd.Series(out, index=x.index if isinstance(x, pd.Series) else None)


def TsArgmin(x, d):
    """滚动窗口内, 最小值的索引位置 (窗口内 0..d-1, 与 np.argmin 一致)."""
    arr = np.asarray(x.values if isinstance(x, pd.Series) else x, dtype=float)
    n = len(arr)
    if d < 1 or n == 0:
        return pd.Series(np.full(n, np.nan), index=x.index if isinstance(x, pd.Series) else None)
    out = np.full(n, np.nan, dtype=float)
    if n >= d:
        windows = sliding_window_view(arr, d)
        out[d - 1:] = np.argmin(windows, axis=1)
    return pd.Series(out, index=x.index if isinstance(x, pd.Series) else None)


def _rolling_pd(method, x, d, **kwargs):
    """rolling(method).<method> 包装, 处理 min_periods=1 边界.
    pd 默认 min_periods=window, 我们用 min_periods=1 与原 def 一致.
    """
    s = x if isinstance(x, pd.Series) else pd.Series(x)
    return getattr(s.rolling(window=d, min_periods=1), method)(**kwargs)


def TsZscore(x, d):
    """(x - mean) / (std + 1e-9)."""
    s = x if isinstance(x, pd.Series) else pd.Series(x)
    mean = _rolling_pd('mean', s, d)
    std = _rolling_pd('std', s, d, ddof=0)
    return (s - mean) / (std + 1e-9)


def TsStd(x, d):
    return _rolling_pd('std', x, d, ddof=0)


def TsMean(x, d):
    return _rolling_pd('mean', x, d)


def TsMax(x, d):
    return _rolling_pd('max', x, d)


def TsMin(x, d):
    return _rolling_pd('min', x, d)


def Delay(x, d):
    s = x if isinstance(x, pd.Series) else pd.Series(x)
    return s.shift(d)


def Delta(x, d):
    s = x if isinstance(x, pd.Series) else pd.Series(x)
    return s.diff(d)


def Mul(x, y): return x * y
def Add(x, y): return x + y
def Sub(x, y): return x - y


def Div(x, y):
    """安全除法：处理 y 为 0 的情况（pd.Series 和标量）。

    MC-7 修复: 原 bug 仅处理 y 为 pd.Series 的情况，
    当 y 是标量 0 时直接 `x / y` 返回 inf 而非 NaN，污染下游计算。
    """
    if isinstance(y, pd.Series):
        return x / y.replace(0, np.nan)
    # 标量 y
    if y == 0:
        # 返回与 x 形状一致的 NaN（若 x 是 Series 则返回 Series，若 x 是标量则返回 NaN）
        if isinstance(x, pd.Series):
            return pd.Series(np.nan, index=x.index)
        return np.nan
    return x / y


__all__ = [
    'TsRank', 'DecayLinear', 'TsArgmax', 'TsArgmin', 'TsZscore',
    'TsStd', 'TsMean', 'TsMax', 'TsMin', 'Delay', 'Delta',
    'Mul', 'Add', 'Sub', 'Div',
]
