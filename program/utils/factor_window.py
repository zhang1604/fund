"""
修复 P2-02: 自动推导 min_kline_num

历史问题:
- config.py 写死 min_kline_num = 250 * 1 = 250 根 K 线
- 但若启用 RSI(120) + MA(250) + WAVELET(180) 等大窗口因子, 250 根不够
- 会导致大量 NaN, 回测时筛选阶段被错误剔除, 结果失真

方案:
- 扫描 factors/ 目录, 匹配类似 RSI|MA|EMA|MACD|BBI|BOLL 函数的形参
- 取所有启用因子的最大窗口 + 安全余量
"""

from __future__ import annotations

import inspect
import re
from pathlib import Path
from typing import Iterable


# 从因子 signal() 形参推断窗口, 适用于所有 "XxxN" 形式因子
_WINDOW_PARAM_RE = re.compile(r"^[A-Za-z_]+(\d+)$", re.IGNORECASE)


def _infer_window(factor_path: Path) -> int:
    """扫描因子 .py 源, 从 signal() 形参里猜最大窗口. 失败回退 0."""
    try:
        src = factor_path.read_text(encoding="utf-8", errors="ignore")
    except OSError:
        return 0
    # 找 signal( 函数形参
    m = re.search(r"def\s+signal\([^)]*\)", src, re.DOTALL)
    if not m:
        return 0
    sig = m.group(0)
    nums = [int(g) for g in _WINDOW_PARAM_RE.findall(sig)]
    return max(nums) if nums else 0


def compute_min_kline_num(factor_names: Iterable[str], safety_margin: int = 30) -> int:
    """
    根据因子名列表返回建议的最小 K 线根数.

    Parameters
    ----------
    factor_names : 启用的因子模块名 (含子目录前缀, 如 'Alpha_factors.Alpha_014')
    safety_margin : 在最大窗口基础上多加 N 根, 给 warm-up/防未来函数留余量
    """
    factors_root = Path(__file__).parent.parent / "factors"
    if not factors_root.exists():
        return 250  # 兜底默认值

    max_window = 0
    for name in factor_names:
        module_short = name.split(".")[-1]
        # 多目录查找
        candidates = list(factors_root.rglob(f"{module_short}.py"))
        for cand in candidates:
            w = _infer_window(cand)
            max_window = max(max_window, w)

    # 最小给到 250 (兼容旧经验值), 并加上安全余量
    return max(250, max_window + safety_margin)
