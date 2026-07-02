"""
回测性能模拟和策略评估模块 (修复 P2-04 拆分后的 facade)

原文件 759 行混杂了 计算/绘图/Excel 三大职责, 现拆为:
  - program.utils.evaluator     : monthly_return / evaluate_strategy_detailed / calculate_max_drawdown
  - program.utils.plotly_chart  : plot_detailed_capital_curve / plot_capital_curve_static
  - program.utils.report_excel  : save_backtest_results_to_excel

为保持向后兼容, 本文件继续 re-export 所有原符号, 旧 import 路径仍可用.
"""
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from program.utils.evaluator import (
    monthly_return,
    evaluate_strategy_detailed,
    calculate_max_drawdown,
)
from program.utils.plotly_chart import (
    plot_detailed_capital_curve,
    plot_capital_curve_static,
)
from program.utils.report_excel import save_backtest_results_to_excel

__all__ = [
    "monthly_return",
    "evaluate_strategy_detailed",
    "calculate_max_drawdown",
    "plot_detailed_capital_curve",
    "plot_capital_curve_static",
    "save_backtest_results_to_excel",
]
