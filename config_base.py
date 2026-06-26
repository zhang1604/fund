"""
修复 P1-07: 回测/数据窗口的集中基线配置

目的
----
- 历史问题：config.py 与 3 份 strategy/*.py 各自由 hardcode start_date / end_date，
  且出现过 2125-12-31 / 2095-12-31 这样的"未来 100 年"误触值（键盘误触多打 1）。
- 抽离到本文件后，所有调用方只允许按本文件的常量取值；
  个别策略若要覆盖，必须显式赋值覆盖（禁止把 end_date 推到 21XX 年）。

使用
----
```python
from config_base import BACKTEST_START_DATE, BACKTEST_END_DATE, DATA_START_DATE

backtest_time_config = {
    'start_date': BACKTEST_START_DATE,
    'end_date':   BACKTEST_END_DATE,
}
data_config = {
    'start_date': DATA_START_DATE,
    ...
}
```
"""

from __future__ import annotations

import os
from dotenv import load_dotenv

# 修复 P0-02 关联: 首次导入时自动加载项目根目录 .env 到环境变量
# 避免直接运行 alarm.py / backtest.py（不走 systemd）时 webhook_url 为空
load_dotenv()

# ====================================================================================================
# 回测窗口 (所有 strategy 共享)
# ====================================================================================================
# 修复 P1-07: 显式收敛到 2025-12-31, 禁止再 hardcode 2125 / 2095 这种未来值
BACKTEST_START_DATE = "2021-01-01"
BACKTEST_END_DATE = "2025-12-31"

# 数据获取的更早起点 (给 step1 留出预热 K 线)
DATA_START_DATE = "2020-01-01"

# ====================================================================================================
# 资金/费用基线 (供 config.py / strategy 覆写使用)
# ====================================================================================================
INITIAL_CAPITAL = 10_000           # 初始资金 (元)
LEVERAGE = 1                       # 杠杆倍数
SPOT_COMMISSION = 5 / 10000        # 现货手续费 (含滑点)

# ====================================================================================================
# 通知基线 (修复 P0-02 关联)
# ====================================================================================================
# 不再在源码内提供任何 webhook 真实值; 全部从环境变量注入
WECHAT_WEBHOOK_ENV = "WECHAT_WEBHOOK_URL"


def get_webhook_url() -> str:
    """统一从环境变量获取 Webhook; 缺失返回空串, 由调用方决定是否 fail-fast."""
    return os.environ.get(WECHAT_WEBHOOK_ENV, "")


def assert_window_sane(start: str, end: str) -> None:
    """修复 P1-07: 防止 2125-12-31 这种误触值溜进生产. 超过 5 年跨度立即告警."""
    from datetime import date
    try:
        s = date.fromisoformat(start)
        e = date.fromisoformat(end)
    except ValueError as exc:
        raise ValueError(f"日期格式错误 start={start} end={end}: {exc}") from exc
    span_years = (e - s).days / 365.25
    if span_years > 5:
        raise ValueError(
            f"修复 P1-07: 回测窗口 {start} ~ {end} 跨度 {span_years:.1f} 年, "
            f"超过 5 年上限, 怀疑是历史遗留的 2125-12-31 误触值. "
            f"请确认后修改 config_base.BACKTEST_END_DATE."
        )
    if e > date.today().replace(year=date.today().year + 1):
        raise ValueError(
            f"修复 P1-07: 回测结束日期 {end} 超过当前年份+1, 拒绝接受. "
            f"BACKTEST_END_DATE 应当是已经结束的实际日期."
        )


# ====================================================================================================
# 修复 P2-08: offset_list 调仓偏移的硬性约束
# ====================================================================================================
# offset_list 是调仓日的"负偏移天数", 例: offset=0 表示持仓周期末调仓;
# offset=7 表示再等 7 天才调仓. 该值与"因子最大窗口"必须满足:
#     max(offset_list) + 1 <= max(factor_window)
# 否则调仓日仍在因子计算视野内, 必然出现未来函数.
# - 业务上偏移通常 <= 7 天 (T+1 调仓已是上限)
# - 极个别策略会用到 30 天偏移, 但必须由开发者显式启用
MAX_OFFSET_DAYS_DEFAULT = 7      # 业务默认上限
MAX_OFFSET_DAYS_HARD_CAP = 30    # 硬上限, 超过即拒绝

MAX_OFFSET_MESSAGE = (
    f"修复 P2-08: offset_list 调仓偏移天数超过硬上限 "
    f"{MAX_OFFSET_DAYS_HARD_CAP} 天, 强烈怀疑未来函数. "
    f"若确需如此, 请在 config_base.MAX_OFFSET_DAYS_HARD_CAP 显式放宽并通过 PR 评审."
)


def assert_offset_safe(offset_list) -> None:
    """修复 P2-08: 在 step3 入口处调用, 拦截超限 offset."""
    if offset_list is None:
        return
    bad = [o for o in offset_list if abs(o) > MAX_OFFSET_DAYS_HARD_CAP]
    if bad:
        raise ValueError(MAX_OFFSET_MESSAGE + f" 当前 offset_list={offset_list}")
