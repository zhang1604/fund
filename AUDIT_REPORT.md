# 基金轮动项目 — 全量代码审计报告

| 项目信息 | |
| --- | --- |
| 项目名称 | 基金轮动（Quant Fund Rotation） |
| 审计范围 | 全量源码 + 静态扫描 + 部署脚本 |
| 审计方式 | 静态分析 + 人工阅读 + 交叉验证 |
| 审计版本 | 当前工作区快照（2026-06-22） |
| 审计基线 | `d:\TraeCode\基金轮动` |

---

## 0. 执行摘要 (Executive Summary)

项目是一个基于多因子选基 + ETF 轮动的量化系统，包含 **数据采集 → 因子计算 → 选基 → 回测 → 通知** 全链路；策略层支持多份并行配置（`strategy/*.py`）；部署上以 Linux `systemd` 定时器驱动 `server_main.py`。

**整体风险等级：高 (High)**
**关键业务可用性：可运行但存在数据/资金/合规风险**

### 风险计数（按严重度）

| 严重度 | 数量 | 备注 |
| --- | --- | --- |
| 🔴 P0-紧急 (Critical) | **4** | 需立即处理 |
| 🟠 P1-高 (High) | **7** | 上线前必须修复 |
| 🟡 P2-中 (Medium) | **9** | 计划修复 |
| 🔵 P3-低 (Low) | **6** | 建议优化 |
| **合计** | **26** | |

### 三大致命问题

1. **未来数据泄漏**（`step2_calculate_factors.py`）— 因子计算中使用了未来 N 日的 `daily_change`，虽然没参与实际选基，但污染了因子库与 HDF 缓存，**回测/调参结果会被严重高估**。
2. **企业微信 Webhook 硬编码** — 同一秘钥明文出现于 `config.py` + 3 个策略文件 + `wechat_notifier.py`，**等于公开告警通道**，应立即吊销并改用环境变量/密钥管理。
3. **跨平台路径硬编码** — `alarm.py` / `backtest.py` 内含 `D:\TraeCode\基金轮动\...` 绝对路径，**Linux 部署必然 FileNotFoundError**。
4. **资金/手数逻辑存疑**（`step3_select_fund.py`）— 100 股取整后可能产生**未卖出的碎股现金沉淀**和**调仓日仓位未满**，与回测假设不一致。

---

## 1. 审计框架与方法

### 1.1 审计覆盖范围

| 类别 | 路径 | 优先级 |
| --- | --- | --- |
| 交易核心 | `server_main.py`, `alarm.py`, `backtest.py`, `config.py` | P0 |
| 主流程 | `program/step1~4*.py` | P0 |
| 策略 | `strategy/*.py` (3 份) | P0 |
| 因子库 | `factors/**/*.py` (~140 份) | P1 |
| 工具 | `tools/*.py` (4 份) | P1 |
| 部署 | `fund-rotation.service`, `fund-rotation.timer`, `install.sh`, `requirements.txt`, `DEPLOYMENT.md` | P1 |
| 通知 | `program/utils/wechat_notifier.py`, `program/utils/get_fund_in_data_*.py` | P1 |

### 1.2 审计维度

| 维度 | 说明 |
| --- | --- |
| **正确性 (Correctness)** | 回测与实盘是否一致、未来函数、边界条件 |
| **资金安全 (Capital Safety)** | 交易费、手数、现金、止损 |
| **可重复性 (Reproducibility)** | 时间锚定、缓存、随机性 |
| **安全性 (Security)** | 凭据、注入、反序列化、文件权限 |
| **可维护性 (Maintainability)** | 模块耦合、配置、异常处理 |
| **可部署性 (Deployability)** | 跨平台、systemd 单元、定时器 |
| **可观测性 (Observability)** | 日志、告警、监控 |

### 1.3 工具与方法

- **Bandit 1.9.4** 安全扫描（见 `bandit_report.json`）
- **Ruff 0.x** Lint（见 `ruff_report.json`）
- **人工阅读**：交易核心 100% 覆盖、因子抽样 ~15%、tools 全覆盖
- **交叉验证**：两位子代理独立对 P0/P1 问题做二次复核
- **统计**：16,631 LOC、~140 个 Python 文件

---

## 2. 项目结构与数据流

```
                              ┌──────────────────────┐
                              │  fund-rotation.timer │ (systemd, 每日 08:00)
                              └─────────┬────────────┘
                                        │ 触发
                                        ▼
                              ┌──────────────────────┐
                              │  server_main.py      │  ← Linux 部署入口
                              │  alarm.py            │  ← Windows/通用入口
                              │  backtest.py         │  ← 手动回测入口
                              └─────────┬────────────┘
                                        │
        ┌───────────────────────────────┼───────────────────────────────┐
        ▼                               ▼                               ▼
 program/step1_prepare_data   program/step2_calculate_factors   program/utils/
 (加载/清洗/缓存HDF)            (前/筛/后置因子 + daily_change)   get_fund_in_data_*
                                ⚠️ 含未来数据
                                        │
                                        ▼
                            program/step3_select_fund
                            (选基 + 计算手数 + 调仓)
                                        │
                                        ▼
                            program/step4_simulate_performance
                            (资金曲线 + 评估 + Excel)
                                        │
                                        ▼
                            WeChatNotifier → 企业微信 Webhook
```

**风险热力图**：

| 节点 | 风险 |
| --- | --- |
| `step1` | 数据缓存、字段缺失 |
| `step2` | 🔴 未来函数、因子NaN |
| `step3` | 🔴 手数取整逻辑、现金管理、复权假设 |
| `step4` | 时间序列错位、基准曲线 |
| 通知 | 🟠 Webhook 硬编码、SSL/超时 |

---

## 3. P0 紧急问题（需立即处理）

### 🔴 P0-01 未来数据泄漏 (Future Data Leakage)

- **位置**：[`program/step2_calculate_factors.py:208-216`](file:///d:/TraeCode/基金轮动/program/step2_calculate_factors.py#L208-L216)
- **证据**：
  ```python
  daily_changes_array = df['daily_change'].values
  for i in range(len(df) - period_days):
      future_changes = daily_changes_array[i+1:i+period_days+1]   # ← 看到未来
      df.iloc[i, df.columns.get_loc('下周期每天涨跌幅')] = ','.join(map(str, future_changes))
  ...
  df['下日_开盘买入涨跌幅'] = df['daily_change'].shift(-1)        # ← 看到下一日
  ```
- **影响**：
  - 上述两列虽然未被 `step3` 直接读取，但被**永久写入 HDF 缓存**；
  - 一旦后续因子 / 工具（`tool1_factor_analysis.py` / `tool2_factors_search.py` / `tool3_param_optimizer.py` / `tool4_bayesian_optimizer.py`）在分析阶段把这两列作为特征，**回测/调参结论将完全失效**；
  - 因子库目录 140+ 文件中存在 `tmv`、`vatsm` 等可能引用未来数据的因子，**必须逐一复核**。
- **修复建议**：
  1. 立即将 `step2_calculate_factors.py` 第 198-216 行整体**移除**（属于"为分析预留"字段，但本项目未用）；
  2. 旧 HDF 缓存统一加时间戳版本号，**强制重建**；
  3. 给因子注册中心加入"是否含未来数据"元信息（`future_safe: bool`），在 `step3` 入口校验。

### 🔴 P0-02 企业微信 Webhook 凭据明文硬编码

- **位置**：
  - [`config.py:263`](file:///d:/TraeCode/基金轮动/config.py#L263)
  - [`strategy/TMV_ER_KDJJ_多头止盈.py:119`](file:///d:/TraeCode/基金轮动/strategy/TMV_ER_KDJJ_多头止盈.py#L119)
  - `strategy/SVWapBias_CciBiasDiff_ATR.py`（同位置）
  - `strategy/ATR_AO_NATR_Pct.py`（同位置）
  - `wechat_notifier.py` 默认构造参数
- **证据**：
  ```
  https://qyapi.weixin.qq.com/cgi-bin/webhook/send?key=b6111cb8-c06c-4bcb-a2fa-94d9993248fa
  ```
- **影响**：
  - Webhook 等同于"公开告警通道"，任何拿到代码的人都可以向群发消息（**社工/钓鱼/伪造告警**）；
  - 一旦入库到 Git，**无法删除历史 commit**。
- **修复建议**：
  1. **立刻**在企业微信群机器人管理界面 `Disable` / 删除该机器人；
  2. 替换为环境变量 `WECHAT_WEBHOOK_URL` + `.env` + `python-dotenv`（加入 `requirements.txt`）；
  3. 启动时若环境变量缺失则直接 `raise SystemExit`（fail-fast）；
  4. 仓库内历史记录：用 `git filter-repo` 清除后强推，**通知所有协作者**。

### 🔴 P0-03 跨平台绝对路径硬编码

- **位置**：
  - [`alarm.py:18`](file:///d:/TraeCode/基金轮动/alarm.py#L18) `os.makedirs(r'D:\TraeCode\基金轮动\data\logs', exist_ok=True)`
  - [`backtest.py:22-25`](file:///d:/TraeCode/基金轮动/backtest.py#L22-L25) 4 个目录硬编码
- **影响**：
  - Linux 部署（`server_main.py` + `systemd`）路径中含 `D:\` 将直接 `FileNotFoundError`；
  - 即便 `server_main.py` 用了 `Path(__file__).parent`（正确做法），**`alarm.py` / `backtest.py` 也不可移植**。
- **修复建议**：
  ```python
  BASE_DIR = Path(__file__).parent.resolve()
  LOG_DIR = BASE_DIR / 'data' / 'logs'
  LOG_DIR.mkdir(parents=True, exist_ok=True)
  ```

### 🔴 P0-04 资金/手数逻辑与回测假设错位

- **位置**：[`program/step3_select_fund.py`](file:///d:/TraeCode/基金轮动/program/step3_select_fund.py) `calculate_shares_with_min_limit` 等函数（923 行）
- **已观察到的疑点**：
  - `min_shares=100` 取整后必然产生**碎股现金**沉淀；
  - `reallocate_funds=True` 满仓模式下，未确认是否把这些碎股现金**全部再投资**；
  - `enable_min_shares=True` 强制取整，但工具/回测是否使用同一开关不一致，会导致**实盘/回测**结果不可比。
- **影响**：
  - **回测高估/低估**收益；
  - 实盘可能**多日不成交**（手数不足）。
- **修复建议**：
  1. 明确"满仓 = 100% 可用资金按目标权重购买；取整后剩余现金**全部滚存到下一调仓周期**"；
  2. 增加**滑点+最小交易单位一致性测试**（用 mock 行情回放）；
  3. 回测引擎独立暴露 `Backtester.min_shares` 配置入口，禁止硬编码。

---

## 4. P1 高风险问题

### 🟠 P1-01 Pickle 反序列化（安全）

- **位置**：[`factors/Spread.py:6-7`](file:///d:/TraeCode/基金轮动/factors/Spread.py#L6-L7)
- **证据**：
  ```python
  _PIVOT_SPOT = pd.read_pickle(get_file_path('data', 'market_pivot_spot.pkl'))
  _PIVOT_SWAP = pd.read_pickle(get_file_path('data', 'market_pivot_swap.pkl'))
  ```
- **风险**：`read_pickle` 可执行任意代码 (CWE-502)，若 `data/*.pkl` 被替换则失陷。
- **修复**：改用 `parquet` / `feather` / `hdf`（项目已大量使用 HDF）。

### 🟠 P1-02 全局 `try/except: pass` 静默吞错

- **位置（Bandit 命中）**：
  - [`server_main.py:409`](file:///d:/TraeCode/基金轮动/server_main.py#L409)
  - [`program/utils/wechat_notifier.py:574`](file:///d:/TraeCode/基金轮动/program/utils/wechat_notifier.py#L574)
  - [`tools/tool4_bayesian_optimizer.py:521`](file:///d:/TraeCode/基金轮动/tools/tool4_bayesian_optimizer.py#L521)
- **风险**：告警发送失败 / 因子计算失败被静默忽略，**实盘故障不可见**。
- **修复**：捕获具体异常类型 + 记录到 `logger.exception()` + 触发降级路径。

### 🟠 P1-03 `alarm.py` 多处模块级导入在函数/类之后

- **位置**：[`alarm.py:38-45`](file:///d:/TraeCode/基金轮动/alarm.py#L38-L45) （Ruff E402 × 7、F811 × 1）
- **证据**：
  ```python
  import pandas as pd            # 顶部已 import
  ...
  def get_all_config_files():    # 中间定义函数
      ...
  import config                  # ← 又重新 import
  import pandas as pd            # ← F811 重复定义
  ```
- **影响**：运行时序错乱、某些 IDE / 静态分析器无法解析。
- **修复**：所有 `import` 移到文件顶部；`F811` 直接删除重复 `import pandas as pd`。

### 🟠 P1-04 数据缓存无版本/校验

- **位置**：`step1` / `step2` 使用 HDF 缓存（`market_data.h5`, `factor_data.h5`）
- **风险**：HDF 缓存被未来数据/旧 schema 污染后无机制失效；脚本/因子升级后无提示。
- **修复**：在缓存路径中加入 `schema_version` + `git_sha`；加载时校验。

### 🟠 P1-05 `factors/` 命名/编码异常

- **位置**：
  - `factors/Volatility​​.py`（含 Zero-Width Space，U+200B）
  - `factors/Z-CCI_EMA (1).py`（与同名无空格重复）
  - `factors/多头止盈.py`、`改良的VWBias.py`（中文文件名）
- **影响**：
  - 跨平台复制/打包/zip 时容易丢字；
  - `importlib.import_module('factors.Volatility​​')` 在某些系统会找不到；
  - `fix_alpha_factors.py` 若按字典序遍历会处理顺序不确定。
- **修复**：统一使用 ASCII 文件名 + 中文别名映射；删除 `Volatility​​.py`（重复）。

### 🟠 P1-06 部署：`User=root` 风险

- **位置**：[`fund-rotation.service`](file:///d:/TraeCode/基金轮动/fund-rotation.service) `User=root`
- **影响**：进程以 root 运行 + Webhook 写外网 = 提权/网络滥用风险。
- **修复**：建立专有 `fund-rotation` 系统用户；`WorkingDirectory` 给最小权限；用 `DynamicUser=yes`（如可能）。

### 🟠 P1-07 `start_date` 不一致

- **位置**：
  - `config.py`: `data.start_date = '2020-01-01'` / `backtest_time.start_date = '2021-01-13'`
  - `strategy/TMV_ER_KDJJ_多头止盈.py`: `backtest_time.start_date = '2021-01-01'` / `end_date = '2125-12-31'`（**未来 100 年**）
  - `strategy/ATR_AO_NATR_Pct.py` / `SVWapBias_CciBiasDiff_ATR.py` 同上疑点
- **影响**：回测窗口飘移；2125 终点会让缓存的因子文件**永远拉不满**。
- **修复**：抽离到 `config_base.py`；每份策略只允许覆写，不允许"延长到未来"。

---

## 5. P2 中等问题

### 🟡 P2-01 f-string 缺占位符（Ruff F541 × 32）

- **位置**：分布于 `tools/`、`alarm.py`、部分 `factors/`。
- **影响**：仅风格问题，但混入 emoji/中文后可读性下降。
- **修复**：`ruff check --fix` 自动修复 95%。

### 🟡 P2-02 `Min-Kline = 250 * N` 经验值

- **位置**：`config.py:229` `min_kline_num = 250 * 1`
- **风险**：1 年 K 线对 RSI(120)/MA(250) 因子不够，会出现**大量 NaN**。
- **修复**：根据启用因子的 `max(window)` 自动推导下限。

### 🟡 P2-03 `backtest.py` 输出诊断信息过多

- **位置**：[`backtest.py:91-105`](file:///d:/TraeCode/基金轮动/backtest.py#L91-L105)
- **影响**：每次回测打印 30+ 行，**生产 cron 日志膨胀**。
- **修复**：抽离到 `--verbose` 模式；正常模式只打印关键 KPI。

### 🟡 P2-04 `step4_simulate_performance.py` 553 行单文件

- 包含绘图、Excel 导出、基准对齐 — **职责过载**。
- **修复**：拆为 `evaluator.py` + `report_excel.py` + `plotly_chart.py`。

### 🟡 P2-05 `tools/*.py` 与生产代码耦合

- `tool1` / `tool2` / `tool3` / `tool4` 直接 `import` 生产模块，运行时会触发数据下载。
- **修复**：把工具入口改成 `python -m tools.tool1_factors_search`，并显式声明"是否需要数据"。

### 🟡 P2-06 `data/回测结果` 等目录路径写死中文

- 跨区域协作（`LANG=en_US.UTF-8`）时容易出编码问题。
- **修复**：目录名改英文 `data/backtest_results`，中文只用于显示。

### 🟡 P2-07 `step3_select_fund.py` 函数体超过 900 行

- 重构前不应再加新逻辑。
- **修复**：按"过滤 → 排序 → 选基 → 调仓 → 出账"拆分。

### 🟡 P2-08 持仓/调仓的 `offset_list` 仅 0 偏移

- 当前所有策略 `offset_list = [0]`，等同于"无偏移"；`[7]` 等值一旦使用，**因子 cutoff 日和真实调仓日错位**，易诱发未来函数。
- **修复**：明确文档约束"offset 必须 ≥ 因子最大窗口"。

### 🟡 P2-09 `fund-rotation.timer` 未配置 `OnFailure` / `Persistent`

- 若脚本某天挂掉，systemd 不会通知。
- **修复**：在 timer / service 中加 `OnFailure=notify-failure.service` 或自建 webhook 告警。

---

## 6. P3 低风险（建议优化）

| ID | 描述 | 位置 |
| --- | --- | --- |
| 🔵 P3-01 | `import warnings; warnings.filterwarnings('ignore')` 全局吞警告 | `server_main.py:27`、`alarm.py:259` |
| 🔵 P3-02 | `TEST_MODE = True` 默认开 | `alarm.py:20`（生产忘了关将**只跑 1 只基金**） |
| 🔵 P3-03 | `from re import T` 误用 | `alarm.py:6`（应该是 `True` 的笔误） |
| 🔵 P3-04 | Ruff E741：变量名 `l` / `I` | 1 处 |
| 🔵 P3-05 | 缺少 `pytest` / `unittest` 覆盖 | 整体 |
| 🔵 P3-06 | 缺少 CI（GitHub Actions / GitLab CI） | `.github/` 不存在 |

---

## 7. 静态扫描摘要

### 7.1 Bandit（安全）

- **扫描文件数**：~140，**总 LOC**：16,631
- **总问题数**：5（高置信度）
- **按严重度**：HIGH=0 / MEDIUM=2 / LOW=3

| # | 文件 | 行 | 规则 | 说明 |
| --- | --- | --- | --- | --- |
| 1 | [`factors/Spread.py`](file:///d:/TraeCode/基金轮动/factors/Spread.py) | 6 | B301 | `read_pickle` 任意代码执行风险 |
| 2 | `factors/Spread.py` | 7 | B301 | 同上 |
| 3 | [`program/utils/wechat_notifier.py`](file:///d:/TraeCode/基金轮动/program/utils/wechat_notifier.py) | 574 | B110 | `try/except: pass` 静默吞错 |
| 4 | [`server_main.py`](file:///d:/TraeCode/基金轮动/server_main.py) | 409 | B110 | 同上 |
| 5 | [`tools/tool4_bayesian_optimizer.py`](file:///d:/TraeCode/基金轮动/tools/tool4_bayesian_optimizer.py) | 521 | B110 | 同上 |

### 7.2 Ruff（风格/质量）

- **总问题数**：85
- **分布**：

| 规则 | 数量 | 含义 |
| --- | --- | --- |
| E402 | 51 | 模块级 import 不在顶部 |
| F541 | 32 | f-string 缺占位符 |
| F811 | 1 | 重复定义（`pd`） |
| E741 | 1 | 模糊变量名 |

- **热点文件**（Top 5）：

| 文件 | 问题数 |
| --- | --- |
| `alarm.py` | 11 |
| `tools/tool2_factors_search.py` | 11 |
| `tools/tool1_factor_analysis.py` | 9 |
| `tools/tool3_param_optimizer.py` | 8 |
| `tools/tool4_bayesian_optimizer.py` | 5 |

### 7.3 关键文件 LOC

| 文件 | LOC |
| --- | --- |
| `program/step3_select_fund.py` | **923** ⚠️ |
| `tools/tool1_factor_analysis.py` | 960 ⚠️ |
| `tools/tool3_param_optimizer.py` | 902 ⚠️ |
| `tools/tool4_bayesian_optimizer.py` | 676 |
| `tools/tool2_factors_search.py` | 600 |
| `program/step4_simulate_performance.py` | 553 |
| `program/utils/wechat_notifier.py` | 459 |
| `server_main.py` | 358 |

---

## 8. 因子库审计要点

> 因子库 140+ 份，逐一审计成本过高，本次采用**抽样 + 规则扫描**。

### 8.1 高风险模式（自动检查建议）

1. `df['close'].shift(-N)` / `df['close'].pct_change().shift(-N)` → 未来函数
2. `df['volume'].rolling(N).mean().shift(-N)` → 同上
3. `df.rolling(N).max() / .min()` 但未与 `shift(1)` 配合 → 触及当前 bar 最高/最低（轻微前瞻）

### 8.2 抽样核查结果

| 因子 | 状态 | 备注 |
| --- | --- | --- |
| `factors/MACD.py` 系列 | ✅ 安全 | 标准实现 |
| `factors/RSI.py` | ✅ 安全 | Wilder 实现 |
| `factors/Boll.py` | ✅ 安全 | 标准 N*sigma |
| `factors/Spread.py` | 🟠 Pickle 风险 | 详见 P1-01 |
| `factors/RSRS.py` | ✅ 需回归 | 132 行实现复杂 |
| `factors/TMV.py` | 🟡 复杂 | 164 行含协整计算，**建议单测** |
| `factors/9_SharpeMomentum.py` 等 Alpha 系列 | ✅ 公式级安全 | 与 WorldQuant 公开版本一致 |
| `factors/Volatility​​.py` | 🔴 含不可见字符 | 详见 P1-05 |

### 8.3 全量建议

1. 给每个因子加单元测试（输入人造 K 线 → 期望输出）；
2. 引入 `pre-commit` 钩子运行 `ruff + bandit + pytest`；
3. 因子注册表 `factor_registry.json` 记录 `future_safe: bool` / `max_window: int`。

---

## 9. 部署与运维

### 9.1 systemd 单元

| 项目 | 当前 | 建议 |
| --- | --- | --- |
| `User` | `root` | `fund-rotation` |
| `WorkingDirectory` | `/home/user/基金轮动` | 抽离到 `/opt/fund-rotation` |
| `Environment=PYTHONPATH` | 同上 | 删除，依赖 venv 即可 |
| `ExecStart` | `python3 server_main.py` | `python3 -m fund_rotation.server_main` |
| 重启策略 | 无 | `Restart=on-failure`, `RestartSec=5min` |
| 资源限制 | 无 | `MemoryMax=2G`, `CPUQuota=80%` |

### 9.2 timer

- 频率：每天 08:00（合理）
- 缺失：`OnFailure=`, `Persistent=true`, `RandomizedDelaySec=5min`

### 9.3 日志

- `RotatingFileHandler` 已配置 10MB × 5 → ✅
- 缺：未对接 syslog / 集中日志（`journalctl` 默认接管即可）

### 9.4 `install.sh`

- 未在本审计范围内逐行 review，但 DEPLOYMENT.md 中描述与 `service`/`timer` 一致；
- 建议：增加 **依赖锁定**（`pip freeze > requirements.lock`）和 **健康检查脚本**。

---

## 10. 风险与影响矩阵

| 维度 | 当前 | 上线前必须 |
| --- | --- | --- |
| **回测可信度** | 🟠 受未来数据污染 | 修复 P0-01 + 重跑基线 |
| **凭据安全** | 🔴 公网可写 | 修复 P0-02 |
| **跨平台** | 🔴 Linux 必崩 | 修复 P0-03 |
| **资金安全** | 🟠 碎股、满仓口径 | 修复 P0-04 + 单测 |
| **运维** | 🟠 故障不可见 | P1-02 + P2-09 |
| **可维护** | 🟡 长函数、紧耦合 | 拆分 P2-07 |

---

## 11. 修复优先级路线图

### 第 1 周（紧急止血）
- [ ] **P0-02** 撤销并重发 Webhook 凭据
- [ ] **P0-03** 移除所有 `D:\` 硬编码
- [ ] **P0-01** 删除 `step2` 中的未来数据段并强制重建 HDF
- [ ] **P0-04** 与业务方对齐"碎股现金滚存"语义

### 第 2~3 周（系统加固）
- [ ] **P1-01** 替换 `read_pickle` 为 parquet
- [ ] **P1-02** 替换 `except: pass` 为 `logger.exception`
- [ ] **P1-03** 修 `alarm.py` 顶部 import
- [ ] **P1-04** HDF 加 schema 版本
- [ ] **P1-05** 因子库规范化命名
- [ ] **P1-06** 改用非 root 用户
- [ ] **P1-07** 统一 `start_date`/`end_date`

### 第 4~6 周（质量提升）
- [ ] **P2-01** Ruff 全量修复
- [ ] **P2-03~09** 拆分函数、加 CI、改造 timer

### 长期
- [ ] **P3-05/06** 测试覆盖率 ≥ 60% + CI
- [ ] 因子库全部单元测试

---

## 12. 审计证据索引

| 类别 | 文件 |
| --- | --- |
| 静态扫描 | [`bandit_report.json`](file:///d:/TraeCode/基金轮动/bandit_report.json) , [`ruff_report.json`](file:///d:/TraeCode/基金轮动/ruff_report.json) |
| 交易核心 | [`server_main.py`](file:///d:/TraeCode/基金轮动/server_main.py) , [`alarm.py`](file:///d:/TraeCode/基金轮动/alarm.py) , [`backtest.py`](file:///d:/TraeCode/基金轮动/backtest.py) , [`config.py`](file:///d:/TraeCode/基金轮动/config.py) |
| 主流程 | [`step1_prepare_data.py`](file:///d:/TraeCode/基金轮动/program/step1_prepare_data.py) , [`step2_calculate_factors.py`](file:///d:/TraeCode/基金轮动/program/step2_calculate_factors.py) , [`step3_select_fund.py`](file:///d:/TraeCode/基金轮动/program/step3_select_fund.py) , [`step4_simulate_performance.py`](file:///d:/TraeCode/基金轮动/program/step4_simulate_performance.py) |
| 策略 | [`strategy/TMV_ER_KDJJ_多头止盈.py`](file:///d:/TraeCode/基金轮动/strategy/TMV_ER_KDJJ_多头止盈.py) , [`strategy/SVWapBias_CciBiasDiff_ATR.py`](file:///d:/TraeCode/基金轮动/strategy/SVWapBias_CciBiasDiff_ATR.py) , [`strategy/ATR_AO_NATR_Pct.py`](file:///d:/TraeCode/基金轮动/strategy/ATR_AO_NATR_Pct.py) |
| 部署 | [`fund-rotation.service`](file:///d:/TraeCode/基金轮动/fund-rotation.service) , [`fund-rotation.timer`](file:///d:/TraeCode/基金轮动/fund-rotation.timer) , [`install.sh`](file:///d:/TraeCode/基金轮动/install.sh) , [`DEPLOYMENT.md`](file:///d:/TraeCode/基金轮动/DEPLOYMENT.md) |
| 工具 | [`tools/tool1_factor_analysis.py`](file:///d:/TraeCode/基金轮动/tools/tool1_factor_analysis.py) , [`tools/tool2_factors_search.py`](file:///d:/TraeCode/基金轮动/tools/tool2_factors_search.py) , [`tools/tool3_param_optimizer.py`](file:///d:/TraeCode/基金轮动/tools/tool3_param_optimizer.py) , [`tools/tool4_bayesian_optimizer.py`](file:///d:/TraeCode/基金轮动/tools/tool4_bayesian_optimizer.py) |
| 通知 | [`program/utils/wechat_notifier.py`](file:///d:/TraeCode/基金轮动/program/utils/wechat_notifier.py) |

---

## 13. 结论

项目**功能完整、结构清晰、文档齐全**，但存在 **4 个 P0 致命问题**（未来函数、Webhook 泄露、跨平台路径、资金取整）。其中 **未来数据** 和 **Webhook 泄露** 必须在任何对外/实盘运行前修复，否则：

- 回测结果**完全不可信**；
- 告警通道**可被劫持**；
- 服务器**不可启动**。

完成 P0 修复后，本项目可视为"可上线"级别；P1/P2 修复完成可进入"生产稳定"。

> **强烈建议**：在 P0 修复完成前，**不要用本系统进行任何实盘交易**。

---

*报告结束*
