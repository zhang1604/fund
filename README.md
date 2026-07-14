# 基金轮动回测系统

A 股基金轮动策略回测 / 选基 / 实时通知框架。基于多因子打分选基，按持仓周期轮动，输出资金曲线、绩效评估、Excel 报告与企业微信通知。

## 功能特性

- **多因子选基**：内置 130+ 因子（量价 / 波动 / 动量 / 形态 / Alpha 等），支持前置过滤、打分排序、后置过滤三段式流水线。
- **回测引擎**：按持仓周期循环调仓，支持满仓 / 部分仓位、最小手数（A 股 100 股取整）、调仓偏移日、空仓处理等。
- **绩效评估**：累积净值、年化收益、最大回撤、夏普比率、月度收益、基准对比。
- **可视化报告**：Plotly 交互式资金曲线 + 静态 matplotlib 图 + Excel 持仓明细。
- **参数寻优**：网格搜索 + 贝叶斯优化（Optuna）。
- **定时通知**：每日定时获取最新数据、运行策略、推送企业微信。
- **跨平台**：基于 `__file__` 的相对路径，Windows / macOS / Linux 通用。

## 环境要求

- Python >= 3.9
- 操作系统：Windows / macOS / Linux

## 快速开始

### 1. 安装依赖

```bash
python -m venv .venv
# Windows
.venv\Scripts\activate
# macOS / Linux
source .venv/bin/activate

pip install -r requirements.txt
```

> 注：`akshare` / `mootdx` 用于在线拉取行情；如已有本地数据可直接放入 `data/fund-in-candle-csv/` 跳过下载。

### 2. 配置环境变量

```bash
cp .env.example .env
```

编辑 `.env`，填入企业微信机器人 Webhook（可留空，留空则不发通知）：

```
WECHAT_WEBHOOK_URL=https://qyapi.weixin.qq.com/cgi-bin/webhook/send?key=xxxx
```

### 3. 编辑策略配置

主配置：[config.py](file:///d:/TraeCode/基金轮动/fund-rotation/config.py)（基于 [config_base.py](file:///d:/TraeCode/基金轮动/fund-rotation/config_base.py) 的回测窗口、资金、费用基线）。

预置策略：[strategy/](file:///d:/TraeCode/基金轮动/fund-rotation/strategy) 目录下三个示例：
- `ATR_AO_NATR_Pct.py`
- `SVWapBias_CciBiasDiff_ATR.py`
- `TMV_ER_KDJJ_多头止盈.py`

每份策略文件结构与 `config.py` 一致，可独立配置因子组合、持仓周期、权重。

### 4. 运行回测

```bash
# 单次回测（默认配置）
python run_backtest.py

# 详细日志
python run_backtest.py --verbose

# 不自动打开 HTML 报告
python run_backtest.py --no-open
```

回测产物写入 `data/backtest_results/`，包含 Excel、HTML 图表、持仓明细。

### 5. 运行定时通知（实盘）

```bash
python alarm.py
```

每日 08:20 自动执行：拉取最新数据 → 计算因子 → 选基 → 推送企业微信。

### 6. 服务器部署

```bash
python server_main.py
```

适合 Linux / systemd 部署，含完整日志轮转与异常告警。

## 项目结构

```
fund-rotation/
├── config.py                    # 主配置 (因子 / 持仓 / 时间 / 资金 / 输出)
├── config_base.py               # 配置基线 (回测窗口、费用、Webhook、安全校验)
├── backtest.py                  # 回测主程序
├── run_backtest.py              # 回测启动器 (UTF-8 兼容)
├── alarm.py                     # 定时通知主程序
├── server_main.py               # 服务器部署主程序
├── requirements.txt
├── .env.example                 # 环境变量模板
│
├── program/                     # 核心流水线
│   ├── step1_prepare_data.py    #   数据加载 / 清洗 / HDF5 缓存
│   ├── step2_calculate_factors.py#  因子计算
│   ├── step3_select_fund.py     #   选基 / 持仓 / 资金曲线
│   ├── step4_simulate_performance.py # 绩效评估 facade
│   └── utils/
│       ├── evaluator.py         #   月度收益 / 策略评估 / 最大回撤
│       ├── plotly_chart.py      #   交互式资金曲线
│       ├── report_excel.py      #   Excel 报告导出
│       ├── capital_growth.py    #   资金曲线计算
│       ├── wechat_notifier.py   #   企业微信通知器
│       ├── get_fund_in_data_ths.py #  行情数据拉取
│       ├── cache_kit.py         #   HDF5 缓存工具
│       └── factor_window.py     #   因子窗口推导 / 安全校验
│
├── factors/                     # 因子库 (130+)
│   ├── ATR.py  Bolling.py  Cci.py  Kdj.py  ...
│   └── Alpha_factors/          #   Alpha_041 ~ Alpha_100
│
├── strategy/                    # 策略配置 (每份等价于一份 config.py)
│
└── tools/                       # 离线分析工具
    ├── tool1_factor_analysis.py #   因子有效性检验 (IC / ICIR)
    ├── tool2_factors_search.py  #   因子参数网格搜索
    ├── tool3_param_optimizer.py  #   持仓参数迭代搜索
    ├── tool4_bayesian_optimizer.py # 贝叶斯超参优化 (Optuna)
    ├── cache_guard.py           #   主缓存备份-恢复守护 (B6-12/13)
    └── checkpoint_manager.py    #   断点续传 checkpoint 管理 (H-4)

tests/                          # 单元测试 (pytest)
└── unit/                       #   B0-B6 修复的回归测试
```

## 因子开发

在 [factors/](file:///d:/TraeCode/基金轮动/fund-rotation/factors) 下新建 `<FactorName>.py`，实现统一接口：

```python
def signal(*args):
    df = args[0]        # 含 open/high/low/close/volume 等列的 DataFrame
    n = args[1]         # 因子参数
    factor_name = args[2]
    df[factor_name] = ...   # 计算并写入因子列
    return df
```

然后在 `config.py` 的 `pre_filter_factors` / `screening_factors` / `post_filter_factors` 中按格式引用即可。

## 配置说明

`config.py` 中的因子配置格式：

| 段落 | 字段 | 格式 | 示例 |
|---|---|---|---|
| 前置过滤 | `pre_filter_factors` | `(因子名, 参数, 规则, 保留)` | `('AvgAmount_Filter', (5, 500*10000), 'val:>=1', True)` |
| 打分排序 | `screening_factors` | `(因子名, 升序, 参数, 权重)` | `('ER', False, 30, 0.6)` |
| 后置过滤 | `post_filter_factors` | `(因子名, 参数, 规则, 保留)` | `('NATR_Pct', 20, 'pct:<40', True)` |

过滤规则支持：`rank:<N`（前 N 名）、`pct:<N`（前 N%）、`val:<op><N`（数值比较），操作符 `> >= < <= == !=`。

持仓关键参数（`holding_config`）：

| 字段 | 含义 |
|---|---|
| `holding_period` | 持仓周期（天数） |
| `max_holding_count` | 最大持仓基金数 |
| `reallocate_funds` | True=满仓再平衡，False=部分仓位 |
| `offset_list` | 调仓起始偏移天数 |
| `keep_holding_on_empty` | 选不出基金时是否继续持有旧仓 |

## 安全约束

[config_base.py](file:///d:/TraeCode/基金轮动/fund-rotation/config_base.py) 内置多道防线，防止历史误触再次发生：

- **P1-07**：回测窗口超过 5 年跨度或结束日期超过「当前年份+1」直接报错（拦截 2125-12-31 这类误触）。
- **P2-08**：`offset_list` 偏移天数硬上限 30 天，超过即拒绝（防止未来函数）。
- **P0-02**：企业微信 Webhook 凭据全部从环境变量注入，源码不出现明文。

## 数据目录

```
data/
├── fund-in-candle-csv/      # 基金 K 线 CSV (按基金代码分文件)
├── backtest_results/        # 回测结果 (Excel + HTML)
├── param_search/            # 参数搜索结果
├── param_optimization/      # 参数调优结果
├── factor_analysis/         # 因子分析结果
└── logs/                    # 运行日志
```

`data/` 已在 [.gitignore](file:///d:/TraeCode/基金轮动/fund-rotation/.gitignore) 中忽略，不会入库。

## 工具脚本

| 脚本 | 用途 | 额外依赖 |
|---|---|---|
| `tools/tool1_factor_analysis.py` | 因子 IC / ICIR / 相关性分析 | scipy, seaborn |
| `tools/tool2_factors_search.py` | 单因子参数网格搜索 | - |
| `tools/tool3_param_optimizer.py` | 持仓参数迭代搜索 | - |
| `tools/tool4_bayesian_optimizer.py` | 贝叶斯超参优化 + 可视化 | optuna, plotly |
| `tools/cache_guard.py` | 主缓存备份-恢复守护（tool2/3 共享） | - |
| `tools/checkpoint_manager.py` | tool2/3/4 断点续传 checkpoint 管理 | - |

## 测试

项目含 112 项单元测试，覆盖 P0-P3 全部修复（B0 基础设施 → B6 风格/可维护性）：

```bash
# 运行全部测试
.venv\Scripts\python.exe -m pytest tests/ -v --tb=short -W ignore::Warning

# 静态检查（无未使用 import / 死代码）
.venv\Scripts\python.exe -m pyflakes tools/ program/
```

测试组织：

| 文件 | 覆盖批次 | 重点 |
|---|---|---|
| `tests/unit/test_b0_infrastructure.py` | B0 | pytest 基础设施 / fixtures |
| `tests/unit/test_b1_critical.py` | B1 | C-1~C-5 Critical 数据正确性 |
| `tests/unit/test_b2_reproducibility.py` | B2 | H-1~H-5 可复现性 + CheckpointManager |
| `tests/unit/test_b3_ui_cache.py` | B3 | H-6~H-11 UI / 缓存一致性 |
| `tests/unit/test_b4_error_handling.py` | B4 | Medium 错误处理 / 日志 |
| `tests/unit/test_b5_boundary.py` | B5 | Medium 边界 / 资源 / 并发 |
| `tests/unit/test_b6_cache_guard.py` | B6 | cache_guard 公共模块 + pyflakes 清洁度 |

## 许可

本项目仅作学习与研究用途，不构成投资建议。回测结果不代表实盘表现。
