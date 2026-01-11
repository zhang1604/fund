# ETF基金多因子轮动策略使用说明

## 策略概述

该策略框架是一个基于多因子打分的ETF基金轮动策略，旨在通过量化分析选择表现优异的ETF基金并进行定期调仓，以获取超越市场的收益。

## 策略原理
1. **前置条件过滤**：通过前置计算因子值，筛选出符合要求的基金
2. **多因子选基金**：通过计算多个量化因子对ETF基金进行综合打分，根据规则进行排序
3. **后置条件过滤**：对排序后的基金，通过计算后置因子值，筛选出符合要求的基金
4. **定期调仓**：按照设定的调仓周期（如20天）重新评估基金表现并调整持仓
5. **分散投资**：每个调仓周期筛选出N只基金进行等权重配置

## 策略框架
data--存放数据
    cache--缓存数据
        market_data.h5--包含市场数据的HDF文件
        fund_data_with_factors.h5--包含因子的基金数据文件
    回测结果--回测结果
    参数搜索结果--参数搜索结果
    参数调优结果--参数调优结果.
    logs--存放日志文件

## 缓存机制说明
为了提高回测效率，避免重复的数据加载和因子计算过程，系统实现了智能缓存机制：

1. **数据加载缓存**：在`step1_prepare_data.py`中，基金数据加载和清洗完成后会自动保存到HDF文件中
2. **因子计算缓存**：在`step2_calculate_factors.py`中，因子计算完成后会自动保存到HDF文件中
3. **智能加载**：在`backtest.py`中，系统会自动检测是否存在缓存文件，如果存在则直接加载，否则重新执行相应步骤

注意：缓存文件的存储路径由`config.py`中的`fund_path`配置决定，默认存储在`fund_path`指定目录下的`cache`子目录中。
factors--存放因子数据
    Cci.py--计算Cci因子
    PctChange.py--计算涨跌幅因子
    ....
program--存放程序代码
    step1_prepare_data.py--准备数据
    step2_calculate_factors.py--计算因子
    step3_select_fund.py--选择基金
    step4_simulate_performance.py--回测策略 
config.py--存放配置文件
backtest.py--回测策略
param_search.py--参数搜索
param_turn.py--参数调优

## 因子功能模块
因子可以自行添加，要有扩展性，具体可以参考我给出factors文件中的因子格式

## 核心功能模块

### 1. 准备数据模块
- `load_fund_data()`：从本地(r'E:\fund\fund-in-candle-csv-')加载基金数据，使用进度条显示加载进度，最后显示成功加载和跳过的基金数量
- 具体的数据格式参考sh510020_example.csv
- `data_wrangling()`：删除数据行少于config.py中设置的min_data_rows的基金，删除config.py中设置的black_list = []中的基金，删除config.py中设置的回测时间段以外的数据start_date = '2021-01-01'  # 回测开始时间, end_date = '2024-12-31'  # 回测结束时间，调整为基金数据的实际结束时间
- 数据准备完成后自动保存到HDF缓存文件中，文件名为market_data.h5

### 2. 因子计算模块
- `pre_filter()`：根据config.py中设置的前置过滤条件，计算出前置过滤条件作为基金新的一列
- `daily_change()`：计算基金的每日变化率， df['daily_change'] = df['close'].pct_change()，将"sz159919，沪深300ETF"和"sz159952，创业板ETF"这两个基金数据作为基准数据，为后面比较基金表现提供基准。
- `factor_calculation()`：根据config.py中设置的因子以及权重计算基金的因子值，计算出的因子值增加在基金数据表中新的一列。然后对所有基金进行归一化，乘以权重后，计数出Total_Score，作为新的一列加载后面。
- `post_filtering()`：根据config.py中设置的后置过滤条件，计算出后置过滤条件作为基金新的一列
- 最后保存基金数据表为HDF文件，文件名fund_data_with_factors.h5。
- 前置过滤因子和后置过滤因子格式
- 因子采用factor.py中定义的因子，因子格式参考config_example.py给出的示例
- 因子计算完成后自动保存到HDF缓存文件中，文件名为fund_data_with_factors.h5

### 3. 选择基金
- `delete_pre_filter()`：删除前置过滤条件以外的基金
- `aggregate_factors()`：聚合所有基金数据，根据config.py中设置的持仓周期(持仓周期为天"1D"、周"1W"、月"1M")，筛选出按因子排名规则前N的基金
- `delete_post_filtering()`：在aggregate_factors()筛选出的前N只基金中，删除后置过滤条件以外的基金
- `maximum_limit()`：根据config.py中设置的最大持仓数量限制，只保留不超过最大持仓数量限制的基金
- `calculate_capital_growth()`：把以上筛选出来的基金作为每个周期的持仓，每次选出的基金均匀持仓，同时根据config.py中设置的初始资金、交易手续费，计算出每个周期的资金增长率等数据。
- 筛选格式参考config_example.py给出的示例

### 4. 基金回测表现
- `strategy_evaluation()`：根据计算出来的资金增长率等数据，计算出策略的年化收益率、夏普比率、最大回撤等指标，具体指标举例如下：
```
🎯 策略评价================
累积净值                           -0.63
年化收益                        -25.20%
最大回撤                        -63.16%
最大回撤开始时间    2021-01-02 00:00:00
最大回撤结束时间    2023-09-27 00:00:00
年化收益/回撤比                   -0.40
盈利周期数                        0
亏损周期数                        998
胜率                             0.00%
每周期平均收益                   -0.10%
盈亏收益比                         0.00
单周期最大盈利                    -0.10%
单周期最大亏损                     -0.10%
收益率标准差                      0.00%
```

- `monthly_return()`：计算出每个月的收益率，具体如下：
```
🗓️ 分月收益率================
                    涨跌幅
date
2022-12          -2.96%
2023-01          -2.96%
2023-02          -2.67%
2023-03          -2.96%
2023-04          -2.86%
2023-05          -2.96%
2023-06          -2.86%
2023-07          -2.96%
2023-08          -2.96%
2023-09          -2.57%
```

- **交互式可视化**：绘制详细的资金曲线分析图，包含三个子图：
  - 资金曲线：显示策略净值和基准指数
  - 持仓基金数量：显示每个调仓周期的持仓基金数量
  - 日收益率：显示每日的收益率柱状图
  
  可视化支持以下交互功能：
  - 鼠标悬停在持仓基金数量曲线上时，会显示当前日期的持仓基金名称和数量
  - 支持缩放、平移等标准Plotly交互功能
  - 生成的HTML文件可以在浏览器中打开，支持离线查看

### 5. 其他
- 每笔交易都生成日志保存在data/logs/backtest_name参数/下，日志文件名格式为"yyyy-mm-dd_hh-mm-ss.log"，日志内容包括交易时间、交易基金、交易金额、交易手续费、交易后的资金余额等。
- 以上的函数可以更具实际开发过程增减
- 以上函数都要为后面主要功能模块预留接口

## 主要功能模块功能模块

### config.py
**前置过滤因子配置**
```python
pre_filter_factors = [
    # 格式: (因子名称, 因子参数, 过滤规则, 是否保留满足条件的数据)
    # 支持三种过滤规则:
    # - rank: 排名过滤 (如 'rank:<10' 仅保留前10名)
    # - pct: 百分比过滤 (如 'pct:<0.8' 仅保留前80%)
    # - val: 数值过滤 (如 'val:<0.1' 仅保留小于0.1的数据)
    # 支持的操作符: >, >=, <, <=, ==, !=
    ('PctChange', 100, 'pct:>=0.5', True),  # 保留收盘价排名前50%的数据
]
```

**筛选因子配置**
```python
screening_factors = [
    # 格式: (因子名称, 排序方式, 因子参数, 因子权重)
    # 排序方式: True为升序(从小到大), False为降序(从大到小)
    ('PctChange', False, 20, 1),  # 20日涨跌幅，降序，权重1
]
```

**后置过滤因子配置**
```python
post_filter_factors = [
    # 格式: (因子名称, 因子参数, 过滤规则, 是否保留满足条件的数据)
    ('Cci', 100, 'rank:<5', True),  # 保留总分排名前5的数据
]
```

**持仓周期配置**
```python
holding_period = '1W'  # 持仓周期为天"1D"、周"1W"、月"1M"
```

### backtest.py
- 主回测程序，依次执行：数据准备、因子计算、基金选择、回测模拟和性能评估
- 支持智能缓存机制，自动检测并加载缓存文件
- 输出策略评价结果和可视化图表

### param_search.py
- 采用迭代的形式对1-2个参数进行搜索最优收益率
- 2种模式选择：夏普比例作为目标函数；累积净值最为目标函数
- 结果保存到data/参数搜索结果/config中的"backtest_name"参数/
- 将结果绘制成柱状图，横坐标为参数值，按每年分割，纵坐标为目标函数值，标题为参数搜索结果，保存为png文件。

### param_turn.py
- 采用贝叶斯优化算法所有参数进行调优
- 2种模式选择：夏普比例作为目标函数；累积净值最为目标函数
- 结果保存到data/参数调优结果/config中的"backtest_name"参数/
- 对参数进行稳定性分析进行可视化，并且生成一个分析报告，保存下来

## 重要更新和修复记录

### 2024年12月重要修复
1. **因子计算函数名匹配问题修复**
   - 问题：在动态导入因子模块时，函数命名规范存在不一致，导致出现"module 'factors.PctChange' has no attribute 'calculate_pctchange'"错误
   - 解决方案：在`step2_calculate_factors.py`中实现了动态camelCase到snake_case的转换，确保正确调用因子计算函数
   - 代码改进：
     ```python
     # 动态导入因子模块
     factor_module = importlib.import_module(f'factors.{factor_name}')
     # 构造函数名，将大写字母前加上下划线并转为小写
     func_name = 'calculate_' + ''.join(['_' + c.lower() if c.isupper() and i > 0 else c.lower() for i, c in enumerate(factor_name)]).lstrip('_')
     factor_func = getattr(factor_module, func_name)
     ```

2. **关键排名计算逻辑修复**
   - 问题：在`delete_post_filtering`函数中，排名计算是在单个基金内部进行的，而不是在整个基金集合中进行比较，导致后置过滤结果不准确
   - 解决方案：修改了排名计算逻辑，在后置过滤前预先计算所有基金的因子值，然后在整个基金集合中计算排名
   - 代码改进：
     ```python
     # 为排名过滤预先计算所有基金的最新因子值
     factor_values_dict = {}
     for factor_info in post_filter_factors:
         factor_name, factor_param, filter_rule, keep_condition = factor_info
         if filter_rule.startswith('rank:'):
             # 收集所有基金的最新因子值用于排名计算
             factor_values = []
             for symbol, df in fund_data.items():
                 if factor_name in df.columns and not df.empty:
                     latest_value = df[factor_name].iloc[-1]
                     factor_values.append((symbol, latest_value))
             factor_values_dict[factor_name] = factor_values
     ```

3. **测试数据适配优化**
   - 问题：对于小规模测试数据集（仅3只基金），默认的后置过滤条件过于严格导致筛选结果为空
   - 解决方案：调整了config.py中的后置过滤条件，使其更适合小规模测试数据集

### 2024年12月新增功能
1. **进度条显示优化**
   - 新增：在数据加载过程中使用进度条显示加载进度，替代原来逐个显示基金的模式
   - 优化：最后统一显示成功加载和跳过的基金数量，界面更加简洁清晰

2. **智能缓存机制**
   - 新增：实现数据加载和因子计算结果的自动缓存功能，显著提升回测效率
   - 新增：在回测启动时自动检测缓存文件，如果存在且有效则直接加载使用
   - 新增：缓存文件失效检查机制，确保使用最新的数据进行回测

3. **交互式可视化**
   - 新增：使用Plotly实现了详细的资金曲线分析图
   - 新增：支持鼠标悬停显示当前持仓基金信息的交互功能
   - 新增：提供了matplotlib静态可视化的备用方案，确保在没有Plotly的环境下仍能生成图表

### 2025年12月重要修复
1. **导入错误修复**
   - 问题：在`backtest.py`中导入了不存在的`simulate_performance`函数，导致程序无法运行
   - 解决方案：修复了导入语句，移除了不存在的函数引用
   - 代码改进：
     ```python
     # 修复前
     from program.step4_simulate_performance import simulate_performance, evaluate_strategy, evaluate_strategy_detailed
     # 修复后
     from program.step4_simulate_performance import evaluate_strategy, evaluate_strategy_detailed
     ```

2. **calculate_max_drawdown函数完整性修复**
   - 问题：该函数只有函数定义和部分实现，没有返回值
   - 解决方案：完整实现了最大回撤计算逻辑，包括最大回撤、开始结束位置、恢复位置等信息的计算
   - 代码改进：
     ```python
     def calculate_max_drawdown(capital_values):
         # 计算累计最高净值
         cummax = capital_values.cummax()
         
         # 计算回撤
         drawdown = (capital_values - cummax) / cummax
         
         # 计算最大回撤及其位置
         max_dd = drawdown.min()
         max_dd_idx = drawdown.idxmin()
         
         # 计算最大回撤开始和结束位置
         peak_before_max_dd = cummax.loc[:max_dd_idx].idxmax()
         
         # 找到回撤结束位置（净值恢复到前期高点）
         recovery_idx = None
         if max_dd_idx < len(capital_values) - 1:
             recovery_values = capital_values.loc[max_dd_idx:]
             recovery_peak = cummax.loc[max_dd_idx]
             recovery_mask = recovery_values >= recovery_peak
             if recovery_mask.any():
                 recovery_idx = recovery_values[recovery_mask].index[0]
         
         return {
             'max_drawdown': max_dd,
             'max_drawdown_idx': max_dd_idx,
             'max_drawdown_start_idx': peak_before_max_dd,
             'max_drawdown_end_idx': recovery_idx,
             'drawdown_series': drawdown
         }
     ```

这些修复和新增功能确保了策略能够正确运行并产生有效的基金筛选结果，同时大幅提升了用户体验和回测效率。

### 2026年1月重要更新
1. **数据获取方式升级**
   - 问题：原使用 akshare 获取基金数据存在除权问题，数据不准确
   - 解决方案：改用 mootdx 库获取基金数据，提高数据准确性和稳定性
   - 代码改进：
     ```python
     from mootdx.quotes import Quotes
     client = Quotes.factory(market='std')
     
     def getklinse(symbol, start_date, end_date):
         data = client.bars(symbol=symbol, frequency=9, start=start_date, offset=100)
     ```

2. **数据获取优化**
   - 新增：批量获取从2020年开始的历史数据，不再限制为最新500条
   - 新增：每获取50个基金数据后暂停1秒，避免服务器压力过大
   - 代码改进：
     ```python
     for i, symbol in enumerate(symbols):
         data = getklinse(symbol, start_date, end_date)
         if (i + 1) % 50 == 0:
             time.sleep(1)
     ```

3. **代码模块化重构**
   - 问题：backtest.py 中功能过于集中，代码可维护性差
   - 解决方案：将 save_backtest_results_to_excel 函数移至 step4_simulate_performance.py
   - 优化：整理 backtest.py 的 import 语句，遵循 PEP 8 标准
   - 优化：将 webhook_url 配置移至 config.py，实现配置集中管理

4. **进度条功能增强**
   - 新增：为前置过滤、因子聚合、后置过滤函数添加进度条显示
   - 优化：每个函数只显示一个总进度条，避免多个进度条造成视觉混乱
   - 代码改进：
     ```python
     from tqdm import tqdm
     
     def delete_pre_filter(fund_data, pre_filter_factors):
         for symbol in tqdm(fund_data.keys(), desc="前置过滤"):
             # 处理逻辑
     ```

5. **因子优化模块重构**
   - 新增：将过滤因子和筛选因子拆分成两个独立配置区域
   - 新增：添加开关控制，支持互斥启动区域1（过滤因子优化）或区域2（筛选因子优化）
   - 优化：未开启的优化区域自动使用 config.py 中的参数配置
   - 代码改进：
     ```python
     # 开关控制：True=开启过滤因子优化，False=开启筛选因子优化
     ENABLE_FILTER_OPTIMIZATION = True
     
     if ENABLE_FILTER_OPTIMIZATION:
         # 执行过滤因子优化
         filter_factor_names = ['MACDDif', 'Rsi']
         # 筛选因子使用 config.py 配置
     else:
         # 执行筛选因子优化
         screening_factor_names = ['bias_signal', 'ADX']
         # 过滤因子使用 config.py 配置
     ```

6. **输出目录配置优化**
   - 优化：将 output_dir 配置移至 if __name__ == '__main__': 中，方便用户自定义输出路径
   - 代码改进：
     ```python
     if __name__ == '__main__':
         OUTPUT_DIR = 'data/参数搜索结果'
         results_df, csv_path, image_path = run_simple_optimization(
             factor_name=factor_name,
             param_values=param_values,
             output_dir=OUTPUT_DIR
         )
     ```

这些更新进一步提升了策略框架的模块化程度、可维护性和用户体验，使参数优化更加灵活高效。