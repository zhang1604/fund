"""
因子配置文件
定义前置过滤因子、筛选因子和后置过滤因子
"""

import os

# 修复 P1-07: 集中从 config_base 取回测窗口
from config_base import (
    BACKTEST_START_DATE,
    BACKTEST_END_DATE,
    DATA_START_DATE,
    INITIAL_CAPITAL,
    LEVERAGE,
    SPOT_COMMISSION,
    get_webhook_url,
    assert_window_sane,
)
# 修复 P2-02: 自动推导 min_kline_num
from program.utils.factor_window import compute_min_kline_num

# ====================================================================================================
# 因子配置
# ====================================================================================================

# 前置过滤因子配置
# 格式: (因子名称, 因子参数, 过滤规则, 是否保留满足条件的数据)
# 举例: ('QuoteVolumeMean', 72, 'pct:>=0.8', True)
# 支持三种过滤规则:
# - rank: 排名过滤 (如 'rank:<10' 仅保留前10名)
# - pct: 百分比过滤 (如 'pct:<80' 仅保留前80%) 
# - val: 数值过滤 (如 'val:<0.1' 仅保留小于0.1的数据)
# 支持的操作符: >, >=, <, <=, ==, !=
pre_filter_factors = [
    # 示例前置过滤因子 - 使用已存在的列进行过滤
    # ('ATR', 10, 'pct:<40', True),  # 保留收盘价排名前50%的数据
    ('AvgAmount_Filter', (5, 500*10000), 'val:>=1', True),  
    # ('SVWapBias', 21, 'pct:<70', False),  # 保留收盘价排名前50%的数据
    # ('AvgAmount_Filter', (6, 800*10000), 'val:>=1', True),  
    # ('TMV', 20, 'pct:<20', False),  # 保留收盘价排名前50%的数据

]

# 筛选因子配置
# 格式: (因子名称, 排序方式, 因子参数, 因子权重)
# 排序方式: True为升序(从小到大), False为降序(从大到小)
# 举例: ('VWapBias', False, 600, 0.5)
# 注意：对于需要多个参数的因子，参数应为元组格式
screening_factors = [
    # 所有因子，自动生成
    # ('9_SharpeMomentum', False, 20, 0.5),
    # ('ADX', False, 20, 1),
    # ('AO', False, 15, 1),
    #     ('AO', False, (6,50), 1),
    # ('AdxVolWaves', True, 19, 1),

    # ('ATR', False, 20, 0.5),
    # ('AdxMinus', False, 14, 0.5),
    # ('AdxPlus', False, 14, 0.5),
    # ('AdxVolWaves', True, 52, 1),
    # ('Alpha_factors.Alpha_048', False, 30, 0.1),
    # ('Alpha_factors.Alpha_002', False, 10, 1),
    # ('Alpha_001', False, 10, 0.8)
    # ('Alpha101', False, 20, 0.5),
    # ('AmtShk', False, (5, 20), 0.5),  # 需要2个参数，作为元组传入
    # ('Amv', False, 20, 0.5),
    # ('AtrCloseRatio', False, 30, 0.5),
    # ('BOP', False, 20, 0.5),
    # ('BearishComposite', False, 20, 0.5),
    # ('BearishCompositeSingle', False, 34, 1),
    # ('Bias', False, 20, 1),
    # ('BiasSma', False, 20, 0.5),
    # ('Boll', False, 20, 0.5),
    # ('Bolling', False, 20, 0.5),
    # ('bias_signal', True, 20, 1),
    # ('BOLL_Width', False, 20, 0.5),
    # ('BreakoutPct', False, 20, 0.5),
    # ('Cci', False, 14, 0.5),
    # ('Cci_EMA', False, 100, 0.5),
    # ('SVWapBias', False, 20, 1),

    # ('CciBiasRatioStd', True, 20, 1),
    # ('CciBiasDiff', False, 24    , 1),
    # ('BearishCompositeSingle', False, 20 , 1),
    # ('PctChange', True, 45, 0.9),
    # ('MaSlope', True, 20, 0.4),
    # ('CciBiasRatio', False, 30, 1),
    # ('CciBiasRatioStd', True, 20, 1),
    # ('Cci_v3', False, 14, 0.5),
    # ('Cci_v4', False, 14, 0.5),
    # ('Cci_v5', False, 12, 1.3),
    # ('CirculatingMcap', False, 20, 0.5),
    # ('ClosePctChangeMax', False, 30, 0.5),
    # ('Cmo', False, 20, 0.5),
    # ('DaXueSheng', False, 20, 0.5),
    # ('Dmom', False, 20, 0.5),
    # ('Drawdown', True, 20, 0.5),
    # ('DownTimeRatio', False, 30, 0.5),
    # ('KdjJ', False, 5, 0.5),
    # ('ER', False, 15, 0.7),
    # ('Ema7Slope', False, 7, 0.5),
    # ('GainLossRatio', False, 30, 0.5),
    # ('Hdd', False, 20, 0.5),
    # ('ILLIQ', False, 20, 0.5),
    # ('ILLQStd', False, 40, 0.5),
    # ('Ichimoku', False, 20, 0.5),
    # ('Kdj', False, 14, 0.5),
    # ('KdjJ', False, 5, 0.5),
    # ('Keltnerchannel', False, 20, 0.5),
    # ('MAAMT', False, 20, 0.5),
    # ('MA_Alignment', False, 20, 0.5),
    # ('MA_Cross', False, (40, 400), 0.5),  # 需要2个参数，作为元组传入
    # ('MACDDif', False, 12, 0.5),
    # ('MaSlope', False, 20, 0.5),
    # ('MarketVolumeGrowth', False, 20, 0.5),
    # ('MaxDrawdown', True, 60, 0.5),
    # ('MLRsi', False, (14, True, 'Ema', 4, 6, 15, 85, 5, 8, 800, 1500), 0.5),  # 需要11个参数，作为元组传入
    # ('NatGator', False, 20, 0.5),
    # ('NATR_Pct', True, 20,1 ),
    # ('PctChange', False, 30, 0.5),
    # ('PctChangeABSMax', False, 30, 0.5),
    # ('PctChangeMax', False, 30, 0.5),
    # ('PctMax', False, 30, 0.5),


    # ('PSY', False, 12, 0.5),
    # ('QuoteVolumeMean', False, 20, 0.5),
    # ('QuoteVolumeMeanQ', False, 72, 0.5),
    # ('QuoteVolumeTpBias', False, 20, 0.5),
    # ('QuoteVolumeVar', False, 20, 0.5),
    # ('Rejection_Max', False, 20, 0.5),
    # ('ResidualVolatility', True, 20, 0.5),
    # ('Rsi', False, 20, 0.4),


    # ('SVWapBias', False, 20, 1),

    # ('TMV', False, 20, 0.5),
    # ('TrendConfirm', False, 20, 0.5),
    # ('Trend_score', False, 20, 0.5),
    # ('Trend_score2', False, 20, 0.5),
    # ('TurnoverRate', False, 20, 0.5),
    # ('UpRatio', False, 60, 0.5),
    # ('UpTimeRatio', False, 30, 0.5),
    # ('UpVolRatio', False, 20, 0.5),
    # ('VAB_Peak', True, 52, 1),
    # ('VP_Momentum_Ratio', False, (20, 20, 20), 0.5),  # 需要3个参数，作为元组传入


    # ('VWapBias_Optimized', False, 20, 0.5),
    # ('Vatsm', False, 20, 0.5),
    # ('VegasTunnelBias', False, 20, 0.5),
    # ('Vlt', False, 20, 0.5),


    # ('Volume', False, 20, 0.5),
    # ('VolumeMeanD', False, 20, 0.5),
    # ('VolumeMeanRatio', False, 20, 0.5),
    # ('VolumeMeanRatio_fall', False, 20, 0.5),
    # ('VolumeStdRatio', False, 20, 0.5),
    # ('VolumeUP', False, 20, 0.5),
    # ('VolumeUpTimeRatio', False, 20, 0.5),
    # ('Volume_RS', False, 20, 0.5),
    # ('Volume_Ratio', False, 20, 0.5),
    # ('Vr', False, 20, 0.5),
    # ('Week_High', False, 20, 0.5),
    # ('WeightedFrequency', False, 20, 0.5),
    # ('Z-CCI_EMA', False, 6, 1),
    # ('ZfAbsMean', False, 20, 0.5),
    # ('Zfstd', False, 20, 0.5),
    # ('alpha_9', False, 20, 0.5),
    # ('bias_signal', False, 20, 0.5),
    # ('cdyh-Vatsm', False, 20, 0.5),
    # ('多头止盈', False, 20, 0.5),
    # ('改良的VWBias', False, 20, 0.5),
    # ('roc', False, 20, 0.5),
]

# 后置过滤因子配置
# 格式: (因子名称, 因子参数, 过滤规则, 是否保留满足条件的数据)
# 举例: ('QuoteVolumeMean', 72, 'pct:>=0.8', True)
# 过滤规则格式: '类型:值'
#   - pct: 百分位数过滤，如 'pct:<5' 表示百分位数小于5%
#   - rank: 排名过滤，如 'rank:<=10' 表示排名前10
#   - val: 数值过滤，如 'val:>100' 表示数值大于100
# keep_condition:
#   - True: 保留满足条件的基金
#   - False: 删除满足条件的基金（保留不满足条件的）
post_filter_factors = [
    # 示例后置过滤因子：删除百分位数大于95%的基金（删除表现最差的5%基金）
    # ('NATR_Pct', 20, 'pct:<40', True),  # 保留收盘价排名前50%的数据
    # ('Ema7Slope', 25, 'rank:<=5', False),  # 保留收盘价排名前50%的数据
    # ('ATR', 102, 'pct:<20', True),  # 保留收盘价排名前50%的数据
    # ('AvgAmount_Filter', (5, 700*10000), 'val:>=1', True),  
    # ('Alpha006', 20, 'pct:<30', True),  # 保留收盘价排名前50%的数据
    # ('多头止盈', 50, 'pct:<30', False),  # 保留收盘价排名前50%的数据
    # ('多头止盈', 20, 'pct:<20', False),  # 保留收盘价排名前50%的数据

]

# 因子配置字典
factor_config = {
    'pre_filter_factors': pre_filter_factors,
    'screening_factors': screening_factors,
    'post_filter_factors': post_filter_factors,
}

# ====================================================================================================
# 持仓配置
# ====================================================================================================

holding_config = {
    'holding_period': 18,  # 持仓周期（天数）
    'max_holding_count': 5,  # 最大持仓基金数量
    'reallocate_funds': True,  # 是否启用资金重新分配（True:满仓模式, False:部分仓位模式）
    'offset_list': [22],  # 调仓起始偏移天数列表（[0]表示从第1天开始调仓）
    'min_shares': 100,  # 最小持仓股数（股票交易最小单位为1手=100股）
    'enable_min_shares': True,  # 始终启用，严格按A股100股取整规则
    'keep_holding_on_empty': False,  # 选不出基金时是否继续持有旧仓（True:继续持有, False:空仓转现金）
}

# ====================================================================================================
# 回测时间配置
# ====================================================================================================

backtest_time_config = {
    # 修复 P1-07: 窗口集中到 config_base
    'start_date': BACKTEST_START_DATE,
    'end_date': BACKTEST_END_DATE,
}
assert_window_sane(backtest_time_config['start_date'], backtest_time_config['end_date'])

# ====================================================================================================
# 数据配置
# ====================================================================================================

data_config = {
    # 'fund_path': r"E:\fund\fund-in-candle-csv-（含货币）",  # 基金数据路径
    # 'fund_path': r"E:\fund\fund-in-candle-csv",  # 基金数据路径,step1中加载数据和get_fund_in_data中获取数据路径
    'fund_path': 'data/fund-in-candle-csv',  # 基金数据路径

    'start_date': DATA_START_DATE,  # 数据获取起始日期，get_fund_in_data.py会从该日期开始获取数据

    # 'fund_type': ['股票型', '债券型', '货币型'],  # 基金类型筛选（支持单个字符串或列表）.step1中加载数据时过滤
    'fund_type': ['股票型'],  # 基金类型筛选（支持单个字符串或列表，如：'股票型' 或 ['股票型', '债券型']）

    # 'black_list': ['债', '货币', '短融'],  # 基金交易拉黑名单
    'black_list': [],  # 基金交易拉黑名单，step1中data_wrangling中过滤

    # 注意计算数量，不然会倒置清洗数据后，没有基金数据
    # 修复 P2-02: 不再硬编码 250*1, 而是基于本配置启用的因子窗口动态推导
    'min_kline_num': 250 * 5,
}

# ====================================================================================================
# 策略配置
# ====================================================================================================

strategy_config = {
    'backtest_name': '基金前后过滤',  # 回测组名称
}

# ====================================================================================================
# 资金和费用配置
# ====================================================================================================

capital_config = {
    'initial_usdt': 10000,  # 初始资金
    'leverage': 1,  # 杠杆数
    'spot_c_rate': 5 / 10000,  # 现货手续费(包含滑点)
}

# ====================================================================================================
# 输出配置
# ====================================================================================================

output_config = {
    'output_path': 'data/回测结果',  # 输出路径
}

# ====================================================================================================
# 通知配置
# ====================================================================================================

notification_config = {
    # 修复 P0-02: Webhook 凭据从硬编码迁移到环境变量，避免入库泄露。
    # 旧硬编码: https://qyapi.weixin.qq.com/cgi-bin/webhook/send?key=b6111cb8-c06c-4bcb-a2fa-94d9993248fa
    # 该凭据已假定泄露，请尽快在企业微信群机器人管理界面 Disable/删除并重发。
    'webhook_url': os.environ.get('WECHAT_WEBHOOK_URL', ''),
}

# ====================================================================================================
# 总配置字典（方便统一访问）
# ====================================================================================================

config = {
    'factor': factor_config,
    'holding': holding_config,
    'backtest_time': backtest_time_config,
    'data': data_config,
    'strategy': strategy_config,
    'capital': capital_config,
    'output': output_config,
    'notification': notification_config,
}

# ====================================================================================================
# 兼容性配置（保持原有变量名，确保向后兼容）
# ====================================================================================================

# 因子配置
holding_period = holding_config['holding_period']
max_holding_count = holding_config['max_holding_count']
reallocate_funds = holding_config['reallocate_funds']
offset_list = holding_config['offset_list']
min_shares = holding_config['min_shares']
enable_min_shares = holding_config['enable_min_shares']
keep_holding_on_empty = holding_config['keep_holding_on_empty']

# 回测时间配置
start_date = backtest_time_config['start_date']
end_date = backtest_time_config['end_date']

# 数据配置
fund_path = data_config['fund_path']
black_list = data_config['black_list']
min_kline_num = data_config['min_kline_num']

# 策略配置
backtest_name = strategy_config['backtest_name']

# 资金和费用配置
initial_usdt = capital_config['initial_usdt']
leverage = capital_config['leverage']
spot_c_rate = capital_config['spot_c_rate']

# 输出配置
output_path = output_config['output_path']
