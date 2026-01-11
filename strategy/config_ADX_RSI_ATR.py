"""
config_ADX_RSI_ATR_4.88
"""

# ====================================================================================================
# 因子配置
# ====================================================================================================

pre_filter_factors = [
    ('ADX', 20, 'pct:>80', False),  # 保留收盘价排名前50%的数据
]

screening_factors = [
    ('Rsi', False, 14, 1),
]

post_filter_factors = [
    ('ATR', 18, 'pct:>50', False),  # 保留收盘价排名前50%的数据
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
    'holding_period': 8,  # 持仓周期（天数）
    'max_holding_count': 5,  # 最大持仓基金数量
    'reallocate_funds': True,  # 是否启用资金重新分配（True:满仓模式, False:部分仓位模式）
    'offset_list': [0],  # 调仓起始偏移天数列表（[0]表示从第1天开始调仓）
}

# ====================================================================================================
# 回测时间配置
# ====================================================================================================

backtest_time_config = {
    'start_date': '2025-05-29',  # 回测开始时间
    'end_date': '2025-12-31',  # 回测结束时间
}

# ====================================================================================================
# 数据配置
# ====================================================================================================

data_config = {
    # 'fund_path': r"E:\fund\fund-in-candle-csv-",  # 基金数据路径
    'fund_path': r"data\fund-in-candle-csv-",  # 基金数据路径

    'black_list': ['债', '货币', '短融'],  # 基金交易拉黑名单
    'min_kline_num': 250 * 5,  # 最少上市天数（不满该K线根数的基金剔除）
}

# ====================================================================================================
# 策略配置
# ====================================================================================================

strategy_config = {
    'backtest_name': '基金后置过滤-优化版',  # 回测组名称
}

# ====================================================================================================
# 资金和费用配置
# ====================================================================================================

capital_config = {
    'initial_usdt': 100000,  # 初始资金
    'leverage': 1,  # 杠杆数
    'spot_c_rate': 1 / 1000,  # 现货手续费(包含滑点)
}

# ====================================================================================================
# 输出配置
# ====================================================================================================

output_config = {
    'output_path': 'data/回测结果',  # 输出路径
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
}

# ====================================================================================================
# 兼容性配置（保持原有变量名，确保向后兼容）
# ====================================================================================================

# 因子配置
holding_period = holding_config['holding_period']
max_holding_count = holding_config['max_holding_count']
reallocate_funds = holding_config['reallocate_funds']
offset_list = holding_config['offset_list']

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
