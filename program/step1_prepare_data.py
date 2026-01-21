"""
数据准备模块
"""

import os
import pandas as pd
import warnings
from datetime import datetime
from tqdm import tqdm
import config
from config import fund_path, min_kline_num, black_list, start_date, end_date

def load_fund_data(config_module):
    """
    从本地加载基金数据
    
    Parameters:
    config_module (module): 配置信息模块
    
    Returns:
    dict: 基金数据字典，key为基金代码，value为对应的DataFrame
    """
    fund_data = {}
    success_count = 0
    skip_count = 0
    type_skip_count = 0
    
    fund_type_filter = config_module.data_config.get('fund_type', ['股票型'])
    fund_path = config_module.fund_path
    
    if not os.path.exists(fund_path):
        print(f"基金数据路径不存在: {fund_path}")
        return fund_data
    
    csv_files = [f for f in os.listdir(fund_path) if f.endswith('.csv')]
    
    print("正在加载基金数据...")
    for file_name in tqdm(csv_files, desc="加载基金数据"):
        file_path = os.path.join(fund_path, file_name)
        try:
            df = pd.read_csv(file_path)
            
            if df.empty:
                skip_count += 1
                continue
            
            symbol = df['symbol'].iloc[0]
            name = df['name'].iloc[0]
            fund_type = df['type'].iloc[0] if 'type' in df.columns else 'unknown'
            
            if isinstance(fund_type_filter, list):
                if fund_type not in fund_type_filter:
                    type_skip_count += 1
                    continue
            else:
                if fund_type != fund_type_filter:
                    type_skip_count += 1
                    continue
            
            fund_data[symbol] = df
            success_count += 1
        except Exception as e:
            print(f"加载基金数据失败 {file_name}: {str(e)}")
            skip_count += 1
    
    print(f"基金数据加载完成，成功加载 {success_count} 只基金，类型不符跳过 {type_skip_count} 只基金，其他跳过 {skip_count} 只基金")
    return fund_data

def data_wrangling(fund_data, config_module):
    """
    数据清洗和预处理
    
    Parameters:
    fund_data (dict): 基金数据字典
    config_module (module): 配置信息模块
    
    Returns:
    dict: 清洗后的基金数据字典
    """
    cleaned_data = {}
    
    # 转换日期格式
    start_date = config_module.start_date
    end_date = config_module.end_date
    black_list = config_module.black_list
    min_kline_num = config_module.min_kline_num
    
    start_date_dt = datetime.strptime(start_date, '%Y-%m-%d')
    end_date_dt = datetime.strptime(end_date, '%Y-%m-%d')
    
    for symbol, df in fund_data.items():
        try:
            # 跳过黑名单基金（检查基金名称是否包含黑名单关键词）
            fund_name = df['name'].iloc[0] if not df.empty else ''
            if any(keyword in fund_name for keyword in black_list):
                continue
            
            # 检查数据行数是否足够
            if len(df) < min_kline_num:
                continue
            
            # 转换日期列为datetime类型
            df['date'] = pd.to_datetime(df['date'])
            
            # 筛选回测时间段内的数据
            df = df[(df['date'] >= start_date_dt) & (df['date'] <= end_date_dt)]
            
            # 检查筛选后是否还有数据
            if df.empty:
                print(f"基金 {symbol} 在回测时间段内无数据，跳过")
                continue
            
            # 重置索引
            df = df.reset_index(drop=True)
            
            # 添加到清洗后的数据字典
            cleaned_data[symbol] = df
            
        except Exception as e:
            print(f"处理基金数据 {symbol} 时出错: {str(e)}")
    
    return cleaned_data

def save_to_hdf(data):
    """
    保存数据到HDF文件
    
    Parameters:
    data (dict): 要保存的数据字典
    """
    try:
        # 定义固定的相对路径
        file_path = os.path.join('data', 'cache', 'market_data.h5')
        cache_dir = os.path.dirname(file_path)
        
        # 创建cache目录如果不存在
        if not os.path.exists(cache_dir):
            os.makedirs(cache_dir)
        
        # 保存到HDF文件
        with pd.HDFStore(file_path, mode='w') as store:
            for symbol, df in data.items():
                # 确保symbol是字符串类型
                symbol_key = str(symbol)
                store.put(symbol_key, df, format='table')
        print(f"数据已保存到 {file_path}")
    except Exception as e:
        print(f"保存数据到HDF文件失败: {str(e)}")
        # 打印更多调试信息
        for symbol, df in data.items():
            print(f"Symbol: {symbol}, Type: {type(symbol)}")

def prepare_data(config_module, skip_data_preparation=False):
    """
    准备数据主函数，支持条件跳过数据准备
    
    Parameters:
    config_module (module): 配置信息模块
    skip_data_preparation (bool): 是否跳过数据准备步骤，直接从HDF5文件加载数据
    
    Returns:
    dict: 准备好的基金数据
    """
    if skip_data_preparation:
        print("跳过数据准备步骤，直接从HDF5文件加载数据")
        return load_from_hdf_direct()
    else:
        print("开始准备数据...")
        
        # 忽略警告
        warnings.filterwarnings('ignore')
        
        # 加载基金数据
        fund_data = load_fund_data(config_module)
        
        # 数据清洗和预处理
        cleaned_data = data_wrangling(fund_data, config_module)
        
        # 保存清洗后的数据到HDF文件
        save_to_hdf(cleaned_data)
        
        return cleaned_data
    