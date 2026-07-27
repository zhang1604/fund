# -*- coding: utf-8 -*-
"""场内 ETF 基金数据获取模块（同花顺数据源）

通过 akshare 获取所有场内 ETF 基金列表，通过 mootdx 获取 K 线数据并更新。
支持多线程并发与进度条显示。
"""

import pandas as pd
import akshare as ak
from mootdx.quotes import Quotes
from mootdx.contrib.adjust import get_adjust_year
import os
from datetime import datetime
from concurrent.futures import ThreadPoolExecutor, as_completed
from tqdm import tqdm
import threading
import sys
sys.path.append(os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))
import config

pd.set_option('display.max_rows', 5000)
pd.set_option('expand_frame_repr', False)
pd.set_option('display.unicode.ambiguous_as_wide', True)
pd.set_option('display.unicode.east_asian_width', True)

current_date = datetime.now().strftime("%Y%m%d")
response = ak.fund_etf_spot_ths(date=current_date)
symbol_list = response['基金代码'].tolist()

print_lock = threading.Lock()

def safe_print(*args, **kwargs):
    """线程安全的打印函数"""
    with print_lock:
        print(*args, **kwargs)

# MC-9 修复: TDX 服务器 IP 从环境变量读取，支持多 IP 轮询回退
# 原 bug: 硬编码 '101.227.73.79'，服务器不可用时无法切换
TDX_SERVER_IPS = os.environ.get('TDX_SERVER_IPS', '').split(',') if os.environ.get('TDX_SERVER_IPS') else []
TDX_SERVER_PORT = int(os.environ.get('TDX_SERVER_PORT', '7709'))

def _create_tdx_client():
    """尝试按顺序连接 TDX 服务器，返回首个可用客户端
    
    如果环境变量 TDX_SERVER_IPS 未设置，则使用配置文件中最快的服务器
    """
    import json
    
    # 如果指定了 TDX_SERVER_IPS，按顺序尝试
    if TDX_SERVER_IPS and TDX_SERVER_IPS[0]:
        for ip in TDX_SERVER_IPS:
            ip = ip.strip()
            if not ip:
                continue
            try:
                client = Quotes.factory(market='std', ip=ip, port=TDX_SERVER_PORT)
                return client
            except Exception as e:
                safe_print(f"⚠️ TDX 服务器 {ip}:{TDX_SERVER_PORT} 连接失败: {e}，尝试下一个")
        raise RuntimeError(f"所有指定的 TDX 服务器均不可用: {TDX_SERVER_IPS}")
    
    # 否则从配置文件读取服务器列表
    try:
        config_path = os.path.expanduser("~/.mootdx/config.json")
        if os.path.exists(config_path):
            with open(config_path, 'r') as f:
                config = json.load(f)
            if 'SERVER' in config and 'HQ' in config['SERVER']:
                servers = config['SERVER']['HQ']
                # 尝试前几个服务器
                for server_info in servers[:3]:
                    _, ip, port = server_info
                    try:
                        client = Quotes.factory(market='std', ip=ip, port=port)
                        safe_print(f"✅ 已连接到 TDX 服务器 {ip}:{port}")
                        return client
                    except Exception as e:
                        safe_print(f"⚠️ TDX 服务器 {ip}:{port} 连接失败，尝试下一个")
                        continue
    except Exception as e:
        safe_print(f"⚠️ 从配置文件读取服务器失败: {e}")
    
    raise RuntimeError("无法连接到任何 TDX 服务器，请检查网络连接")

# 创建全局的 mootdx 客户端
tdx_client = _create_tdx_client()


def getklinse(symbol, max_retries=1, factor='01'):
    """
    使用同花顺复权数据获取K线数据
    
    Parameters:
    - symbol: 股票代码，格式如 "515880"
    - max_retries: 最大重试次数
    - factor: 复权类型，"00" 不复权，"01" 前复权，"02" 后复权
    
    Returns:
    - pd.DataFrame: 包含K线数据的DataFrame
    """
    for attempt in range(max_retries):
        try:
            start_date_str = config.data_config.get('start_date', '2020-01-01')
            start_date = datetime.strptime(start_date_str, '%Y-%m-%d')
            
            current_year = datetime.now().year
            all_data = []
            
            for year in range(current_year, start_date.year - 1, -1):
                try:
                    df = get_adjust_year(symbol=symbol, year=str(year), factor=factor)
                    
                    if df is None or df.empty:
                        continue
                    
                    df = df.reset_index()
                    
                    if 'date' not in df.columns:
                        continue
                    
                    df['date'] = pd.to_datetime(df['date'])
                    
                    df = df[df['date'] >= start_date]
                    
                    if not df.empty:
                        all_data.append(df)
                        
                except Exception as e:
                    safe_print(f"获取 {symbol} {year} 年数据失败: {e}")
                    continue
            
            if all_data:
                combined_data = pd.concat(all_data, ignore_index=True)
                combined_data = combined_data.drop_duplicates(subset=['date'], keep='last')
                combined_data = combined_data.sort_values(by='date', ascending=False).reset_index(drop=True)
                
                required_columns = ['date', 'open', 'close', 'high', 'low', 'volume', 'amount']
                available_columns = [col for col in required_columns if col in combined_data.columns]
                if available_columns:
                    combined_data = combined_data[available_columns]
                    return combined_data
                else:
                    safe_print(f"数据列不完整，跳过 {symbol}")
                    return pd.DataFrame()
            else:
                safe_print(f"Data is empty for {symbol}. Retrying ({attempt + 1}/{max_retries})...")
                
        except Exception as e:
            safe_print(f"Error fetching data for {symbol}: {e}. Retrying ({attempt + 1}/{max_retries})...")

    safe_print(f"Failed to fetch data for {symbol} after {max_retries} retries.")
    return pd.DataFrame()


def data_wrangling(symbol, df):
    if df is None or df.empty:
        return None, symbol

    # 确保date列存在并转换为datetime类型
    if 'date' in df.columns:
        df['date'] = pd.to_datetime(df['date'])
        df.sort_values(by='date', inplace=True)
    df['symbol'] = symbol
    fund_name = response.loc[response['基金代码'] == symbol, '基金名称'].values
    df['name'] = fund_name[0] if len(fund_name) > 0 else ''
    fund_type = response.loc[response['基金代码'] == symbol, '基金类型'].values
    df['type'] = fund_type[0] if len(fund_type) > 0 else ''
    return df


def update_data_csv(symbol, df, mode='append'):
    """
    更新CSV文件的函数

    参数:
    - symbol: 交易对名称
    - df: 要保存的数据框
    - mode: 更新模式，可以是 'append' (追加) 或 'overwrite' (覆盖)
    """
    save_dir = config.data_config.get('fund_path')
    if not os.path.exists(save_dir):
        os.makedirs(save_dir)
    # 构建文件路径
    filename = f"{symbol}.csv"
    csv_file_path = os.path.join(save_dir, filename)

    # 修复：检查df是否为空
    if df is None or df.empty:
        safe_print(f"数据为空，跳过保存: {symbol}")
        return None

    # 如果文件存在且模式为追加
    if os.path.exists(csv_file_path) and mode == 'append':
        try:
            # 读取现有数据
            existing_df = pd.read_csv(csv_file_path)

            # 确定时间列名
            time_column = 'candle_begin_time' if 'candle_begin_time' in df.columns else 'date'

            # 确保日期列是datetime类型
            existing_df[time_column] = pd.to_datetime(existing_df[time_column])
            df[time_column] = pd.to_datetime(df[time_column])

            # 合并数据，相同时间戳用新数据覆盖旧数据
            combined_df = pd.concat([existing_df, df], ignore_index=True)
            combined_df = combined_df.drop_duplicates(subset=[time_column], keep='last')  # 保留新数据（新数据在后面）
            combined_df = combined_df.sort_values(by=time_column).reset_index(drop=True)
            
            # 计算更新的数据量
            new_count = len(combined_df) - len(existing_df)
            updated_count = len(df[df[time_column].isin(existing_df[time_column])])
            
            if new_count > 0 or updated_count > 0:
                combined_df.to_csv(csv_file_path, index=False)
                safe_print(f"已更新：{symbol} 新增 {new_count} 条，覆盖 {updated_count} 条，现有 {len(combined_df)} 条记录")
                return combined_df
            else:
                safe_print(str(symbol) + "没有新数据")
                return df
        except Exception as e:
            safe_print(f"更新数据时出错: {e}，更新失败")
            return df
    else:
        # 直接保存数据（覆盖或创建新文件）
        df.to_csv(csv_file_path, index=False)
        # safe_print(f"已保存：{symbol}的数据，共获取 {len(df)} 条记录")
        # safe_print(f"数据已保存到：{csv_file_path}")
        return df


def process_symbol(symbol):
    """
    处理单个交易对的函数，用于多线程执行
    """
    try:
        # 获取原始数据
        raw_data = getklinse(symbol)

        # 处理数据
        processed_data = data_wrangling(symbol, raw_data)

        # 修复：正确处理返回值
        if processed_data is None or (isinstance(processed_data, tuple) and processed_data[0] is None):
            return symbol, 'skip', 0, None

        # 更新CSV文件
        result_df = update_data_csv(symbol, processed_data, mode='append')

        return symbol, 'success', len(result_df) if result_df is not None else 0, None

    except Exception as e:
        return symbol, 'error', 0, str(e)


def main():
    # startTime = datetime(2020, 1, 1)  # 起始时间
    max_workers = 8  # 最大线程数，根据网络情况和电脑性能调整

    success_count = 0
    skip_count = 0
    error_count = 0
    results = []
    processed_count = 0

    safe_print(f"开始处理 {len(symbol_list)} 个交易对，使用 {max_workers} 个线程")
    safe_print("=" * 60)

    # 使用线程池执行多线程任务
    with ThreadPoolExecutor(max_workers=max_workers) as executor:
        # 提交所有任务
        future_to_symbol = {
            executor.submit(process_symbol, symbol): symbol
            for symbol in symbol_list
        }

        # 使用tqdm创建进度条
        with tqdm(total=len(symbol_list), desc="处理进度", unit="symbol") as pbar:
            # 处理完成的任务
            for future in as_completed(future_to_symbol):
                symbol = future_to_symbol[future]
                try:
                    result = future.result()
                    symbol, status, data_count, error_msg = result

                    if status == 'success':
                        success_count += 1
                        pbar.set_postfix_str(f"成功: {symbol} ({data_count}条)")
                    elif status == 'skip':
                        skip_count += 1
                        pbar.set_postfix_str(f"跳过: {symbol} (无数据)")
                    else:  # error
                        error_count += 1
                        pbar.set_postfix_str(f"错误: {symbol} ({error_msg})")

                    results.append(result)
                    pbar.update(1)
                    processed_count += 1

                    # if processed_count % 50 == 0:
                        # time.sleep(1)

                except Exception as e:
                    error_count += 1
                    safe_print(f"处理 {symbol} 时发生未知错误: {e}")
                    pbar.update(1)
                    processed_count += 1

    # 打印汇总信息
    safe_print("\n" + "=" * 60)
    safe_print("数据获取完成！")
    safe_print(f"成功: {success_count} 个基金")
    safe_print(f"跳过: {skip_count} 个基金")
    safe_print(f"错误: {error_count} 个基金")

    # 如果有错误，显示错误详情
    if error_count > 0:
        safe_print("\n错误详情:")
        for result in results:
            if result[1] == 'error':
                safe_print(f"  {result[0]}: {result[3]}")

    safe_print("=" * 60)

if __name__ == "__main__":
    main()