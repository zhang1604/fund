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

# 延迟获取 symbol_list：避免模块导入时调用 API
# 改为在 main() 函数中获取
symbol_list = []

# 全局缓存：基金代码到名称/类型的映射
_fund_info_cache = {}

print_lock = threading.Lock()


def safe_print(*args, **kwargs):
    """线程安全的打印函数"""
    with print_lock:
        print(*args, **kwargs)


# MC-9 修复: 让 mootdx 自动选择最优服务器
# 原 bug: 硬编码 IP 在某些网络环境下不可用

# 延迟初始化：避免模块导入时就连接服务器
_tdx_client = None
_tdx_client_lock = threading.Lock()


def _get_tdx_client():
    """获取或创建 mootdx 客户端（延迟初始化）"""
    global _tdx_client
    if _tdx_client is not None:
        return _tdx_client

    with _tdx_client_lock:
        if _tdx_client is not None:
            return _tdx_client

        try:
            # 不指定 IP，让 mootdx 从配置文件中自动选择最优服务器
            client = Quotes.factory(market='std')
            _tdx_client = client
            return client
        except Exception as e:
            safe_print(f"⚠️ mootdx 自动选择服务器失败: {e}，尝试备用服务器")
            # 尝试使用配置文件中的几个备用服务器
            import json
            config_path = os.path.expanduser('~/.mootdx/config.json')
            if os.path.exists(config_path):
                try:
                    with open(config_path, 'r') as f:
                        config = json.load(f)
                    servers = config.get('SERVER', {}).get('HQ', [])
                    for server in servers[:5]:  # 尝试前5个服务器
                        if len(server) >= 3:
                            ip, port = server[1], server[2]
                            try:
                                client = Quotes.factory(market='std', ip=ip, port=port)
                                safe_print(f"✅ 成功连接到 TDX 服务器: {ip}:{port}")
                                _tdx_client = client
                                return client
                            except Exception as e2:
                                safe_print(f"⚠️ TDX 服务器 {ip}:{port} 连接失败: {e2}")
                                continue
                except Exception as e3:
                    safe_print(f"⚠️ 读取 mootdx 配置文件失败: {e3}")
            # 如果无法连接，返回 None（某些函数可能不需要实际连接）
            safe_print("⚠️ 无法连接到 TDX 服务器，将使用本地缓存或 akshare 数据")
            return None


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

    # 从缓存中获取基金名称和类型
    fund_info = _fund_info_cache.get(symbol, {})
    df['name'] = fund_info.get('name', '')
    df['type'] = fund_info.get('type', '')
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
    """主函数：获取 ETF 基金数据"""
    global symbol_list

    # 在运行时获取 symbol_list
    try:
        current_date = datetime.now().strftime("%Y%m%d")
        safe_print(f"正在从 akshare 获取 ETF 基金列表 ({current_date})...")
        response = ak.fund_etf_spot_ths(date=current_date)
        symbol_list = response['基金代码'].tolist()
        safe_print(f"✅ 获取到 {len(symbol_list)} 个 ETF 基金代码")
    except Exception as e:
        safe_print(f"⚠️ 无法从 akshare 获取 ETF 基金列表: {e}")
        # 检查是否有本地缓存数据
        fund_path = config.data_config.get('fund_path', 'data/fund-in-candle-csv')
        if os.path.exists(fund_path):
            csv_files = [f for f in os.listdir(fund_path) if f.endswith('.csv')]
            if csv_files:
                safe_print(f"✅ 发现本地缓存数据: {len(csv_files)} 个 CSV 文件，将使用本地数据")
                return
        safe_print("❌ 无本地缓存数据且无法获取在线数据，程序退出")
        raise RuntimeError(f"无法获取 ETF 数据: {e}")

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