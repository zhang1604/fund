import pandas as pd
from core.utils.path_kit import get_file_path
from config import spot_path

# 修复 P1-01: 用 read_parquet 替换 read_pickle
# - 原 read_pickle 在反序列化不受信任的 .pkl 时可执行任意代码 (CWE-502)
# - parquet 是无副作用的列式格式，且与项目其余部分使用的 HDF 同源 (PyTables)
# - 同时兼容旧 .pkl：若 parquet 文件不存在则尝试读取 .pkl，提示一次性迁移
import os
import warnings as _warnings


def _load_pivot(filename: str):
    parquet_path = get_file_path('data', filename.replace('.pkl', '.parquet'))
    pickle_path = get_file_path('data', filename)
    if os.path.exists(parquet_path):
        return pd.read_parquet(parquet_path)
    if os.path.exists(pickle_path):
        _warnings.warn(
            f"[P1-01] {filename} 仍为 pickle 格式，建议用以下命令一次性迁移:\n"
            f"    python -c \"import pandas as pd; "
            f"pd.read_pickle('{pickle_path}').to_parquet('{parquet_path}')\"",
            DeprecationWarning,
            stacklevel=2,
        )
        return pd.read_pickle(pickle_path)
    raise FileNotFoundError(
        f"未找到市场透视表缓存: {parquet_path} 或 {pickle_path}，请先运行数据采集/迁移脚本"
    )


# 缓存透视表以便快速查询
_PIVOT_SPOT = _load_pivot('market_pivot_spot.pkl')
_PIVOT_SWAP = _load_pivot('market_pivot_swap.pkl')
_SPOT_CLOSE = _PIVOT_SPOT['close'] if isinstance(_PIVOT_SPOT, dict) else _PIVOT_SPOT
_SWAP_CLOSE = _PIVOT_SWAP['close'] if isinstance(_PIVOT_SWAP, dict) else _PIVOT_SWAP
_PIVOT_SAME = False
try:
    _PIVOT_SAME = _SPOT_CLOSE.equals(_SWAP_CLOSE)
except Exception:
    _PIVOT_SAME = False


def _load_spot_close_from_csv(symbol: str, index: pd.Series) -> pd.Series:
    try:
        df = pd.read_csv(spot_path / f'{symbol}.csv', encoding='gbk', parse_dates=['date'], skiprows=1)
        df = df[['date', 'close']].drop_duplicates('date', keep='last').sort_values('date')
        df['close'] = df['close'].ffill()
        return df.set_index('date')['close'].reindex(index).ffill()
    except Exception:
        return pd.Series(index=index, dtype='float64')


def signal(candle_df, param, *args):
    factor_name = args[0]
    symbol = str(candle_df['symbol'].iloc[0])
    dt_index = candle_df['date']

    spot_series = None
    try:
        if (not _PIVOT_SAME) and (symbol in _SPOT_CLOSE.columns):
            spot_series = _SPOT_CLOSE[symbol].reindex(dt_index)
        else:
            spot_series = _load_spot_close_from_csv(symbol, dt_index)
    except Exception:
        spot_series = _load_spot_close_from_csv(symbol, dt_index)

    candle_df[factor_name] = candle_df['close'] / spot_series.values - 1
    return candle_df

