"""
验证缓存数据一致性脚本
检查主缓存和贝叶斯缓存的数据是否同步，确保迭代结果可复现

用法:
    .venv\\Scripts\\python.exe verify_cache_consistency.py
"""

import os
import sys
import pandas as pd
import numpy as np
from pathlib import Path
from datetime import datetime

sys.path.insert(0, str(Path(__file__).resolve().parent))

from program.utils.cache_kit import _read_meta, _meta_path


def verify_cache_consistency():
    cache_dir = Path('data/fund-in-candle-csv/cache')

    main_cache = cache_dir / 'fund_data_with_factors.h5'
    bayesian_cache = cache_dir / 'fund_data_with_factors_bayesian.h5'

    print("=" * 80)
    print("缓存一致性验证")
    print("=" * 80)

    # 1. 文件存在性检查
    print("\n【1. 文件存在性检查】")
    print(f"主缓存文件: {main_cache.name}")
    print(f"  存在: {main_cache.exists()}")
    if main_cache.exists():
        print(f"  大小: {os.path.getsize(main_cache) / 1024 / 1024:.2f} MB")
        print(f"  修改时间: {datetime.fromtimestamp(main_cache.stat().st_mtime)}")

    print(f"\n贝叶斯缓存文件: {bayesian_cache.name}")
    print(f"  存在: {bayesian_cache.exists()}")
    if bayesian_cache.exists():
        print(f"  大小: {os.path.getsize(bayesian_cache) / 1024 / 1024:.2f} MB")
        print(f"  修改时间: {datetime.fromtimestamp(bayesian_cache.stat().st_mtime)}")

    # 2. Meta 文件检查
    print("\n【2. Meta 文件检查】")
    main_meta = _read_meta(_meta_path(main_cache))
    bayesian_meta = _read_meta(_meta_path(bayesian_cache))

    if main_meta:
        print(f"主缓存 Meta:")
        print(f"  written_at: {main_meta.get('written_at')}")
        print(f"  schema_version: {main_meta.get('schema_version')}")
        print(f"  source_mtime: {main_meta.get('source_mtime')}")
        if main_meta.get('source_mtime'):
            print(f"  source_mtime (时间): {datetime.fromtimestamp(main_meta.get('source_mtime'))}")
        print(f"  config_fingerprint: {main_meta.get('config_fingerprint')}")
    else:
        print("主缓存 Meta: 不存在")

    if bayesian_meta:
        print(f"\n贝叶斯缓存 Meta:")
        print(f"  written_at: {bayesian_meta.get('written_at')}")
        print(f"  schema_version: {bayesian_meta.get('schema_version')}")
        print(f"  source_mtime: {bayesian_meta.get('source_mtime')}")
        if bayesian_meta.get('source_mtime'):
            print(f"  source_mtime (时间): {datetime.fromtimestamp(bayesian_meta.get('source_mtime'))}")
        print(f"  config_fingerprint: {bayesian_meta.get('config_fingerprint')}")
        print(f"  source_path: {bayesian_meta.get('source_path')}")
    else:
        print("贝叶斯缓存 Meta: 不存在")

    # 3. 时间戳一致性检查
    print("\n【3. 时间戳一致性检查】")
    if main_cache.exists() and bayesian_meta:
        main_mtime = main_cache.stat().st_mtime
        cached_source_mtime = bayesian_meta.get('source_mtime')

        if cached_source_mtime:
            time_diff = main_mtime - cached_source_mtime
            if abs(time_diff) < 1e-6:
                print("✓ 时间戳一致：贝叶斯缓存基于当前主缓存版本")
            else:
                print(f"✗ 时间戳不一致：")
                print(f"  主缓存当前 mtime: {datetime.fromtimestamp(main_mtime)}")
                print(f"  贝叶斯缓存记录的 source_mtime: {datetime.fromtimestamp(cached_source_mtime)}")
                print(f"  时间差: {abs(time_diff):.2f} 秒")
                if time_diff > 0:
                    print("  ⚠ 主缓存比贝叶斯缓存的基准版本更新，贝叶斯缓存可能过期！")
                else:
                    print("  ⚠ 贝叶斯缓存的基准版本比主缓存更新（异常情况）")
        else:
            print("✗ 贝叶斯缓存 Meta 中没有 source_mtime 记录")
    elif not bayesian_cache.exists():
        print("贝叶斯缓存不存在，需要重新生成（运行贝叶斯优化器即可自动生成）")

    # 4. 数据内容一致性检查
    print("\n【4. 数据内容一致性检查】")
    if main_cache.exists() and bayesian_cache.exists():
        print("正在加载缓存数据进行对比...")

        try:
            # 加载基金列表
            with pd.HDFStore(str(main_cache), mode='r') as main_store:
                symbols_main = [k.lstrip('/') for k in main_store.keys()]

            with pd.HDFStore(str(bayesian_cache), mode='r') as bayesian_store:
                symbols_bayesian = [k.lstrip('/') for k in bayesian_store.keys()]

            print(f"主缓存基金数量: {len(symbols_main)}")
            print(f"贝叶斯缓存基金数量: {len(symbols_bayesian)}")

            if set(symbols_main) != set(symbols_bayesian):
                print("✗ 基金列表不一致！")
                missing_in_bayesian = set(symbols_main) - set(symbols_bayesian)
                missing_in_main = set(symbols_bayesian) - set(symbols_main)
                if missing_in_bayesian:
                    print(f"  贝叶斯缓存缺失: {len(missing_in_bayesian)} 只基金")
                if missing_in_main:
                    print(f"  主缓存缺失: {len(missing_in_main)} 只基金")
            else:
                print("✓ 基金列表一致")

            # 对比第一个基金的数据
            sample_symbol = symbols_main[0] if symbols_main else None
            if sample_symbol:
                print(f"\n对比样本基金 {sample_symbol}:")

                df_main = pd.read_hdf(str(main_cache), key=sample_symbol)
                df_bayesian = pd.read_hdf(str(bayesian_cache), key=sample_symbol)

                print(f"主缓存行数: {len(df_main)}, 列数: {len(df_main.columns)}")
                print(f"贝叶斯缓存行数: {len(df_bayesian)}, 列数: {len(df_bayesian.columns)}")

                common_cols = set(df_main.columns) & set(df_bayesian.columns)
                only_in_main = set(df_main.columns) - set(df_bayesian.columns)
                only_in_bayesian = set(df_bayesian.columns) - set(df_main.columns)

                if only_in_main:
                    print(f"主缓存独有列: {sorted(only_in_main)[:10]}...")
                if only_in_bayesian:
                    print(f"贝叶斯缓存独有列（搜索空间因子）: {len(only_in_bayesian)} 列")

                # 对比共同列的值
                if common_cols:
                    numeric_cols = [c for c in common_cols
                                   if df_main[c].dtype in ['float64', 'float32', 'int64', 'int32']]

                    diff_cols = []
                    for col in numeric_cols[:20]:  # 检查前20个数值列
                        if not df_main[col].equals(df_bayesian[col]):
                            diff = (df_main[col].astype(float) - df_bayesian[col].astype(float)).abs()
                            max_diff = diff.max()
                            mean_diff = diff.mean()
                            if max_diff > 1e-6:
                                diff_cols.append((col, max_diff, mean_diff))

                    if diff_cols:
                        print(f"\n✗ 发现 {len(diff_cols)} 列数值有差异:")
                        for col, max_diff, mean_diff in diff_cols[:5]:
                            print(f"  {col}: 最大差异={max_diff:.6f}, 平均差异={mean_diff:.6f}")
                        print("⚠ 这会导致回测结果不一致！")
                    else:
                        print("\n✓ 检查的数值列一致")

            # 5. fillna 一致性检查（关键修复验证）
            print("\n【5. fillna(0) 一致性检查（关键修复验证）】")
            if sample_symbol:
                all_factor_cols = [c for c in df_bayesian.columns
                                  if c not in df_main.columns and c not in ('date', 'close', 'name')]

                nan_in_bayesian_only = []
                for col in all_factor_cols[:50]:  # 检查前50个贝叶斯特有因子列
                    if col in df_bayesian.columns:
                        nan_count = df_bayesian[col].isna().sum()
                        if nan_count > 0:
                            nan_in_bayesian_only.append((col, nan_count))

                if nan_in_bayesian_only:
                    print(f"✗ 贝叶斯缓存的搜索空间因子中仍有 {len(nan_in_bayesian_only)} 列含 NaN")
                    print("  这些列应已被 fillna(0)，否则与主缓存不一致")
                    for col, cnt in nan_in_bayesian_only[:5]:
                        print(f"  {col}: {cnt} 个 NaN")
                else:
                    print("✓ 贝叶斯缓存的搜索空间因子已正确 fillna(0)")

        except Exception as e:
            print(f"数据对比失败: {e}")
            import traceback
            traceback.print_exc()
    else:
        print("无法进行数据内容对比（缓存文件缺失）")

    print("\n" + "=" * 80)
    print("验证完成")
    print("=" * 80)


if __name__ == '__main__':
    verify_cache_consistency()
