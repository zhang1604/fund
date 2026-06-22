"""
Alpha 因子适用性测试脚本

测试 factors/Alpha_factors/ 下的所有 Alpha 因子是否能正确适用于本基金轮动项目。

背景：
- 基金数据（来自 tdx）字段：date, open, close, high, low, vol, volume, amount, symbol, name, type
- Alpha 因子依赖字段：volume, open, close, high, low, quote_volume, taker_buy_quote_asset_volume
- 其中 quote_volume / taker_buy_quote_asset_volume 是币安数据字段，基金数据中不存在

测试场景：
- 场景A：纯基金数据（tdx 字段）—— 验证现状适用性
- 场景B：补充币安字段后的数据 —— 验证因子逻辑本身是否正确
"""

import os
import sys
import importlib
import traceback
import warnings
import numpy as np
import pandas as pd
from datetime import datetime, timedelta

warnings.filterwarnings('ignore')

# 添加项目根目录到 Python 路径
PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, PROJECT_ROOT)

ALPHA_DIR = os.path.join(PROJECT_ROOT, 'factors', 'Alpha_factors')


def make_fund_data(n=300):
    """
    生成模拟基金 K 线数据（使用 tdx 实际字段）
    字段与 get_fund_in_data_tdx.py 输出一致
    """
    np.random.seed(42)
    dates = pd.date_range(start='2023-01-01', periods=n, freq='D')

    # 模拟价格随机游走
    ret = np.random.normal(0.0005, 0.015, n)
    close = 1.0 * np.exp(np.cumsum(ret))
    open_ = close * (1 + np.random.normal(0, 0.005, n))
    high = np.maximum(open_, close) * (1 + np.abs(np.random.normal(0, 0.008, n)))
    low = np.minimum(open_, close) * (1 - np.abs(np.random.normal(0, 0.008, n)))
    volume = np.random.randint(100000, 10000000, n).astype(float)
    vol = volume  # tdx 中 vol 与 volume 一致
    amount = close * volume  # 成交额

    df = pd.DataFrame({
        'date': dates,
        'open': open_,
        'close': close,
        'high': high,
        'low': low,
        'vol': vol,
        'volume': volume,
        'amount': amount,
        'symbol': 'TEST001',
        'name': '测试基金',
        'type': '股票型',
    })
    return df


def make_crypto_like_data(n=300):
    """
    生成补充了币安字段的基金数据（用于验证因子逻辑本身）
    在基金数据基础上补充 quote_volume / taker_buy_quote_asset_volume
    """
    df = make_fund_data(n)
    # 基金数据没有这两个字段，这里用 amount 派生作为对照
    df['quote_volume'] = df['amount']
    df['taker_buy_quote_asset_volume'] = df['amount'] * np.random.uniform(0.3, 0.7, n)
    return df


def get_all_alpha_modules():
    """获取所有 Alpha 因子模块名（Alpha_001 ~ Alpha_100）"""
    modules = []
    for i in range(1, 101):
        mod_name = f'factors.Alpha_factors.Alpha_{i:03d}'
        modules.append((f'Alpha_{i:03d}', mod_name))
    return modules


def test_single_factor(mod_name, factor_name, df_input, param=20):
    """
    测试单个因子

    Returns:
        dict: 测试结果
    """
    result = {
        'factor_name': factor_name,
        'import_ok': False,
        'run_ok': False,
        'has_value': False,
        'non_zero_ratio': 0.0,
        'error': None,
        'error_type': None,
    }

    # 1. 导入测试
    try:
        mod = importlib.import_module(mod_name)
        result['import_ok'] = True
    except Exception as e:
        result['error'] = f'导入失败: {e}'
        result['error_type'] = 'import'
        return result

    if not hasattr(mod, 'signal'):
        result['error'] = '模块缺少 signal 函数'
        result['error_type'] = 'no_signal'
        return result

    # 2. 运行测试（使用 df 副本，避免污染）
    df = df_input.copy()
    factor_col = f'{factor_name}_{param}'
    try:
        df_out = mod.signal(df, param, factor_col)
        result['run_ok'] = True
    except Exception as e:
        result['error'] = f'运行失败: {e}'
        result['error_type'] = 'runtime'
        return result

    # 3. 结果检查
    if factor_col not in df_out.columns:
        result['error'] = f'输出中未找到因子列 {factor_col}'
        result['error_type'] = 'no_column'
        return result

    series = df_out[factor_col]
    # 因子被 try/except 熔断时会设为 0，检查是否全为 0
    non_zero = (series != 0).sum()
    total = len(series)
    result['has_value'] = non_zero > 0
    result['non_zero_ratio'] = non_zero / total if total > 0 else 0.0
    result['mean'] = float(series.mean()) if total > 0 else 0.0
    result['std'] = float(series.std()) if total > 0 else 0.0

    return result


def run_tests():
    """运行全部测试"""
    print('=' * 80)
    print('Alpha 因子适用性测试')
    print('=' * 80)

    # 检查 Alpha_factors 目录
    if not os.path.isdir(ALPHA_DIR):
        print(f'❌ Alpha_factors 目录不存在: {ALPHA_DIR}')
        return

    modules = get_all_alpha_modules()
    print(f'待测试因子数量: {len(modules)}')

    # 生成测试数据
    fund_df = make_fund_data(300)
    crypto_df = make_crypto_like_data(300)

    print(f'基金数据字段: {list(fund_df.columns)}')
    print(f'补充数据字段: {list(crypto_df.columns)}')
    print()

    # 场景A：纯基金数据
    print('=' * 80)
    print('【场景A】纯基金数据（tdx 字段）—— 验证现状适用性')
    print('=' * 80)
    results_a = []
    for factor_name, mod_name in modules:
        r = test_single_factor(mod_name, factor_name, fund_df)
        results_a.append(r)
        status = '✓' if (r['run_ok'] and r['has_value']) else '✗'
        nz = f"{r['non_zero_ratio']:.2%}" if r['run_ok'] else 'N/A'
        print(f'  {status} {factor_name}: 运行={r["run_ok"]}, 非零率={nz}, 错误={r["error"]}')

    # 场景B：补充币安字段
    print()
    print('=' * 80)
    print('【场景B】补充币安字段后的数据 —— 验证因子逻辑本身')
    print('=' * 80)
    results_b = []
    for factor_name, mod_name in modules:
        r = test_single_factor(mod_name, factor_name, crypto_df)
        results_b.append(r)

    # 汇总统计
    print()
    print('=' * 80)
    print('测试汇总')
    print('=' * 80)

    def summarize(results, label):
        total = len(results)
        import_ok = sum(1 for r in results if r['import_ok'])
        run_ok = sum(1 for r in results if r['run_ok'])
        has_value = sum(1 for r in results if r['has_value'])
        all_zero = sum(1 for r in results if r['run_ok'] and not r['has_value'])
        errors = [r for r in results if r['error_type']]

        print(f'\n【{label}】')
        print(f'  总数: {total}')
        print(f'  导入成功: {import_ok}')
        print(f'  运行成功: {run_ok}')
        print(f'  产生有效值(非零): {has_value}')
        print(f'  运行成功但全为0(被熔断): {all_zero}')
        print(f'  出错数: {len(errors)}')

        # 错误类型分布
        if errors:
            print('  错误类型分布:')
            from collections import Counter
            err_types = Counter(r['error_type'] for r in errors)
            for et, cnt in err_types.most_common():
                print(f'    - {et}: {cnt}')

        return {
            'total': total, 'import_ok': import_ok, 'run_ok': run_ok,
            'has_value': has_value, 'all_zero': all_zero, 'errors': len(errors)
        }

    summary_a = summarize(results_a, '场景A: 纯基金数据')
    summary_b = summarize(results_b, '场景B: 补充币安字段')

    # 适用性结论
    print()
    print('=' * 80)
    print('适用性结论')
    print('=' * 80)
    if summary_a['has_value'] == 0:
        print('❌ 所有 Alpha 因子在纯基金数据下都无法产生有效值。')
        print('   原因：因子依赖 quote_volume / taker_buy_quote_asset_volume 字段，')
        print('   而基金数据（tdx 来源）只有 amount 字段，缺失这两个币安字段。')
        print('   因子的 try/except 异常熔断会捕获 KeyError，将因子值设为 0，')
        print('   导致所有因子"静默失败"，无法用于选股。')
    else:
        print(f'⚠️  场景A 中有 {summary_a["has_value"]}/{summary_a["total"]} 个因子产生有效值。')

    if summary_b['has_value'] == summary_b['total']:
        print(f'✅ 场景B（补充币安字段）下，全部 {summary_b["total"]} 个因子都能产生有效值。')
        print('   说明因子逻辑本身正确，只是字段不匹配。')
    else:
        print(f'⚠️  场景B 中只有 {summary_b["has_value"]}/{summary_b["total"]} 个因子产生有效值。')

    # 保存详细结果到 CSV
    output_dir = os.path.join(PROJECT_ROOT, 'data', '测试结果')
    os.makedirs(output_dir, exist_ok=True)
    timestamp = datetime.now().strftime('%Y%m%d_%H%M%S')

    df_a = pd.DataFrame(results_a)
    df_a['场景'] = 'A_纯基金数据'
    df_b = pd.DataFrame(results_b)
    df_b['场景'] = 'B_补充币安字段'
    all_results = pd.concat([df_a, df_b], ignore_index=True)
    csv_path = os.path.join(output_dir, f'alpha_factors_test_{timestamp}.csv')
    all_results.to_csv(csv_path, index=False, encoding='utf-8-sig')
    print(f'\n详细结果已保存: {csv_path}')

    return results_a, results_b


if __name__ == '__main__':
    run_tests()
