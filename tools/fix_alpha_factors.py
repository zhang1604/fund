"""
Alpha 因子字段适配改造脚本

将币安/加密货币数据字段映射为基金数据字段：
- quote_volume → amount（成交额）
- taker_buy_quote_asset_volume → amount * 0.5（基金无主动买卖盘数据，用 amount*0.5 模拟）

注意：Inst_Net_Buy = 2 * (amount*0.5) - amount = 0，会恒为 0。
      这会影响 10 个在计算公式中用到 Inst_Net_Buy 的因子。
"""

import os
import re

ALPHA_DIR = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), 'factors', 'Alpha_factors')


def fix_file(file_path):
    """改造单个因子文件"""
    with open(file_path, 'r', encoding='utf-8') as f:
        content = f.read()

    original = content
    changes = []

    # 替换 1: Inst_Net_Buy 的计算
    # 原: df['Inst_Net_Buy'] = 2 * df['taker_buy_quote_asset_volume'] - df['quote_volume']
    # 新: df['Inst_Net_Buy'] = 2 * (df['amount'] * 0.5) - df['amount']
    old_inst = "2 * df['taker_buy_quote_asset_volume'] - df['quote_volume']"
    new_inst = "2 * (df['amount'] * 0.5) - df['amount']  # 基金无主动买卖盘，用 amount*0.5 模拟"
    if old_inst in content:
        content = content.replace(old_inst, new_inst)
        changes.append('Inst_Net_Buy 计算')

    # 替换 2: Amount 变量映射
    # 原: Amount = df['quote_volume']
    # 新: Amount = df['amount']
    old_amount = "Amount = df['quote_volume']"
    new_amount = "Amount = df['amount']"
    if old_amount in content:
        content = content.replace(old_amount, new_amount)
        changes.append('Amount 映射')

    if content != original:
        with open(file_path, 'w', encoding='utf-8') as f:
            f.write(content)
        return changes
    return []


def main():
    print('=' * 70)
    print('Alpha 因子字段适配改造')
    print('=' * 70)
    print(f'目标目录: {ALPHA_DIR}')
    print()

    total = 0
    modified = 0
    failed = []

    for i in range(1, 101):
        file_name = f'Alpha_{i:03d}.py'
        file_path = os.path.join(ALPHA_DIR, file_name)
        total += 1

        if not os.path.exists(file_path):
            failed.append((file_name, '文件不存在'))
            continue

        try:
            changes = fix_file(file_path)
            if changes:
                modified += 1
                print(f'  ✓ {file_name}: {", ".join(changes)}')
            else:
                failed.append((file_name, '未找到需替换的内容'))
                print(f'  ⚠ {file_name}: 未找到需替换的内容')
        except Exception as e:
            failed.append((file_name, str(e)))
            print(f'  ✗ {file_name}: {e}')

    print()
    print('=' * 70)
    print(f'改造完成: 共 {total} 个文件, 成功改造 {modified} 个, 失败 {len(failed)} 个')
    if failed:
        print('失败列表:')
        for name, err in failed:
            print(f'  - {name}: {err}')
    print('=' * 70)


if __name__ == '__main__':
    main()
