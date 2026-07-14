# -*- coding: utf-8 -*-
"""缓存备份-恢复守护模块（B6-12/B6-13）

提供 `cache_guard` 上下文管理器，统一 tool2/tool3 的主缓存备份-恢复逻辑，
消除两处重复实现（约 150 行）。复用 tool2 的 C-1 修复（备份 + .ok 原子标志）
和 H-5 修复（恢复失败强制重算），保证异常退出时也恢复原缓存。

用法:
    with cache_guard(cache_file, config_module=cfg):
        # 修改缓存（如 calc_factors 会覆盖主缓存）...
    # 退出时（无论正常或异常）自动恢复原缓存

设计要点:
- 备份原子性：备份完成后写 .ok 标志；恢复前检查标志，无标志视为中断残留
- 异常安全：try/finally 确保异常退出也触发恢复
- 失败兜底：恢复失败时强制重算主缓存（calc_factors），不能保持污染状态
- 向后兼容：保留 tool2/tool3 原有 load_data/restore_cache 方法签名，内部委托本模块
"""

from __future__ import annotations

import contextlib
import logging
import os
import shutil
from typing import Optional

_logger = logging.getLogger('cache_guard')

# 备份文件后缀（与 tool2 原实现一致，便于复用现有清理逻辑）
BACKUP_SUFFIX = '.tool_backup'
# 备份完整性标志后缀（C-1 修复：文件存在即代表备份完整）
BACKUP_OK_SUFFIX = '.ok'


@contextlib.contextmanager
def cache_guard(
    cache_file: str,
    config_module=None,
    *,
    backup_suffix: str = BACKUP_SUFFIX,
    recalc_func: Optional[callable] = None,
):
    """备份主缓存并在退出时恢复（无论正常或异常）。

    Parameters:
        cache_file: 主缓存文件路径（如 fund_data_with_factors.h5）
        config_module: 配置模块，用于重算主缓存（恢复失败时调用 calc_factors）
        backup_suffix: 备份文件后缀，默认 '.tool_backup'
        recalc_func: 自定义重算函数；为 None 时使用 config_module 调用 calc_factors

    Yields:
        str: 备份文件路径（供调用方查询，也可忽略）

    Raises:
        RuntimeError: 恢复失败且重算也失败时抛出

    Example:
        >>> with cache_guard('/path/to/cache.h5', config) as backup_path:
        ...     # 此处修改缓存（calc_factors 会覆盖）
        ...     prepare_data(config)
        ...     calc_factors(config)
        ... # 退出时自动恢复原缓存
    """
    backup = cache_file + backup_suffix
    backup_ok = backup + BACKUP_OK_SUFFIX
    has_original = os.path.exists(cache_file)

    # 清理可能残留的旧 .ok 标志（C-1 修复逻辑）
    if os.path.exists(backup_ok):
        os.remove(backup_ok)

    # 备份主缓存
    if has_original:
        shutil.copy2(cache_file, backup)
        # 写 .ok 标志（原子操作：文件存在即代表备份完整）
        with open(backup_ok, 'w') as f:
            f.write('ok')
        _logger.info(f"已备份 HDF 缓存 → {backup}")

    try:
        yield backup
    finally:
        _restore(cache_file, backup, backup_ok, config_module, recalc_func)


def _restore(
    cache_file: str,
    backup: str,
    backup_ok: str,
    config_module=None,
    recalc_func: Optional[callable] = None,
) -> None:
    """恢复主缓存（私有函数，供 cache_guard 的 finally 块调用）。

    恢复策略（复用 tool2 的 C-1 + H-5 修复逻辑）:
    1. 备份完整（有 .ok 标志）→ 用备份覆盖主缓存
    2. 备份不完整（无 .ok，中断残留）→ 删除污染的备份，重算主缓存
    3. 无备份文件 → 重算主缓存
    4. 恢复失败 → 强制重算主缓存（不能保持污染状态）
    """
    try:
        if os.path.exists(backup):
            if os.path.exists(backup_ok):
                # 备份完整，正常恢复
                shutil.copy2(backup, cache_file)
                os.remove(backup)
                os.remove(backup_ok)
                _logger.info("已恢复原始 HDF 缓存文件（备份完整）")
            else:
                # C-1: 备份不完整（上次中断），拒绝恢复，重算主缓存
                _logger.error(
                    "备份不完整（无 .ok 标志，上次运行可能中断），"
                    "拒绝恢复污染的备份，重算主缓存"
                )
                os.remove(backup)
                _recalc(cache_file, config_module, recalc_func)
                _logger.info("原始 HDF 缓存已通过重算恢复")
        elif os.path.exists(cache_file):
            # 没有备份但缓存已被污染 → 重算
            _logger.warning("未找到备份，重新计算原始 HDF 缓存...")
            _recalc(cache_file, config_module, recalc_func)
            _logger.info("原始 HDF 缓存已恢复")
    except Exception as e:
        # H-5: 恢复失败时不能让主缓存保持污染状态，强制重算
        _logger.error(f"恢复缓存失败: {e}，强制重算主缓存")
        try:
            _recalc(cache_file, config_module, recalc_func)
            _logger.info("主缓存已通过重算恢复")
        except Exception as e2:
            _logger.critical(f"重算主缓存也失败: {e2}")
            raise RuntimeError(f"缓存恢复且重算均失败: {e2}") from e2


def _recalc(
    cache_file: str,
    config_module=None,
    recalc_func: Optional[callable] = None,
) -> None:
    """重算主缓存（私有函数）。

    优先使用 recalc_func；否则用 config_module 调用 calc_factors。
    """
    if recalc_func is not None:
        recalc_func()
        return

    if config_module is None:
        raise RuntimeError(
            "恢复缓存需要重算，但既未提供 recalc_func 也未提供 config_module"
        )

    # 延迟导入避免循环依赖
    from program.step2_calculate_factors import calc_factors
    calc_factors(config_module)
