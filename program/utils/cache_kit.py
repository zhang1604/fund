"""
修复 P1-04: HDF / parquet 缓存版本控制
- 写入时携带 schema_version + git_sha + 写入时间
- 读取时校验版本，不一致则拒绝并强制重建
- 减少缓存污染（修复 P0-01 后尤其需要）
"""

from __future__ import annotations

import json
import logging
import subprocess
from datetime import datetime
from pathlib import Path
from typing import Optional

import pandas as pd

# 缓存 schema 版本号。任何字段结构变化都必须递增
SCHEMA_VERSION = "2.0"


def _git_sha(base_dir: Path) -> str:
    """获取当前 git commit 短哈希；非 git 仓库返回 'nogit'"""
    try:
        result = subprocess.run(
            ["git", "rev-parse", "--short", "HEAD"],
            cwd=str(base_dir),
            capture_output=True,
            text=True,
            timeout=3,
        )
        if result.returncode == 0 and result.stdout.strip():
            return result.stdout.strip()
    except (FileNotFoundError, subprocess.TimeoutExpired):
        pass
    return "nogit"


def _read_meta(meta_path: Path) -> Optional[dict]:
    if not meta_path.exists():
        return None
    try:
        return json.loads(meta_path.read_text(encoding="utf-8"))
    except (json.JSONDecodeError, OSError):
        return None


def _write_meta(meta_path: Path, meta: dict) -> None:
    meta_path.parent.mkdir(parents=True, exist_ok=True)
    meta_path.write_text(json.dumps(meta, ensure_ascii=False, indent=2), encoding="utf-8")


def cache_save(df: pd.DataFrame, path: Path | str, base_dir: Path | str, key: str = "data") -> None:
    """
    带版本号写入 HDF/CSV 缓存。

    Parameters
    ----------
    df : 要写入的 DataFrame
    path : 缓存路径 (h5/parquet/csv 都支持)
    base_dir : git 根目录, 用于获取 git_sha
    key : HDF key (仅 h5 格式使用)
    """
    path = Path(path)
    base_dir = Path(base_dir)
    meta = {
        "schema_version": SCHEMA_VERSION,
        "git_sha": _git_sha(base_dir),
        "written_at": datetime.now().isoformat(timespec="seconds"),
        "rows": int(len(df)),
        "columns": list(df.columns),
    }
    path.parent.mkdir(parents=True, exist_ok=True)
    if path.suffix == ".h5":
        df.to_hdf(path, key=key, mode="w", format="table")
    elif path.suffix == ".parquet":
        df.to_parquet(path, index=False)
    else:
        df.to_csv(path, index=False)
    _write_meta(path.with_suffix(path.suffix + ".meta.json"), meta)


def cache_load(path: Path | str, expected_columns: Optional[list] = None, key: str = "data") -> Optional[pd.DataFrame]:
    """
    带版本校验地加载缓存。版本不匹配或列不一致返回 None, 调用方应重建。

    Returns
    -------
    DataFrame 或 None
    """
    path = Path(path)
    if not path.exists():
        return None
    meta = _read_meta(path.with_suffix(path.suffix + ".meta.json"))
    if meta is None:
        return None
    if meta.get("schema_version") != SCHEMA_VERSION:
        # 静默返回 None，由调用方触发重建
        return None
    if expected_columns and meta.get("columns") != list(expected_columns):
        return None
    if path.suffix == ".h5":
        return pd.read_hdf(path, key=key)
    if path.suffix == ".parquet":
        return pd.read_parquet(path)
    return pd.read_csv(path)


def cache_invalidate(path: Path | str) -> None:
    """手动失效缓存 (版本不匹配时调用)"""
    path = Path(path)
    for p in (path, path.with_suffix(path.suffix + ".meta.json")):
        try:
            if p.exists():
                p.unlink()
        except OSError as e:
            # m24 修复: 记录删除失败日志，不再静默 pass
            logging.getLogger('cache_kit').debug(f"删除缓存文件 {p} 失败: {e}")


# ---------------------------------------------------------------------------
# P0-3: 多 symbol HDF 缓存的版本/新鲜度校验
# ---------------------------------------------------------------------------

def _meta_path(cache_path: Path) -> Path:
    """缓存 sidecar meta 文件路径（与 cache_save/cache_load 约定一致）"""
    return Path(str(cache_path) + ".meta.json")


def compute_config_fingerprint(config_obj) -> str:
    """
    计算配置对象的短指纹（md5 前 12 位），用于检测 config 变更。
    递归将 tuple 转为 list 以兼容 json 序列化。
    """
    import hashlib

    def _normalize(o):
        if isinstance(o, dict):
            return {str(k): _normalize(v) for k, v in sorted(o.items(), key=lambda kv: str(kv[0]))}
        if isinstance(o, (list, tuple)):
            return [_normalize(x) for x in o]
        if isinstance(o, (int, float, str, bool)) or o is None:
            return o
        return str(o)

    try:
        payload = json.dumps(_normalize(config_obj), ensure_ascii=False, sort_keys=True, default=str)
    except (TypeError, ValueError):
        payload = repr(config_obj)
    return hashlib.md5(payload.encode("utf-8")).hexdigest()[:12]


def write_hdf_cache_meta(
    cache_path: Path | str,
    source_path: Path | str,
    config_fingerprint: Optional[str] = None,
    base_dir: Path | str | None = None,
    extra: Optional[dict] = None,
) -> None:
    """
    为多 symbol 的 HDF 缓存写入 sidecar meta（.meta.json）。
    记录 schema_version / source mtime / config 指纹，供 is_hdf_cache_stale 校验。

    Parameters
    ----------
    cache_path : 缓存文件路径（如 fund_data_with_factors.h5）
    source_path : 源数据路径（如 market_data.h5），用于 mtime 比较
    config_fingerprint : config 指纹（由 compute_config_fingerprint 生成）
    """
    cache_path = Path(cache_path)
    source_path = Path(source_path)
    source_mtime = source_path.stat().st_mtime if source_path.exists() else None
    meta = {
        "schema_version": SCHEMA_VERSION,
        "git_sha": _git_sha(Path(base_dir)) if base_dir is not None else "nogit",
        "written_at": datetime.now().isoformat(timespec="seconds"),
        "source_path": str(source_path),
        "source_mtime": source_mtime,
        "config_fingerprint": config_fingerprint,
    }
    if extra:
        meta.update(extra)
    _write_meta(_meta_path(cache_path), meta)


def is_hdf_cache_stale(
    cache_path: Path | str,
    source_path: Path | str,
    config_fingerprint: Optional[str] = None,
) -> bool:
    """
    判断 HDF 缓存是否过期（需要重建）。

    Returns True 表示缓存需要重建：
    - 缓存文件不存在
    - meta 不存在或 schema_version 不匹配
    - source_path 较缓存写入时更新（源数据已变更）
    - config_fingerprint 与当前不一致（config 已变更）
    """
    cache_path = Path(cache_path)
    source_path = Path(source_path)
    if not cache_path.exists():
        return True
    meta = _read_meta(_meta_path(cache_path))
    if meta is None:
        return True
    if meta.get("schema_version") != SCHEMA_VERSION:
        return True
    # 源文件较新 → 缓存过期
    if source_path.exists():
        cached_mtime = meta.get("source_mtime")
        current_mtime = source_path.stat().st_mtime
        if cached_mtime is None or current_mtime > cached_mtime + 1e-6:
            return True
    # config 指纹变化 → 缓存过期
    if config_fingerprint is not None and meta.get("config_fingerprint") != config_fingerprint:
        return True
    return False


def invalidate_hdf_cache(cache_path: Path | str) -> None:
    """删除 HDF 缓存及其 sidecar meta"""
    cache_path = Path(cache_path)
    for p in (cache_path, _meta_path(cache_path)):
        try:
            if p.exists():
                p.unlink()
        except OSError as e:
            # m24 修复: 记录删除失败日志，不再静默 pass
            logging.getLogger('cache_kit').debug(f"删除缓存文件 {p} 失败: {e}")
