"""
修复 P1-04: HDF / parquet 缓存版本控制
- 写入时携带 schema_version + git_sha + 写入时间
- 读取时校验版本，不一致则拒绝并强制重建
- 减少缓存污染（修复 P0-01 后尤其需要）
"""

from __future__ import annotations

import json
import os
import shutil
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
        except OSError:
            pass
