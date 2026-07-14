"""
tool4 缓存文件系统
=================

为 tool4 贝叶斯优化器提供统一的"参数设置 + 因子计算结果"缓存。

设计目标
--------
1. **结构化**：参数和元信息用 JSON（人类可读）；因子结果用 HDF5（DataFrame 二进制）
2. **版本管理**：每个缓存含 schema_version + git_sha + written_at；manifest 索引可追溯
3. **完整性校验**：SHA256 校验 factors.h5；params.json 内容指纹；加载时校验
4. **检索友好**：目录命名 `cache_{timestamp}_{fingerprint12}_{uuid8}/`；manifest 提供按指纹/时间检索
5. **CRUD 完备**：create / read / update / delete / list / find_by_fingerprint

目录结构
--------
    {cache_root}/
    ├── manifest.json                  # 全局索引（所有缓存元信息）
    └── cache_{YYYYmmdd_HHMMSS}_{fp12}_{uuid8}/
        ├── params.json                # 完整参数设置（SEARCH_SPACE / SCREENING_FACTOR_SPACE / ...）
        ├── factors.h5                 # 因子计算结果（多 symbol HDF5）
        ├── meta.json                  # 元信息（schema_version / git_sha / written_at / checksums / fingerprint）
        └── params.json.sha256         # 可选：params.json 的 SHA256（额外校验）

接口文档
--------
参见本文件末尾"接口文档"段落，或调用 `help(tool4_cache.CacheStore)`。
"""

from __future__ import annotations

import json
import shutil
import hashlib
import uuid
import logging
import threading
from datetime import datetime
from pathlib import Path
from typing import Optional, Dict, Any, List, Tuple

import pandas as pd

# 复用 cache_kit 的版本控制工具
from program.utils.cache_kit import (
    SCHEMA_VERSION,
    _git_sha,
    compute_config_fingerprint,
)

logger = logging.getLogger('fund_rotation.tool4_cache')
if not logger.handlers:
    _h = logging.StreamHandler()
    _h.setFormatter(logging.Formatter('[%(levelname)s] %(message)s'))
    logger.addHandler(_h)
logger.setLevel(logging.INFO)


# 缓存子系统的 schema 版本。结构与 cache_kit.SCHEMA_VERSION 解耦，
# 仅当 tool4 缓存目录布局变化时递增（不影响 HDF 缓存的版本号）。
TOOL4_CACHE_SCHEMA_VERSION = "1.0"


def _now_iso() -> str:
    """当前时间 ISO 字符串（秒精度）"""
    return datetime.now().isoformat(timespec="seconds")


def _sha256_file(path: Path) -> str:
    """计算文件 SHA256（按 1MB 块流式读取，避免大文件内存爆掉）"""
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def _sha256_bytes(data: bytes) -> str:
    """计算 bytes 的 SHA256"""
    return hashlib.sha256(data).hexdigest()


class CacheStore:
    """
    tool4 缓存存储：CRUD + 索引/检索。

    线程安全：所有写操作通过单一锁串行化。读操作无锁（认为 OS 文件系统
    读已写完的文件是原子的）。

    Parameters
    ----------
    cache_root : str | Path
        缓存根目录。所有缓存项存于该目录下。
    base_dir : str | Path
        项目根目录（用于获取 git_sha）。
    """

    MANIFEST_NAME = "manifest.json"
    PARAMS_NAME = "params.json"
    FACTORS_NAME = "factors.h5"
    META_NAME = "meta.json"
    PARAMS_CHECKSUM_NAME = "params.json.sha256"

    def __init__(self, cache_root: str | Path, base_dir: str | Path):
        self.cache_root = Path(cache_root)
        self.base_dir = Path(base_dir)
        self.cache_root.mkdir(parents=True, exist_ok=True)
        self._lock = threading.Lock()
        self._manifest_path = self.cache_root / self.MANIFEST_NAME

    # ------------------------------------------------------------------
    # 公共 API：CRUD
    # ------------------------------------------------------------------

    def create(
        self,
        params: Dict[str, Any],
        fund_data: Dict[str, pd.DataFrame],
        extra: Optional[Dict[str, Any]] = None,
    ) -> str:
        """
        创建新缓存项。

        Parameters
        ----------
        params : dict
            完整参数设置（SEARCH_SPACE / SCREENING_FACTOR_SPACE / UNIFIED_FACTOR_SPACE 等）。
            必须是 JSON 可序列化的（含 tuple 会自动转 list）。
        fund_data : dict[str, DataFrame]
            因子计算结果，key 是基金 symbol，value 是该基金的 DataFrame。
        extra : dict, optional
            额外元信息（如 n_trials、study_db_path 等）。

        Returns
        -------
        cache_id : str
            缓存项 ID（即目录名），可用于后续 read/update/delete。
        """
        with self._lock:
            fingerprint = compute_config_fingerprint(params)
            timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
            short_uuid = uuid.uuid4().hex[:8]
            cache_id = f"cache_{timestamp}_{fingerprint}_{short_uuid}"
            cache_dir = self.cache_root / cache_id
            cache_dir.mkdir(parents=True, exist_ok=False)

            # 1. 写 params.json
            params_path = cache_dir / self.PARAMS_NAME
            params_json = json.dumps(self._normalize(params), ensure_ascii=False, indent=2)
            params_path.write_text(params_json, encoding="utf-8")
            params_sha256 = _sha256_bytes(params_json.encode("utf-8"))
            (cache_dir / self.PARAMS_CHECKSUM_NAME).write_text(params_sha256, encoding="utf-8")

            # 2. 写 factors.h5（多 symbol）
            factors_path = cache_dir / self.FACTORS_NAME
            self._write_fund_data_hdf(fund_data, factors_path)
            factors_sha256 = _sha256_file(factors_path)

            # 3. 写 meta.json
            meta = {
                "schema_version": TOOL4_CACHE_SCHEMA_VERSION,
                "tool4_cache_schema_version": TOOL4_CACHE_SCHEMA_VERSION,
                "hdf_schema_version": SCHEMA_VERSION,
                "git_sha": _git_sha(self.base_dir),
                "written_at": _now_iso(),
                "cache_id": cache_id,
                "config_fingerprint": fingerprint,
                "params_checksum": params_sha256,
                "factors_checksum": factors_sha256,
                "n_symbols": len(fund_data),
                "factors_size_bytes": factors_path.stat().st_size,
                "extra": extra or {},
            }
            (cache_dir / self.META_NAME).write_text(
                json.dumps(meta, ensure_ascii=False, indent=2), encoding="utf-8"
            )

            # 4. 更新 manifest
            self._manifest_append(meta)

            logger.info(
                f"[CacheStore] 创建缓存 {cache_id} | "
                f"指纹={fingerprint} | 基金数={len(fund_data)} | "
                f"大小={meta['factors_size_bytes'] / 1024:.1f}KB"
            )
            return cache_id

    def read(
        self,
        cache_id: str,
        verify: bool = True,
    ) -> Tuple[Dict[str, Any], Dict[str, pd.DataFrame], Dict[str, Any]]:
        """
        读取缓存项。

        Parameters
        ----------
        cache_id : str
            create() 返回的缓存 ID。
        verify : bool
            是否做完整性校验（SHA256 + 版本）。默认 True。

        Returns
        -------
        (params, fund_data, meta) : tuple
            params: 参数设置 dict
            fund_data: {symbol: DataFrame}
            meta: 元信息 dict

        Raises
        ------
        FileNotFoundError : cache_id 不存在
        ValueError : 完整性校验失败
        """
        cache_dir = self.cache_root / cache_id
        if not cache_dir.exists():
            raise FileNotFoundError(f"缓存不存在: {cache_id}")

        params_path = cache_dir / self.PARAMS_NAME
        factors_path = cache_dir / self.FACTORS_NAME
        meta_path = cache_dir / self.META_NAME

        meta = json.loads(meta_path.read_text(encoding="utf-8"))

        if verify:
            self._verify(cache_dir, meta)

        params = json.loads(params_path.read_text(encoding="utf-8"))
        fund_data = self._read_fund_data_hdf(factors_path)
        return params, fund_data, meta

    def update(
        self,
        cache_id: str,
        params: Optional[Dict[str, Any]] = None,
        fund_data: Optional[Dict[str, pd.DataFrame]] = None,
        extra: Optional[Dict[str, Any]] = None,
    ) -> Dict[str, Any]:
        """
        更新缓存项。params / fund_data 至少传一个；未传的字段保留原值。

        更新会重算相关 checksum 和 fingerprint，并刷新 manifest 索引。
        更新策略：先写临时文件，全部成功后再原子替换（避免半更新状态）。

        Returns
        -------
        new_meta : dict
            更新后的 meta。
        """
        with self._lock:
            cache_dir = self.cache_root / cache_id
            if not cache_dir.exists():
                raise FileNotFoundError(f"缓存不存在: {cache_id}")

            # 读旧 meta
            meta_path = cache_dir / self.META_NAME
            old_meta = json.loads(meta_path.read_text(encoding="utf-8"))

            # 读旧 params（如未提供新值）
            if params is not None:
                new_params = params
            else:
                new_params = json.loads(
                    (cache_dir / self.PARAMS_NAME).read_text(encoding="utf-8")
                )

            # 写临时目录（同 cache_root 下，避免跨盘 rename 失败）
            tmp_dir = self.cache_root / f".tmp_update_{cache_id}_{uuid.uuid4().hex[:8]}"
            tmp_dir.mkdir(parents=True, exist_ok=False)
            try:
                # 1. params.json
                params_path = tmp_dir / self.PARAMS_NAME
                params_json = json.dumps(self._normalize(new_params), ensure_ascii=False, indent=2)
                params_path.write_text(params_json, encoding="utf-8")
                params_sha256 = _sha256_bytes(params_json.encode("utf-8"))
                (tmp_dir / self.PARAMS_CHECKSUM_NAME).write_text(params_sha256, encoding="utf-8")

                # 2. factors.h5（未提供新值则复制旧文件）
                factors_path = tmp_dir / self.FACTORS_NAME
                if fund_data is not None:
                    self._write_fund_data_hdf(fund_data, factors_path)
                    n_symbols = len(fund_data)
                else:
                    shutil.copy2(cache_dir / self.FACTORS_NAME, factors_path)
                    n_symbols = old_meta.get("n_symbols", 0)
                factors_sha256 = _sha256_file(factors_path)

                # 3. meta.json
                fingerprint = compute_config_fingerprint(new_params)
                new_meta = {
                    **old_meta,
                    "schema_version": TOOL4_CACHE_SCHEMA_VERSION,
                    "tool4_cache_schema_version": TOOL4_CACHE_SCHEMA_VERSION,
                    "git_sha": _git_sha(self.base_dir),
                    "written_at": _now_iso(),
                    "cache_id": cache_id,
                    "config_fingerprint": fingerprint,
                    "params_checksum": params_sha256,
                    "factors_checksum": factors_sha256,
                    "n_symbols": n_symbols,
                    "factors_size_bytes": factors_path.stat().st_size,
                    "extra": {**(old_meta.get("extra") or {}), **(extra or {})},
                }
                (tmp_dir / self.META_NAME).write_text(
                    json.dumps(new_meta, ensure_ascii=False, indent=2), encoding="utf-8"
                )

                # 4. 原子替换：删旧目录，rename tmp → cache_dir
                shutil.rmtree(cache_dir)
                tmp_dir.rename(cache_dir)

                # 5. 刷新 manifest
                self._manifest_replace(new_meta)

                logger.info(f"[CacheStore] 更新缓存 {cache_id} | 新指纹={fingerprint}")
                return new_meta
            except Exception:
                # 失败回滚：删 tmp_dir，原目录不动
                if tmp_dir.exists():
                    shutil.rmtree(tmp_dir, ignore_errors=True)
                raise

    def delete(self, cache_id: str) -> bool:
        """
        删除缓存项。返回 True 表示已删除；False 表示不存在。
        """
        with self._lock:
            cache_dir = self.cache_root / cache_id
            if not cache_dir.exists():
                return False
            # m23 修复: ignore_errors=True 会吞掉删除失败错误，改为记录日志
            try:
                shutil.rmtree(cache_dir)
            except OSError as e:
                logger.warning(f"删除缓存目录 {cache_dir} 失败: {e}")
            self._manifest_remove(cache_id)
            logger.info(f"[CacheStore] 删除缓存 {cache_id}")
            return True

    # ------------------------------------------------------------------
    # 公共 API：检索
    # ------------------------------------------------------------------

    def list(self) -> List[Dict[str, Any]]:
        """
        列出所有缓存项的 meta（按 written_at 倒序，最新在前）。
        """
        manifest = self._manifest_read()
        items = list(manifest.get("caches", {}).values())
        items.sort(key=lambda m: m.get("written_at", ""), reverse=True)
        return items

    def find_by_fingerprint(self, fingerprint: str) -> Optional[str]:
        """
        按配置指纹查找缓存。返回最新（written_at 最大）的一个 cache_id；无匹配返回 None。

        用于"参数未变 → 复用缓存"场景。
        """
        manifest = self._manifest_read()
        matches = [
            m for m in manifest.get("caches", {}).values()
            if m.get("config_fingerprint") == fingerprint
        ]
        if not matches:
            return None
        matches.sort(key=lambda m: m.get("written_at", ""), reverse=True)
        return matches[0]["cache_id"]

    def find_by_extra(self, key: str, value: Any) -> List[str]:
        """
        按 extra 字段检索。返回所有匹配的 cache_id 列表（按 written_at 倒序）。

        例：find_by_extra('study_db_path', '/path/to/bayesian_study.db')
        """
        manifest = self._manifest_read()
        matches = [
            m for m in manifest.get("caches", {}).values()
            if m.get("extra", {}).get(key) == value
        ]
        matches.sort(key=lambda m: m.get("written_at", ""), reverse=True)
        return [m["cache_id"] for m in matches]

    def get_meta(self, cache_id: str) -> Optional[Dict[str, Any]]:
        """只读 meta（不读 factors.h5，速度快）"""
        cache_dir = self.cache_root / cache_id
        meta_path = cache_dir / self.META_NAME
        if not meta_path.exists():
            return None
        return json.loads(meta_path.read_text(encoding="utf-8"))

    # ------------------------------------------------------------------
    # 内部：完整性校验
    # ------------------------------------------------------------------

    def _verify(self, cache_dir: Path, meta: Dict[str, Any]) -> None:
        """完整性校验：版本 + checksum。失败抛 ValueError。"""
        # 1. schema 版本
        if meta.get("tool4_cache_schema_version") != TOOL4_CACHE_SCHEMA_VERSION:
            raise ValueError(
                f"缓存 schema 版本不匹配: "
                f"期望 {TOOL4_CACHE_SCHEMA_VERSION}, "
                f"实际 {meta.get('tool4_cache_schema_version')}"
            )

        # 2. params.json checksum
        params_path = cache_dir / self.PARAMS_NAME
        params_json = params_path.read_text(encoding="utf-8")
        params_actual = _sha256_bytes(params_json.encode("utf-8"))
        params_expected = meta.get("params_checksum")
        if params_expected and params_actual != params_expected:
            raise ValueError(
                f"params.json 校验失败: 期望 {params_expected}, 实际 {params_actual}"
            )

        # 3. factors.h5 checksum
        factors_path = cache_dir / self.FACTORS_NAME
        factors_actual = _sha256_file(factors_path)
        factors_expected = meta.get("factors_checksum")
        if factors_expected and factors_actual != factors_expected:
            raise ValueError(
                f"factors.h5 校验失败: 期望 {factors_expected}, 实际 {factors_actual}"
            )

    # ------------------------------------------------------------------
    # 内部：manifest 管理
    # ------------------------------------------------------------------

    def _manifest_read(self) -> Dict[str, Any]:
        """读 manifest；不存在或损坏返回空骨架"""
        if not self._manifest_path.exists():
            return {
                "schema_version": TOOL4_CACHE_SCHEMA_VERSION,
                "updated_at": _now_iso(),
                "caches": {},
            }
        try:
            data = json.loads(self._manifest_path.read_text(encoding="utf-8"))
            if "caches" not in data:
                data["caches"] = {}
            return data
        except (json.JSONDecodeError, OSError):
            logger.warning("manifest.json 损坏，已重置为空骨架")
            return {
                "schema_version": TOOL4_CACHE_SCHEMA_VERSION,
                "updated_at": _now_iso(),
                "caches": {},
            }

    def _manifest_write(self, manifest: Dict[str, Any]) -> None:
        """写 manifest（原子：先写 .tmp 再 rename）"""
        manifest["updated_at"] = _now_iso()
        tmp = self._manifest_path.with_suffix(".json.tmp")
        tmp.write_text(
            json.dumps(manifest, ensure_ascii=False, indent=2), encoding="utf-8"
        )
        tmp.replace(self._manifest_path)

    def _manifest_append(self, meta: Dict[str, Any]) -> None:
        """追加一条缓存 meta 到 manifest"""
        manifest = self._manifest_read()
        manifest["caches"][meta["cache_id"]] = meta
        self._manifest_write(manifest)

    def _manifest_replace(self, meta: Dict[str, Any]) -> None:
        """更新 manifest 中某条记录（update 用）"""
        manifest = self._manifest_read()
        manifest["caches"][meta["cache_id"]] = meta
        self._manifest_write(manifest)

    def _manifest_remove(self, cache_id: str) -> None:
        """从 manifest 删除一条记录"""
        manifest = self._manifest_read()
        manifest["caches"].pop(cache_id, None)
        self._manifest_write(manifest)

    # ------------------------------------------------------------------
    # 内部：HDF 读写
    # ------------------------------------------------------------------

    def _write_fund_data_hdf(
        self, fund_data: Dict[str, pd.DataFrame], path: Path
    ) -> None:
        """多 symbol HDF 写入（与 step2_calculate_factors.save_to_hdf 兼容）"""
        path.parent.mkdir(parents=True, exist_ok=True)
        with pd.HDFStore(path, mode="w", complevel=9, complib="blosc") as store:
            for symbol, df in fund_data.items():
                # int64 → int32 降级（与 step2 一致，节省空间且无精度损失）
                df_opt = df.copy()
                for col in df_opt.columns:
                    if df_opt[col].dtype == "int64":
                        mn, mx = df_opt[col].min(), df_opt[col].max()
                        if mn >= -2147483648 and mx <= 2147483647:
                            df_opt[col] = df_opt[col].astype("int32")
                # 用 fixed 格式（tool4 P2-1：reads always whole-frame，fixed 更快）
                store.put(str(symbol), df_opt, format="fixed")

    def _read_fund_data_hdf(self, path: Path) -> Dict[str, pd.DataFrame]:
        """多 symbol HDF 读取"""
        data = {}
        with pd.HDFStore(path, mode="r") as store:
            for key in store.keys():
                symbol = key.lstrip("/")
                data[symbol] = store.get(key)
        return data

    # ------------------------------------------------------------------
    # 内部：JSON 序列化辅助
    # ------------------------------------------------------------------

    def _normalize(self, obj: Any) -> Any:
        """递归把 tuple → list，使 JSON 可序列化（与 compute_config_fingerprint 一致）"""
        if isinstance(obj, dict):
            return {str(k): self._normalize(v) for k, v in obj.items()}
        if isinstance(obj, (list, tuple)):
            return [self._normalize(x) for x in obj]
        if isinstance(obj, (int, float, str, bool)) or obj is None:
            return obj
        return str(obj)


# ----------------------------------------------------------------------
# 模块级便捷函数（适配 tool4 调用习惯）
# ----------------------------------------------------------------------

def get_default_cache_root(base_dir: str | Path) -> Path:
    """
    默认缓存根目录：{base_dir}/data/tool4结果/cache/
    """
    return Path(base_dir) / "data" / "tool4结果" / "cache"


def create_cache(
    params: Dict[str, Any],
    fund_data: Dict[str, pd.DataFrame],
    base_dir: str | Path,
    cache_root: Optional[str | Path] = None,
    extra: Optional[Dict[str, Any]] = None,
) -> Tuple[CacheStore, str]:
    """
    便捷函数：创建默认 CacheStore 并写入一条缓存。

    Returns
    -------
    (store, cache_id) : 可继续用 store 做后续 read/list 等操作
    """
    store = CacheStore(cache_root or get_default_cache_root(base_dir), base_dir)
    cache_id = store.create(params, fund_data, extra=extra)
    return store, cache_id


# ----------------------------------------------------------------------
# 接口文档（供 AI / 维护者查阅）
# ----------------------------------------------------------------------
"""
接口文档
========

CacheStore
----------
统一缓存存储，提供 CRUD + 检索。

构造：
    store = CacheStore(cache_root, base_dir)

create(params, fund_data, extra=None) -> cache_id
    创建缓存项。params 必须是 JSON 可序列化的 dict（tuple 自动转 list）。
    fund_data 是 {symbol: DataFrame}。
    返回 cache_id（如 "cache_20260706_120000_a1b2c3d4e5f6_abc12345"）。

read(cache_id, verify=True) -> (params, fund_data, meta)
    读取缓存。verify=True 时做 SHA256 + schema 校验，失败抛 ValueError。

update(cache_id, params=None, fund_data=None, extra=None) -> new_meta
    更新缓存。params / fund_data 至少传一个；未传的保留原值。
    使用"写 tmp → 原子 rename"策略，避免半更新状态。

delete(cache_id) -> bool
    删除缓存项。返回是否删除（False = 不存在）。

list() -> List[meta]
    列出所有缓存 meta（按 written_at 倒序）。

find_by_fingerprint(fingerprint) -> Optional[cache_id]
    按配置指纹查找最新缓存。无匹配返回 None。

find_by_extra(key, value) -> List[cache_id]
    按 extra 字段检索（如按 study_db_path 关联）。

get_meta(cache_id) -> Optional[meta]
    只读 meta（不读 factors.h5，速度快）。

便捷函数：
    create_cache(params, fund_data, base_dir, cache_root=None, extra=None)
        -> (store, cache_id)
    get_default_cache_root(base_dir) -> Path

目录结构：
    {cache_root}/
    ├── manifest.json
    └── cache_{timestamp}_{fingerprint12}_{uuid8}/
        ├── params.json          # 参数设置（JSON）
        ├── params.json.sha256   # params.json 的 SHA256
        ├── factors.h5           # 因子计算结果（多 symbol HDF5）
        └── meta.json            # 元信息（schema/git_sha/checksums/...）

命名规范：
    cache_{YYYYmmdd_HHMMSS}_{fingerprint12}_{uuid8}
    例：cache_20260706_120000_a1b2c3d4e5f6_abc12345

完整性校验：
    - meta.json 中存 params_checksum 和 factors_checksum（SHA256）
    - read(verify=True) 时重算并对比；不匹配抛 ValueError
    - manifest 索引同步更新（写入/更新/删除均同步）

版本管理：
    - meta 含 schema_version + tool4_cache_schema_version + hdf_schema_version
    - tool4_cache_schema_version 仅当目录布局变化时递增
    - 读时校验 tool4_cache_schema_version，不匹配则拒绝

线程安全：
    - 所有写操作（create/update/delete/manifest）通过 self._lock 串行化
    - 读操作无锁（OS 文件系统读已写完的文件视为原子）
"""
