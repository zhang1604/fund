# -*- coding: utf-8 -*-
"""
Checkpoint 管理器：tool2/tool3/tool4 共用的断点续传支持。

设计要点：
1. 键唯一性：用 (factor_name, factor_param, factor_type, filter_rule, keep_condition) 元组
   标识一个参数组合，确保重复运行能正确去重。
2. 原子写入：先写 .tmp 再 rename，避免崩溃导致 JSON 损坏。
3. 版本号：schema_version 字段，未来字段变更可平滑迁移。
4. 线程安全：每条记录的写入都加锁，适合多线程评估场景。
5. 历史 CSV 复用：通过 record_path 提供"已存在则追加、不存在则创建"的语义。

使用示例：
    ckpt = CheckpointManager(checkpoint_path)
    key = ('ATR', 20, 'post_filter', 'pct:<30', True)
    if key in ckpt:
        cached = ckpt.get(key)          # 跳过评估
    else:
        result = evaluate(...)
        ckpt.put(key, result)           # 立即落盘
"""

import json
import os
import threading
from pathlib import Path
from typing import Any, Dict, Optional, Tuple

# --------------------------------------------------------------------------------------
# 默认 logger：使用 stdlib logging（与项目内其他模块一致）
# --------------------------------------------------------------------------------------
import logging

_logger = logging.getLogger('tool_checkpoint')
if not _logger.handlers:
    _h = logging.StreamHandler()
    _h.setFormatter(logging.Formatter('%(asctime)s [%(levelname)s] %(message)s', datefmt='%H:%M:%S'))
    _logger.addHandler(_h)
    _logger.setLevel(logging.INFO)


# --------------------------------------------------------------------------------------
# Checkpoint 配置 schema
# --------------------------------------------------------------------------------------
SCHEMA_VERSION = 2
TASK_KEY_SEP = "|"  # 键序列化分隔符（key 中的 '|' 替换为 '/' 避免冲突）

# Schema 变更历史：
# v1: 基础 checkpoint（task_signature + records）
# v2: 新增 run_config（保存运行参数配置，支持 UI 复用）


def _encode_key(key: Tuple) -> str:
    """将 key tuple 序列化为字符串（用于 JSON 字典键）"""
    parts = []
    for item in key:
        s = str(item)
        # M1-8 修复: 仅替换分隔符 '|'，原实现 `replace("=", "_")` 误把规则键中的
        # '='（如 '>=:30'）替换为 '_'（变成 '_:30'），解码后无法还原，导致
        # 含双字符操作符的规则键丢失。
        # '=' 不与 TASK_KEY_SEP '|' 冲突，无需替换
        s = s.replace(TASK_KEY_SEP, "/")
        parts.append(s)
    return TASK_KEY_SEP.join(parts)


def _decode_key(s: str) -> Tuple:
    """从字符串还原 key tuple（恢复时按位置拆分，元素保持字符串形态）"""
    parts = s.split(TASK_KEY_SEP)
    return tuple(parts)


class CheckpointManager:
    """
    Checkpoint 文件管理器。

    文件结构 (JSON):
    {
        "schema_version": 2,
        "task_signature": "...",        # 用于校验同一任务的标识（因子列表、config 指纹等）
        "created_at": "2026-07-11T08:30:00",
        "updated_at": "2026-07-11T09:15:00",
        "run_config": {                 # 保存运行参数配置（UI 可复用）
            "mode": "filter",           # "filter" 或 "screening"
            "combine_mode": "union",    # "override" 或 "union"
            "factor_names": ["ATR"],
            "param_start": 20,
            "param_stop": 100,
            "param_step": 10,
            "filter_rules": ["pct:<30"],
            "keep_conditions": [True],
            "factor_types": ["post_filter"],
            "ascending": [False],
            "enable_chart": False,
        },
        "records": {
            "ATR|20|post_filter|pct:<30|True": {
                "score": 1.32,
                "metrics": {...},
                "saved_at": "..."
            },
            ...
        }
    }
    """

    def __init__(self, checkpoint_path: str, task_signature: str = ""):
        """
        Parameters:
        checkpoint_path: checkpoint 文件路径（.json）
        task_signature: 任务签名（用于检测 config/因子列表变更导致的不一致）
        """
        self.checkpoint_path = Path(checkpoint_path)
        self.task_signature = task_signature
        self._lock = threading.Lock()
        self._data: Dict[str, Dict[str, Any]] = {}
        self._run_config: Dict[str, Any] = {}
        self._loaded = False
        self._dirty = False
        self._last_flush_ts = 0.0

        # 确保父目录存在
        self.checkpoint_path.parent.mkdir(parents=True, exist_ok=True)

        self._load()

    # ----------------------------------------------------------------------------------
    # 加载 / 保存
    # ----------------------------------------------------------------------------------
    def _load(self):
        """从磁盘加载 checkpoint。文件不存在或损坏时初始化为空。"""
        if not self.checkpoint_path.exists():
            self._loaded = True
            return

        try:
            with open(self.checkpoint_path, "r", encoding="utf-8") as f:
                raw = json.load(f)
            schema = raw.get("schema_version", 0)
            if schema != SCHEMA_VERSION:
                # v1 升级到 v2：保留 records，run_config 初始为空
                if schema == 1 and SCHEMA_VERSION == 2:
                    _logger.info(
                        f"Checkpoint schema v1 升级到 v2: {self.checkpoint_path}"
                    )
                    self._data = raw.get("records", {})
                    self._run_config = {}
                else:
                    _logger.warning(
                        f"Checkpoint schema version 不匹配 (file={schema}, expect={SCHEMA_VERSION})，"
                        f"将忽略旧数据并重建: {self.checkpoint_path}"
                    )
                    self._data = {}
                    self._run_config = {}
            else:
                self._data = raw.get("records", {})
                self._run_config = raw.get("run_config", {})
                sig = raw.get("task_signature", "")
                if self.task_signature and sig and sig != self.task_signature:
                    _logger.warning(
                        f"Checkpoint 任务签名不一致:\n"
                        f"  旧: {sig[:80]}...\n"
                        f"  新: {self.task_signature[:80]}...\n"
                        f"将忽略旧数据并重建（防止跨任务误复用）"
                    )
                    self._data = {}
                    self._run_config = {}
        except json.JSONDecodeError as e:
            _logger.warning(f"Checkpoint 文件损坏 ({e})，初始化为空: {self.checkpoint_path}")
            self._data = {}
        except Exception as e:
            _logger.exception(f"加载 Checkpoint 失败: {e}")
            self._data = {}

        self._loaded = True

    def _save_atomic(self):
        """原子写入：先写 .tmp 再 rename，避免中断损坏文件。"""
        from datetime import datetime

        # 读取旧 meta（仅 created_at 字段）
        old_meta = self._read_meta()
        created_at = old_meta.get("created_at") or datetime.now().isoformat(timespec="seconds")

        payload = {
            "schema_version": SCHEMA_VERSION,
            "task_signature": self.task_signature,
            "created_at": created_at,
            "updated_at": datetime.now().isoformat(timespec="seconds"),
            "run_config": self._run_config,
            "records": self._data,
        }

        tmp_path = self.checkpoint_path.with_suffix(self.checkpoint_path.suffix + ".tmp")
        try:
            with open(tmp_path, "w", encoding="utf-8") as f:
                json.dump(payload, f, ensure_ascii=False, indent=2)
            os.replace(tmp_path, self.checkpoint_path)
            self._dirty = False
        except Exception as e:
            _logger.exception(f"原子写入 Checkpoint 失败: {e}")
            # 清理临时文件
            if tmp_path.exists():
                try:
                    tmp_path.unlink()
                except Exception as e:
                    # 修复 B4-2: 记录清理失败日志，避免静默吞异常
                    _logger.debug(f"清理临时 checkpoint 文件失败: {e}")

    def _read_meta(self) -> Dict[str, Any]:
        """仅读取 meta 字段（不返回 records 避免大对象复制）"""
        if not self.checkpoint_path.exists():
            return {}
        try:
            with open(self.checkpoint_path, "r", encoding="utf-8") as f:
                raw = json.load(f)
            return {k: v for k, v in raw.items() if k != "records"}
        except Exception as e:
            # 修复 B4-2: 记录日志，meta 读取失败时返回空字典
            _logger.debug(f"读取 checkpoint meta 失败: {e}")
            return {}

    def flush(self, force: bool = False):
        """将内存中的修改写回磁盘。

        Parameters:
        force: 强制写入（否则按 dirty 标志决定）
        """
        if not self._dirty and not force:
            return
        with self._lock:
            self._save_atomic()

    # ----------------------------------------------------------------------------------
    # run_config（运行参数配置）
    # ----------------------------------------------------------------------------------
    def get_run_config(self) -> Dict[str, Any]:
        """获取保存的运行参数配置（UI 可复用）"""
        return dict(self._run_config)

    def set_run_config(self, config: Dict[str, Any]):
        """保存运行参数配置（立即落盘）"""
        with self._lock:
            self._run_config = dict(config)
            self._dirty = True
            self._save_atomic()

    def has_run_config(self) -> bool:
        """是否存在保存的运行参数配置"""
        return bool(self._run_config)

    # ----------------------------------------------------------------------------------
    # CRUD
    # ----------------------------------------------------------------------------------
    def __contains__(self, key: Tuple) -> bool:
        return _encode_key(key) in self._data

    def get(self, key: Tuple) -> Optional[Dict[str, Any]]:
        """获取已缓存的结果（dict 包含 score + metrics + saved_at）"""
        return self._data.get(_encode_key(key))

    def put(self, key: Tuple, score: float, metrics: Dict[str, Any]):
        """写入一条评估结果（立即落盘以防崩溃丢失）。"""
        from datetime import datetime

        # M1-7 修复: metrics 序列化守卫，避免不可序列化对象（numpy 标量、
        # 自定义类等）毒化整个 checkpoint。
        # 原 bug: put 直接写入 _data 后调用 _save_atomic，json.dump 在遇到
        # 不可序列化对象时抛 TypeError，整个 checkpoint 写入失败，但 _data
        # 已被污染（下次 _save_atomic 仍会失败），导致后续所有 put 都失败。
        safe_metrics = self._sanitize_metrics(metrics)

        encoded = _encode_key(key)
        record = {
            "score": score,
            "metrics": safe_metrics,
            "saved_at": datetime.now().isoformat(timespec="seconds"),
        }
        with self._lock:
            self._data[encoded] = record
            self._dirty = True
            self._save_atomic()

    @staticmethod
    def _sanitize_metrics(metrics: Dict[str, Any]) -> Dict[str, Any]:
        """将 metrics 中不可 JSON 序列化的值转换为原生类型。

        - numpy 标量（np.float64/np.int64/np.bool_）→ Python 原生
        - pandas Timestamp → ISO 字符串
        - 其他无法转换的对象 → str() 字符串化
        若整体仍不可序列化则返回空 dict（避免毒化 checkpoint），并记录 warning。
        """
        import json as _json
        sanitized = {}
        for k, v in metrics.items():
            # numpy 标量
            if hasattr(v, 'item') and not isinstance(v, (list, tuple, dict, str)):
                try:
                    sanitized[k] = v.item()
                    continue
                except Exception:
                    pass
            # pandas Timestamp
            if hasattr(v, 'isoformat') and callable(getattr(v, 'isoformat', None)):
                try:
                    sanitized[k] = v.isoformat()
                    continue
                except Exception:
                    pass
            # 通用兜底：尝试 JSON 序列化
            try:
                _json.dumps(v)
                sanitized[k] = v
            except (TypeError, ValueError):
                sanitized[k] = str(v)
        # 最终校验
        try:
            _json.dumps(sanitized)
            return sanitized
        except (TypeError, ValueError) as e:
            _logger.warning(
                f"metrics 包含不可序列化的值，已丢弃以避免毒化 checkpoint: {e}"
            )
            return {}

    def keys(self):
        """返回所有已完成的 key（已解码为 tuple）"""
        return [_decode_key(k) for k in self._data.keys()]

    def __len__(self):
        return len(self._data)

    def items(self):
        return [(_decode_key(k), v) for k, v in self._data.items()]

    # ----------------------------------------------------------------------------------
    # 辅助
    # ----------------------------------------------------------------------------------
    @staticmethod
    def build_task_signature(factor_names, factor_types, filter_rules,
                             keep_conditions, target_metric, combine_mode):
        """根据任务参数生成签名（用于检测 config 变更导致的不一致）。

        用户修改了因子列表/类型/规则/目标指标后，签名会变化，
        此时忽略旧 checkpoint 重建（防止误复用旧结果）。
        """
        from hashlib import md5
        parts = [
            f"names={sorted(map(str, factor_names))}",
            f"types={sorted(map(str, factor_types))}",
            f"rules={sorted(map(str, filter_rules))}",
            f"keeps={sorted(map(str, keep_conditions))}",
            f"metric={target_metric}",
            f"mode={combine_mode}",
        ]
        text = "||".join(parts)
        return md5(text.encode("utf-8")).hexdigest()
