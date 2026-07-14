# -*- coding: utf-8 -*-
"""Streamlit UI 共享基础设施

提供日志捕获、线程化执行、串行锁、因子名加载、结果展示等通用能力，
供 tool1~4_ui.py 复用。
"""

import os
import sys
import time
import logging
import threading
import subprocess
import contextlib
from collections import deque
from pathlib import Path
from datetime import datetime

import matplotlib
matplotlib.use('Agg')  # 非交互后端，线程安全前提（pyplot 状态机仍非线程安全，靠串行锁保证）

import streamlit as st
import pandas as pd

# 项目根目录
PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

# 过滤规则预设选项（tool2_ui / tool3_ui 共用）
PRESET_FILTER_RULES = [
    'pct:<10', 'pct:<20', 'pct:<30', 'pct:<50', 'pct:<70', 'pct:<80',
    'pct:>20', 'pct:>30', 'pct:>50', 'pct:>70', 'pct:>80',
    'val:==0', 'val:==1',
    'rank:<3', 'rank:<5', 'rank:<10',
]

# 全局串行锁：tool2/tool3 都备份/恢复同一个 HDF 缓存，并发会互相覆盖；
# matplotlib pyplot 状态机也非线程安全。故同一时刻只允许一个工具线程运行。
_tool_lock = threading.Lock()

# 全局运行状态：线程对象无法在 session_state 中正确序列化，使用全局变量存储
# 注意：Streamlit rerun 时全局变量会保留值（因为模块不会被重新导入）
_current_thread = None
_current_log_capture = None
_current_tool_name = None
_current_results_dir = None
# m3 修复: 移除 _current_run_started 死代码（定义后从未被读写）


class LogCapture(logging.Handler):
    """同时充当 logging.Handler 和 stdout/stderr stream 的日志捕获器。

    线程安全，append-only。供 UI 实时轮询展示。

    修复 B5-11: self.lines 改为 deque(maxlen=1000)，防止长时间运行时
    日志无限增长导致 OOM。超出上限时自动丢弃最旧的日志行。
    """

    MAX_LINES = 1000

    def __init__(self, fmt='%(asctime)s [%(levelname)s] %(message)s', datefmt='%H:%M:%S'):
        super().__init__()
        self.lines = deque(maxlen=self.MAX_LINES)
        self._lock = threading.Lock()
        self._formatter = logging.Formatter(fmt, datefmt)
        # stdout stream 接口需要的属性
        self.encoding = 'utf-8'
        self.errors = 'replace'

    # ---- logging.Handler 接口 ----
    def emit(self, record: logging.LogRecord) -> None:
        try:
            msg = self._formatter.format(record)
        except Exception:
            msg = record.getMessage()
        with self._lock:
            self.lines.append(msg)

    # ---- stdout/stderr stream 接口 ----
    def write(self, text: str) -> int:
        if not text:
            return 0
        # 处理 tqdm 进度条：\r 开头表示覆盖上一行
        if text.startswith('\r'):
            content = text.rstrip('\r\n')
            if not content:
                return len(text)
            with self._lock:
                if self.lines:
                    self.lines[-1] = content
                else:
                    self.lines.append(content)
            return len(text)
        text = text.rstrip('\r\n')
        if not text:
            return 0
        with self._lock:
            self.lines.append(text)
        return len(text)

    def flush(self) -> None:
        pass

    def isatty(self) -> bool:
        """返回 False，告知 colorlog 这不是终端，不输出颜色代码。"""
        return False

    # ---- 查询接口 ----
    def get_recent(self, n: int = 200) -> str:
        with self._lock:
            # 修复 B5-11: deque 不支持切片，用 list() 转换后切片
            return '\n'.join(list(self.lines)[-n:])

    def get_all(self) -> str:
        with self._lock:
            return '\n'.join(self.lines)

    def get_recent_reversed(self, n: int = 200) -> str:
        """返回反转后的最近 n 行日志（最新在最前）。"""
        with self._lock:
            # 修复 B5-11: deque 不支持切片，用 list() 转换后切片
            return '\n'.join(reversed(list(self.lines)[-n:]))

    def get_all_reversed(self) -> str:
        """返回反转后的全部日志（最新在最前）。"""
        with self._lock:
            return '\n'.join(reversed(self.lines))

    def clear(self) -> None:
        with self._lock:
            self.lines.clear()


def run_tool_threaded(
    target_func,
    logger_names: list[str],
    tool_name: str,
    results_dir: str,
) -> tuple[threading.Thread, LogCapture]:
    """在 daemon 线程中运行工具函数，捕获日志和 stdout。

    线程入口先获取全局串行锁 _tool_lock，try/finally 中释放。
    若锁已被占用（另一个工具正在运行），线程仍会启动但 acquire(blocking=True) 会阻塞等待。

    Parameters:
        target_func: 无参可调用，通常是 functools.partial(tool.main)
        logger_names: 要 attach LogCapture 的 logger 名称列表
        tool_name: 工具显示名（如 "Tool3 持仓参数优化"）
        results_dir: 结果输出目录绝对路径

    Returns:
        (thread, log_capture)
    """
    log_capture = LogCapture()
    log_capture.lines.append(f"[{datetime.now():%H:%M:%S}] 启动 {tool_name} ...")

    attached_loggers = []
    for name in logger_names:
        lg = logging.getLogger(name)
        for h in lg.handlers[:]:
            if isinstance(h, logging.StreamHandler):
                lg.removeHandler(h)
        lg.addHandler(log_capture)
        attached_loggers.append(lg)
    root_logger = logging.getLogger()
    _saved_root_handlers = [h for h in root_logger.handlers if isinstance(h, logging.StreamHandler)]
    for h in _saved_root_handlers[:]:
        root_logger.removeHandler(h)
    root_logger.addHandler(log_capture)

    def _wrapper():
        _tool_lock.acquire()
        try:
            with contextlib.redirect_stdout(log_capture), contextlib.redirect_stderr(log_capture):
                target_func()
        except Exception as e:
            import traceback
            log_capture.lines.append(f"[ERROR] {tool_name} 异常: {e}")
            log_capture.lines.append(traceback.format_exc())
        finally:
            for lg in attached_loggers:
                lg.removeHandler(log_capture)
            root_logger.removeHandler(log_capture)
            for h in _saved_root_handlers:
                if h not in root_logger.handlers:
                    root_logger.addHandler(h)
            try:
                _tool_lock.release()
            except RuntimeError:
                pass
            log_capture.lines.append(f"[{datetime.now():%H:%M:%S}] {tool_name} 结束。")

    thread = threading.Thread(target=_wrapper, daemon=True, name=f"tool_run_{tool_name}")
    # m15 修复: 先赋值全局状态再 thread.start()，避免 wrapper 线程启动后
    # 读取到 None 的全局变量（竞态条件）
    global _current_thread, _current_log_capture, _current_tool_name, _current_results_dir
    _current_thread = thread
    _current_log_capture = log_capture
    _current_tool_name = tool_name
    _current_results_dir = results_dir
    thread.start()
    return thread, log_capture


def run_tool_subprocess(
    script_path: str,
    tool_name: str,
    results_dir: str,
    log_file: str = None,
) -> tuple[subprocess.Popen, str]:
    """在 subprocess 中运行工具脚本，通过日志文件捕获输出。

    Parameters:
        script_path: 工具脚本路径
        tool_name: 工具显示名
        results_dir: 结果输出目录绝对路径
        log_file: 日志文件路径（可选）

    Returns:
        (process, log_file_path)
    """
    import subprocess
    if log_file is None:
        log_file = os.path.join(results_dir, f'{tool_name}_output.log')
    
    _tool_lock.acquire()
    
    process = subprocess.Popen(
        [sys.executable, script_path],
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
        text=True,
        encoding='utf-8',
        errors='replace',
        bufsize=1,
        universal_newlines=True,
    )
    
    global _current_thread, _current_log_capture, _current_tool_name, _current_results_dir
    _current_thread = process
    _current_log_capture = log_file
    _current_tool_name = tool_name
    _current_results_dir = results_dir
    
    return process, log_file


def run_tool_with_control(
    target_func,
    logger_names: list[str],
    tool_name: str,
    results_dir: str,
) -> tuple[threading.Thread, LogCapture, threading.Event, threading.Event]:
    """在 daemon 线程中运行工具函数，支持暂停/继续/停止控制。

    暂停机制：通过 pause_event 让线程进入等待状态；继续时 set() 唤醒。
    停止机制：通过 stop_event 通知线程退出；配合强制终止。

    Parameters:
        target_func: 无参可调用，通常是 functools.partial(tool.main)
        logger_names: 要 attach LogCapture 的 logger 名称列表
        tool_name: 工具显示名
        results_dir: 结果输出目录绝对路径

    Returns:
        (thread, log_capture, pause_event, stop_event)
    """
    log_capture = LogCapture()
    pause_event = threading.Event()
    pause_event.set()
    stop_event = threading.Event()
    log_capture.lines.append(f"[{datetime.now():%H:%M:%S}] 启动 {tool_name} ...")

    attached_loggers = []
    for name in logger_names:
        lg = logging.getLogger(name)
        lg.addHandler(log_capture)
        attached_loggers.append(lg)
    root_logger = logging.getLogger()
    root_logger.addHandler(log_capture)

    def _wrapper():
        _tool_lock.acquire()
        try:
            with contextlib.redirect_stdout(log_capture), contextlib.redirect_stderr(log_capture):
                target_func()
        except Exception as e:
            if stop_event.is_set():
                log_capture.lines.append(f"[{datetime.now():%H:%M:%S}] {tool_name} 已停止。")
            else:
                import traceback
                log_capture.lines.append(f"[ERROR] {tool_name} 异常: {e}")
                log_capture.lines.append(traceback.format_exc())
        finally:
            for lg in attached_loggers:
                lg.removeHandler(log_capture)
            root_logger.removeHandler(log_capture)
            try:
                _tool_lock.release()
            except RuntimeError:
                pass
            if not stop_event.is_set():
                log_capture.lines.append(f"[{datetime.now():%H:%M:%S}] {tool_name} 结束。")

    thread = threading.Thread(target=_wrapper, daemon=True, name=f"tool_run_{tool_name}")
    # m15 修复: 先赋值全局状态再 thread.start()，避免 wrapper 线程启动后
    # 读取到 None 的全局变量（竞态条件）
    global _current_thread, _current_log_capture, _current_tool_name, _current_results_dir
    _current_thread = thread
    _current_log_capture = log_capture
    _current_tool_name = tool_name
    _current_results_dir = results_dir
    thread.start()
    return thread, log_capture, pause_event, stop_event


def run_subprocess_with_control(
    script_path: str,
    env_vars: dict,
    tool_name: str,
    results_dir: str,
    progress_file: str = '',
    stop_file: str = '',
) -> tuple[subprocess.Popen, LogCapture, threading.Thread, str, str]:
    """在 subprocess 中运行工具脚本，支持日志捕获和进程杀死。

    Parameters:
        script_path: 工具脚本路径
        env_vars: 传递给子进程的环境变量
        tool_name: 工具显示名
        results_dir: 结果输出目录绝对路径
        progress_file: 进度文件路径（子进程写入，UI 读取）
        stop_file: 停止标志文件路径（UI 写入，子进程检测）

    Returns:
        (process, log_capture, reader_thread, progress_file, stop_file)
    """
    import tempfile

    if not progress_file:
        fd, progress_file = tempfile.mkstemp(suffix='.json', prefix='tool2_progress_')
        os.close(fd)
    if not stop_file:
        fd, stop_file = tempfile.mkstemp(suffix='.flag', prefix='tool2_stop_')
        os.close(fd)
        os.remove(stop_file)  # 删除空文件，仅保留路径

    log_capture = LogCapture()
    log_capture.lines.append(f"[{datetime.now():%H:%M:%S}] 启动 {tool_name} (subprocess)...")

    env = os.environ.copy()
    env.update(env_vars)
    env['TOOL2_PROGRESS_FILE'] = progress_file
    env['TOOL2_STOP_FILE'] = stop_file
    env['PYTHONIOENCODING'] = 'utf-8'
    env['PYTHONUTF8'] = '1'

    process = subprocess.Popen(
        [sys.executable, script_path],
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
        text=True,
        encoding='utf-8',
        errors='replace',
        bufsize=1,
        universal_newlines=True,
        env=env,
        cwd=str(PROJECT_ROOT),
    )

    def _reader():
        try:
            for line in process.stdout:
                line = line.rstrip('\n\r')
                if line:
                    log_capture.write(line)
        except Exception as e:
            # 子进程已退出或管道关闭时正常发生；仅 debug 级别记录
            logging.getLogger('ui_common').debug(f"子进程 stdout 读取线程退出: {e}")

    reader_thread = threading.Thread(target=_reader, daemon=True, name=f"tool_reader_{tool_name}")
    reader_thread.start()

    _tool_lock.acquire()

    global _current_thread, _current_log_capture, _current_tool_name, _current_results_dir
    _current_thread = process
    _current_log_capture = log_capture
    _current_tool_name = tool_name
    _current_results_dir = results_dir

    # Watcher: 子进程结束后释放锁
    def _watcher():
        process.wait()
        reader_thread.join(timeout=5)
        try:
            _tool_lock.release()
        except RuntimeError:
            pass
        log_capture.write(f"[{datetime.now():%H:%M:%S}] {tool_name} 结束。")

    watcher_thread = threading.Thread(target=_watcher, daemon=True, name=f"tool_watcher_{tool_name}")
    watcher_thread.start()

    return process, log_capture, reader_thread, progress_file, stop_file


def kill_subprocess(process: subprocess.Popen, stop_file: str = '', progress_file: str = ''):
    """强制终止子进程并清理临时文件。"""
    # 修复 B4-1: 4 处 except Exception: pass 改为记录日志，便于排查清理失败原因
    _log = logging.getLogger('ui_common')
    try:
        process.kill()
        process.wait(timeout=5)
    except Exception as e:
        _log.debug(f"kill_subprocess: 终止进程失败（可能已退出）: {e}")
    if stop_file and os.path.exists(stop_file):
        try:
            os.remove(stop_file)
        except Exception as e:
            _log.debug(f"kill_subprocess: 删除 stop_file 失败: {e}")
    if progress_file and os.path.exists(progress_file):
        try:
            os.remove(progress_file)
        except Exception as e:
            _log.debug(f"kill_subprocess: 删除 progress_file 失败: {e}")


def read_progress_file(progress_file: str) -> tuple[int, int, str]:
    """读取子进程写入的进度文件。"""
    try:
        import json
        with open(progress_file, 'r', encoding='utf-8') as f:
            data = json.load(f)
            return data.get('current', 0), data.get('total', 0), data.get('stage', '')
    except Exception as e:
        # 修复 B4-1: 记录调试日志，文件不存在或 JSON 解析失败时返回默认值
        logging.getLogger('ui_common').debug(f"read_progress_file 读取失败: {e}")
        return 0, 0, ''


def stop_tool(thread: threading.Thread, stop_event: threading.Event):
    """停止运行中的工具线程。"""
    stop_event.set()
    thread.join(timeout=5)
    if thread.is_alive():
        _cap = LogCapture()
        _cap.lines.append(f"[{datetime.now():%H:%M:%S}] 强制终止工具进程")


def pause_tool(pause_event: threading.Event):
    """暂停工具（设置 pause_event 为未设置状态）。"""
    pause_event.clear()


def resume_tool(pause_event: threading.Event):
    """继续工具（设置 pause_event）。"""
    pause_event.set()


def is_tool_running() -> bool:
    """检查是否有工具正在运行。

    修复 P2-5: 原实现仅用 _tool_lock.locked() 判断，但线程崩溃未释放锁时
    会误判为"运行中"，导致 UI 永远显示运行中、无法启动新任务。
    改为基于 _current_thread.is_alive() 判断（subprocess 用 poll），
    _current_thread 为 None 时直接返回 False。
    """
    if _current_thread is None:
        return False
    if isinstance(_current_thread, subprocess.Popen):
        return _current_thread.poll() is None
    return _current_thread.is_alive()


def wait_for_completion(
    thread: threading.Thread,
    log_capture: LogCapture,
    poll_interval: float = 0.5,
    rerun_interval: float = 10.0,
):
    """阻塞轮询线程状态，实时更新日志展示。在 Streamlit 主线程调用。

    使用方法::
        log_area = st.empty()
        status = st.status("运行中...")
        wait_for_completion(thread, log_capture)
        status.update(state="complete")

    Parameters:
        thread: 运行中的线程
        log_capture: 日志捕获器
        poll_interval: 轮询间隔（秒）
        rerun_interval: 每隔该秒数触发一次 st.rerun()，保持 WebSocket 心跳，
                        防止长时间运行导致 Streamlit 连接断开（默认 10 秒）
    """
    import streamlit as st
    import sys
    log_container = st.empty()
    elapsed = 0.0
    while thread.is_alive():
        log_content = log_capture.get_recent(200) or '(等待输出 ...)'
        log_container.code(log_content, language='log')
        sys.stdout.flush()
        sys.stderr.flush()
        time.sleep(poll_interval)
        elapsed += poll_interval
        # 定期触发 rerun，让 Streamlit 服务器处理 WebSocket 心跳，避免连接超时断开
        if elapsed >= rerun_interval:
            st.rerun()
    log_container.code(log_capture.get_recent(500), language='log')


@st.cache_data
def get_factor_names() -> tuple[list[str], list[str]]:
    """扫描 factors/ 和 factors/Alpha_factors/ 目录，返回可用因子名列表。

    Returns:
        (top_level_names, alpha_names)
        top_level_names: factors/ 下的 .py 文件名（无扩展名），如 ['ER', 'PctChange', ...]
        alpha_names: factors/Alpha_factors/ 下的 Alpha_XXX 名称，如 ['Alpha_001', ...]
    """
    factors_dir = PROJECT_ROOT / 'factors'
    alpha_dir = factors_dir / 'Alpha_factors'

    top_level = []
    if factors_dir.exists():
        for f in sorted(factors_dir.iterdir()):
            if f.is_file() and f.suffix == '.py':
                name = f.stem
                if name in ('__init__', '_fast_ops'):
                    continue
                # m8 修复: 跳过含连字符等非法字符的文件名（无法作为 Python 模块名 import）
                if not name.isidentifier():
                    continue
                top_level.append(name)

    alpha_names = []
    if alpha_dir.exists():
        for f in sorted(alpha_dir.iterdir()):
            if f.is_file() and f.suffix == '.py':
                name = f.stem
                if name == '__init__':
                    continue
                # m8 修复: 同上，跳过非法模块名
                if not name.isidentifier():
                    continue
                alpha_names.append(name)

    return top_level, alpha_names


def get_all_factor_names() -> list[str]:
    """返回所有因子名（top-level + Alpha），用于 multiselect。"""
    top, alpha = get_factor_names()
    return top + alpha


def _group_factors_by_prefix(factors: list[str]) -> dict[str, list[str]]:
    """按前缀分组因子，用于批量选择。

    Alpha_001-099 → "Alpha_0xx"
    Alpha_100-199 → "Alpha_1xx"
    其他          → "其他因子"
    """
    groups: dict[str, list[str]] = {}
    for f in factors:
        if f.startswith('Alpha_'):
            num = f[6:]
            if len(num) >= 3 and num[0].isdigit():
                prefix = f"Alpha_{num[0]}xx"
            else:
                prefix = "Alpha_其他"
        else:
            prefix = "其他因子"
        groups.setdefault(prefix, []).append(f)

    for k in groups:
        groups[k].sort()
    return groups


# ====================================================================================================
# 因子角色分类
# ====================================================================================================
# 基于因子名称关键词自动判断因子适合的角色：
# - screening（筛选因子）: 有方向性，适合排序打分（动量、趋势、振荡器、乖离等）
# - pre_filter（前置过滤）: 粗筛，排除不合格基金（成交量、流动性、换手率等）
# - post_filter（后置过滤）: 风险/异常剔除（回撤、波动率、ATR 等）
#
# 分类为"推荐"而非"强制"，用户可根据策略自由选择。
# 因子可能适合多个角色，返回列表。

_FACTOR_PRE_FILTER_KEYWORDS = [
    'Filter', 'Amount', 'Volume', 'Turnover', 'ILLIQ', 'ILLQ', 'Mcap',
    'MAAMT', 'VolumeMean', 'QuoteVolume', 'MarketVolume',
    'WeightedFrequency', 'NatGator', 'CirculatingMcap', 'VolumeUP',
    'Volume_Ratio', 'VolumeStdRatio', 'VolumeUpTimeRatio', 'Volume_RS',
    'UpTimeRatio',
]

_FACTOR_POST_FILTER_KEYWORDS = [
    'Drawdown', 'Volatility', 'ATR', 'NATR', 'Vlt', 'Std', 'Rejection',
    'DownTime', 'Hdd', 'AmtShk', 'BearishComposite', 'VAB_Peak',
    'ResidualVolatility', 'Zfstd', 'ZfAbsMean', 'MaxDrawdown',
]

_FACTOR_ROLE_LABELS = {
    'screening': '🔍 筛选因子',
    'pre_filter': '🔧 前置过滤',
    'post_filter': '⚠️ 后置过滤',
}


def classify_factor_role(factor_name: str) -> list[str]:
    """返回因子适合的角色列表。

    基于因子名称关键词匹配，返回一个或多个角色。
    未匹配任何关键词的因子默认归为 ['screening']。

    Parameters:
        factor_name: 因子名称（如 'ER', 'Alpha_001', 'MaxDrawdown'）

    Returns:
        角色列表，如 ['screening'] 或 ['pre_filter', 'post_filter']
    """
    roles: list[str] = []
    name_lower = factor_name.lower()

    # 检查前置过滤关键词
    for kw in _FACTOR_PRE_FILTER_KEYWORDS:
        if kw.lower() in name_lower:
            roles.append('pre_filter')
            break

    # 检查后置过滤关键词
    for kw in _FACTOR_POST_FILTER_KEYWORDS:
        if kw.lower() in name_lower:
            roles.append('post_filter')
            break

    # 如果没有匹配任何关键词，默认为筛选因子
    if not roles:
        roles.append('screening')

    return roles


def get_factors_by_role(factor_names: list[str]) -> dict[str, list[str]]:
    """将因子列表按角色分组。

    Parameters:
        factor_names: 因子名称列表

    Returns:
        {'screening': [...], 'pre_filter': [...], 'post_filter': [...]}
        一个因子可能出现在多个角色中。
    """
    result: dict[str, list[str]] = {
        'screening': [], 'pre_filter': [], 'post_filter': [],
    }
    for name in factor_names:
        for role in classify_factor_role(name):
            result[role].append(name)
    for role in result:
        result[role].sort()
    return result


def render_factor_selector(
    label: str,
    all_factors: list[str],
    default: list[str] | None = None,
    key: str = 'factor_selector',
    disabled: bool = False,
    help: str | None = None,
) -> list[str]:
    """带批量选择 + 角色分类的因子多选组件。

    在 st.multiselect 上方提供：
    - 角色筛选标签页（全部 / 筛选 / 前置过滤 / 后置过滤）
    - 搜索框 + 「选匹配」/「加匹配」按钮
    - 全选 / 清空 / 反选
    - 按前缀分组（Alpha_0xx, Alpha_1xx, ...）一键添加
    - 按角色分组一键添加

    Parameters:
        label: multiselect 标签
        all_factors: 全部可选因子
        default: 默认选中因子
        key: session_state key（需全局唯一）
        disabled: 是否禁用
        help: 帮助文本

    Returns:
        选中的因子列表
    """
    if default is None:
        default = []

    # 初始化 session_state
    if key not in st.session_state:
        st.session_state[key] = list(default)

    current_selection: list[str] = st.session_state.get(key, list(default))

    # ---- 角色分类 ----
    role_groups = get_factors_by_role(all_factors)
    role_filter_key = f'{key}_role_filter'
    if role_filter_key not in st.session_state:
        st.session_state[role_filter_key] = 'all'

    # ---- 第一行：角色筛选标签 ----
    role_tabs = st.columns(4)
    with role_tabs[0]:
        if st.button(
            f"全部 ({len(all_factors)})",
            key=f'{key}_role_all',
            disabled=disabled,
            use_container_width=True,
            type='primary' if st.session_state[role_filter_key] == 'all' else 'secondary',
        ):
            st.session_state[role_filter_key] = 'all'
            st.rerun()
    with role_tabs[1]:
        sf_count = len(role_groups['screening'])
        if st.button(
            f"{_FACTOR_ROLE_LABELS['screening']} ({sf_count})",
            key=f'{key}_role_sf',
            disabled=disabled,
            use_container_width=True,
            type='primary' if st.session_state[role_filter_key] == 'screening' else 'secondary',
        ):
            st.session_state[role_filter_key] = 'screening'
            st.rerun()
    with role_tabs[2]:
        pf_count = len(role_groups['pre_filter'])
        if st.button(
            f"{_FACTOR_ROLE_LABELS['pre_filter']} ({pf_count})",
            key=f'{key}_role_pf',
            disabled=disabled,
            use_container_width=True,
            type='primary' if st.session_state[role_filter_key] == 'pre_filter' else 'secondary',
        ):
            st.session_state[role_filter_key] = 'pre_filter'
            st.rerun()
    with role_tabs[3]:
        postf_count = len(role_groups['post_filter'])
        if st.button(
            f"{_FACTOR_ROLE_LABELS['post_filter']} ({postf_count})",
            key=f'{key}_role_postf',
            disabled=disabled,
            use_container_width=True,
            type='primary' if st.session_state[role_filter_key] == 'post_filter' else 'secondary',
        ):
            st.session_state[role_filter_key] = 'post_filter'
            st.rerun()

    # 当前角色筛选范围内的因子
    current_role = st.session_state[role_filter_key]
    if current_role == 'all':
        scoped_factors = list(all_factors)
    else:
        scoped_factors = role_groups.get(current_role, [])

    # ---- 第二行：搜索 + 全选/清空/反选 ----
    col_search, col_btns = st.columns([2, 5])
    with col_search:
        search_text = st.text_input(
            "搜索因子",
            value='',
            placeholder=f"在{('当前角色' if current_role != 'all' else '全部')}范围内搜索",
            key=f'{key}_search',
            disabled=disabled,
            label_visibility='collapsed',
        )
    with col_btns:
        b1, b2, b3, b4, b5 = st.columns(5)
        with b1:
            if st.button("全选", key=f'{key}_btn_all', disabled=disabled, use_container_width=True):
                st.session_state[key] = list(all_factors)
                st.rerun()
        with b2:
            if st.button("清空", key=f'{key}_btn_clear', disabled=disabled, use_container_width=True):
                st.session_state[key] = []
                st.rerun()
        with b3:
            if st.button("反选", key=f'{key}_btn_invert', disabled=disabled, use_container_width=True):
                current_set = set(current_selection)
                st.session_state[key] = [f for f in all_factors if f not in current_set]
                st.rerun()
        with b4:
            search_match = bool(search_text) and bool(scoped_factors)
            scope_label = '角色范围' if current_role != 'all' else '全部'
            if st.button(
                "选匹配",
                key=f'{key}_btn_search_sel',
                disabled=disabled or not search_match,
                use_container_width=True,
                help=f"用{scope_label}内的搜索结果替换当前选择",
            ):
                st.session_state[key] = [
                    f for f in scoped_factors if search_text.lower() in f.lower()
                ]
                st.rerun()
        with b5:
            if st.button(
                "加匹配",
                key=f'{key}_btn_search_add',
                disabled=disabled or not search_match,
                use_container_width=True,
                help=f"将{scope_label}内的搜索匹配项追加到当前选择",
            ):
                current_set = set(current_selection)
                for f in scoped_factors:
                    if search_text.lower() in f.lower():
                        current_set.add(f)
                st.session_state[key] = [f for f in all_factors if f in current_set]
                st.rerun()

    # ---- 第三行：按角色分组快捷按钮（仅角色筛选为"全部"时显示） ----
    if current_role == 'all':
        role_cols = st.columns(3)
        for i, (role, label) in enumerate(_FACTOR_ROLE_LABELS.items()):
            role_factors = role_groups.get(role, [])
            with role_cols[i]:
                if st.button(
                    f"+ {label} ({len(role_factors)})",
                    key=f'{key}_btn_role_{i}',
                    disabled=disabled or len(role_factors) == 0,
                    use_container_width=True,
                    help=f"将 {len(role_factors)} 个{label}追加到选择",
                ):
                    current_set = set(current_selection)
                    current_set.update(role_factors)
                    st.session_state[key] = [f for f in all_factors if f in current_set]
                    st.rerun()

    # ---- 第四行：按前缀分组快捷按钮 ----
    groups = _group_factors_by_prefix(scoped_factors)
    if len(groups) > 1:
        n_groups = len(groups)
        group_cols = st.columns(min(n_groups, 6))
        for i, (group_name, group_factors) in enumerate(groups.items()):
            with group_cols[i % min(n_groups, 6)]:
                if st.button(
                    f"+ {group_name} ({len(group_factors)})",
                    key=f'{key}_btn_grp_{i}',
                    disabled=disabled,
                    use_container_width=True,
                    help=f"将 {group_name} 组的 {len(group_factors)} 个因子追加到选择",
                ):
                    current_set = set(current_selection)
                    current_set.update(group_factors)
                    st.session_state[key] = [f for f in all_factors if f in current_set]
                    st.rerun()

    # ---- multiselect 本体 ----
    selected = st.multiselect(
        label,
        options=all_factors,
        default=current_selection,
        key=key,
        disabled=disabled,
        help=help,
    )
    return selected


def find_output_files(directory: str, ext: str | None = None, limit: int = 20) -> list[Path]:
    """按修改时间倒序返回目录下的输出文件。

    Parameters:
        directory: 目录路径
        ext: 可选扩展名过滤（如 '.csv'、'.png'），None 表示所有文件
        limit: 最多返回文件数
    """
    dir_path = Path(directory)
    if not dir_path.exists():
        return []

    files = []
    for f in dir_path.iterdir():
        if not f.is_file():
            continue
        if ext and f.suffix.lower() != ext.lower():
            continue
        files.append(f)

    files.sort(key=lambda x: x.stat().st_mtime, reverse=True)
    return files[:limit]


def display_results(results_dir: str, html_mode: str = 'auto'):
    """扫描结果目录并按文件类型展示。

    Parameters:
        results_dir: 结果目录绝对路径
        html_mode: 'iframe' 用 st.components.v1.html（适合自包含 plotly HTML）;
                   'main' 用 st.html（适合引用本地资源的 HTML）;
                   'auto' 自动判断（.html 默认 iframe）
    """
    dir_path = Path(results_dir)
    if not dir_path.exists():
        st.info(f"结果目录不存在: {results_dir}")
        return

    files = find_output_files(results_dir, limit=30)
    if not files:
        st.info(f"结果目录为空: {results_dir}")
        return

    st.caption(f"结果目录: `{results_dir}`（共 {len(files)} 个文件）")

    # 按类型分组展示
    csv_files = [f for f in files if f.suffix.lower() == '.csv']
    png_files = [f for f in files if f.suffix.lower() == '.png']
    html_files = [f for f in files if f.suffix.lower() == '.html']
    txt_files = [f for f in files if f.suffix.lower() == '.txt']

    # CSV
    for f in csv_files:
        st.subheader(f"📊 {f.name}")
        try:
            df = pd.read_csv(f, encoding='utf-8-sig')
            st.dataframe(df, use_container_width=True)
        except Exception as e:
            st.error(f"读取 CSV 失败: {e}")
        st.download_button(
            label=f"下载 {f.name}",
            data=f.read_bytes(),
            file_name=f.name,
            mime='text/csv',
            key=f"dl_csv_{f.name}",
        )
        st.divider()

    # PNG
    for f in png_files:
        st.subheader(f"📈 {f.name}")
        try:
            st.image(str(f), use_container_width=True)
        except Exception as e:
            st.error(f"显示图片失败: {e}")
        st.divider()

    # HTML
    for f in html_files:
        st.subheader(f"🌐 {f.name}")
        content = f.read_text(encoding='utf-8')
        if html_mode == 'main':
            st.html(content)
        else:
            # 自包含 HTML（如 plotly）用 iframe
            try:
                import streamlit.components.v1 as components
                components.html(content, height=600, scrolling=True)
            except Exception:
                st.html(content)
        st.download_button(
            label=f"下载 {f.name}",
            data=f.read_bytes(),
            file_name=f.name,
            mime='text/html',
            key=f"dl_html_{f.name}",
        )
        st.divider()

    # TXT
    for f in txt_files:
        st.subheader(f"📄 {f.name}")
        content = f.read_text(encoding='utf-8')
        st.text(content)
        st.download_button(
            label=f"下载 {f.name}",
            data=f.read_bytes(),
            file_name=f.name,
            mime='text/plain',
            key=f"dl_txt_{f.name}",
        )
        st.divider()


def get_config_factor_names() -> dict:
    """从 config.py 读取各空间的因子名，返回归一化后的集合。

    Returns:
        {'screening': set, 'pre_filter': set, 'post_filter': set}
        因子名已归一化（去除 'Alpha_factors.' 前缀），便于和 UI 列表匹配。
    """
    import config as _config
    result = {'screening': set(), 'pre_filter': set(), 'post_filter': set()}
    fc = getattr(_config, 'factor_config', {})
    for key, target in [('screening_factors', 'screening'),
                        ('pre_filter_factors', 'pre_filter'),
                        ('post_filter_factors', 'post_filter')]:
        factors = fc.get(key, [])
        for f in factors:
            name = f[0] if isinstance(f, (list, tuple)) and len(f) > 0 else f
            name = str(name)
            if name.startswith('Alpha_factors.'):
                name = name[len('Alpha_factors.'):]
            result[target].add(name)
    return result


def _extract_timestamp(filename: str) -> str:
    """从文件名提取时间戳，如 'results_20260705_080246.csv' -> '20260705_080246'。"""
    import re
    m = re.search(r'(\d{8}_\d{6})', filename)
    return m.group(1) if m else ''


def display_results_ordered(
    results_dir: str,
    file_order: list[tuple[str, str, str]] | None = None,
    html_mode: str = 'iframe',
):
    """按指定顺序展示最新一次运行的结果文件。

    Parameters:
        results_dir: 结果目录绝对路径
        file_order: 文件展示顺序，每项为 (keyword, ext, description)。
                    keyword 匹配文件名包含的关键字（子串匹配），ext 为扩展名（如 '.txt'）。
                    None 时使用默认顺序：txt → csv → html → png。
        html_mode: 'iframe' 用 st.components.v1.html（适合自包含 plotly HTML）;
                   'main' 用 st.html（适合引用本地资源的 HTML）
    """
    import pandas as pd

    dir_path = Path(results_dir)
    if not dir_path.exists():
        st.info(f"结果目录不存在: {results_dir}")
        return

    all_files = [f for f in dir_path.iterdir() if f.is_file()]
    if not all_files:
        st.info(f"结果目录为空: {results_dir}")
        return

    # 提取时间戳并找出最新的
    timestamped = {}
    no_timestamp = []
    for f in all_files:
        ts = _extract_timestamp(f.name)
        if ts:
            timestamped.setdefault(ts, []).append(f)
        else:
            no_timestamp.append(f)

    if timestamped:
        latest_ts = max(timestamped.keys())
        latest_files = timestamped[latest_ts]
        st.caption(f"结果目录: `{results_dir}`（最新运行: {latest_ts}）")
    else:
        latest_files = all_files
        st.caption(f"结果目录: `{results_dir}`")

    # 默认顺序
    if file_order is None:
        file_order = [
            ('', '.txt', '文本报告'),
            ('', '.csv', 'CSV 数据文件'),
            ('', '.html', 'HTML 可视化'),
            ('', '.png', '图片'),
        ]

    # 按指定顺序匹配文件
    displayed = set()
    for keyword, ext, desc in file_order:
        matched = [f for f in latest_files
                   if f.suffix.lower() == ext.lower() and (not keyword or keyword in f.name)]
        matched.sort(key=lambda x: x.name)
        for f in matched:
            # M1-4 修复: 防御性跳过已展示文件
            # 原 bug: TOOL1_FILE_ORDER 中 '分析报告' 是 '综合分析报告' 的子串，
            # 同一文件会被多个 keyword 匹配，导致重复展示
            if f in displayed:
                continue
            displayed.add(f)
            ext_lower = f.suffix.lower()
            if ext_lower == '.txt':
                st.subheader(f"📄 {f.name}")
                if desc:
                    st.caption(f"💡 {desc}")
                st.text(f.read_text(encoding='utf-8'))
            elif ext_lower == '.csv':
                st.subheader(f"📊 {f.name}")
                if desc:
                    st.caption(f"💡 {desc}")
                try:
                    df = pd.read_csv(f, encoding='utf-8-sig')
                    st.dataframe(df, use_container_width=True)
                except Exception as e:
                    st.error(f"读取 CSV 失败: {e}")
            elif ext_lower == '.html':
                st.subheader(f"🌐 {f.name}")
                if desc:
                    st.caption(f"💡 {desc}")
                content = f.read_text(encoding='utf-8')
                if html_mode == 'main':
                    st.html(content)
                else:
                    try:
                        import streamlit.components.v1 as components
                        components.html(content, height=600, scrolling=True)
                    except Exception:
                        st.html(content)
            elif ext_lower == '.png':
                st.subheader(f"📈 {f.name}")
                if desc:
                    st.caption(f"💡 {desc}")
                try:
                    st.image(str(f), use_container_width=True)
                except Exception as e:
                    st.error(f"显示图片失败: {e}")
            st.download_button(
                label=f"下载 {f.name}",
                data=f.read_bytes(),
                file_name=f.name,
                key=f"dl_ordered_{f.name}",
            )
            st.divider()

    # 展示未匹配到顺序规则的其他文件
    others = [f for f in latest_files if f not in displayed]
    for f in sorted(others, key=lambda x: x.name):
        ext_lower = f.suffix.lower()
        if ext_lower == '.png':
            st.subheader(f"📈 {f.name}")
            try:
                st.image(str(f), use_container_width=True)
            except Exception as e:
                st.error(f"显示图片失败: {e}")
        elif ext_lower == '.html':
            st.subheader(f"🌐 {f.name}")
            content = f.read_text(encoding='utf-8')
            if html_mode == 'main':
                st.html(content)
            else:
                try:
                    import streamlit.components.v1 as components
                    components.html(content, height=600, scrolling=True)
                except Exception:
                    st.html(content)
        elif ext_lower == '.csv':
            st.subheader(f"📊 {f.name}")
            try:
                df = pd.read_csv(f, encoding='utf-8-sig')
                st.dataframe(df, use_container_width=True)
            except Exception as e:
                st.error(f"读取 CSV 失败: {e}")
        elif ext_lower == '.txt':
            st.subheader(f"📄 {f.name}")
            st.text(f.read_text(encoding='utf-8'))
        else:
            st.subheader(f"📎 {f.name}")
        st.download_button(
            label=f"下载 {f.name}",
            data=f.read_bytes(),
            file_name=f.name,
            key=f"dl_other_{f.name}",
        )
        st.divider()


def check_run_state() -> dict | None:
    """检查全局变量中的运行状态。

    Returns:
        None: 无运行记录
        {'running': True, 'thread': ..., 'log_capture': ..., 'tool_name': ..., 'results_dir': ...}: 正在运行
        {'running': False, 'log_capture': ..., 'tool_name': ..., 'results_dir': ...}: 已完成
    """
    if _current_thread is None:
        return None
    if isinstance(_current_thread, subprocess.Popen):
        poll = _current_thread.poll()
        running = (poll is None)
    else:
        running = _current_thread.is_alive()
    if running:
        return {
            'running': True,
            'thread': _current_thread,
            'log_capture': _current_log_capture,
            'tool_name': _current_tool_name,
            'results_dir': _current_results_dir,
        }
    return {
        'running': False,
        'thread': _current_thread,
        'log_capture': _current_log_capture,
        'tool_name': _current_tool_name,
        'results_dir': _current_results_dir,
    }


def clear_run_state():
    """清除全局变量中的运行记录（用于"开始新运行"）。"""
    global _current_thread, _current_log_capture, _current_tool_name, _current_results_dir
    _current_thread = None
    _current_log_capture = None
    _current_tool_name = None
    _current_results_dir = None


def force_unlock(stop_func=None):
    """原子化强制解锁：安全地停止工具并清除运行状态。

    修复 H-6/H-11: 原实现在 tool3_ui.py / tool4_ui.py 中内联实现强制解锁逻辑，
    存在 TOCTOU（Time-of-Check-to-Time-of-Use）竞争：
    1. ``_tool_lock.locked()`` 检查与 ``release()`` 之间状态可能变化
    2. ``release()`` 与 ``clear_run_state()`` 之间无锁保护，新运行可能趁虚而入
    3. ``_current_thread`` 被清除时可能仍在运行（join 超时）

    本函数通过以下顺序保证原子性：
    1. 通知工具停止（stop_func）
    2. 等待线程退出（join timeout）
    3. 释放可能被崩溃线程持有的锁（try/except 处理未持有情况）
    4. 持锁期间清除全局状态（防止新运行趁虚而入）

    Parameters:
        stop_func: 可选的可调用对象，用于通知工具停止（如 lambda: tool3.set_control_events(stop_event=_evt)）
    """
    global _current_thread, _current_log_capture, _current_tool_name, _current_results_dir

    # 1. 通知工具停止
    if stop_func is not None:
        try:
            stop_func()
        except Exception as e:
            import logging
            logging.getLogger('ui_common').warning(f"force_unlock: stop_func 异常: {e}")

    # 2. 等待运行中的线程退出（最多 5 秒）
    thread = _current_thread
    if thread is not None and hasattr(thread, 'is_alive') and thread.is_alive():
        thread.join(timeout=5)
        # M4-2 修复: join 超时后检查线程是否仍存活
        # 原 bug: join(timeout=5) 后无条件释放锁，超时未结束的线程仍可能在访问共享状态，
        # 此时释放锁 + 清除 _current_thread 会导致竞态（线程访问已清空的全局变量）
        if thread.is_alive():
            import logging
            logging.getLogger('ui_common').warning(
                "force_unlock: 线程 5 秒内未退出，可能存在卡死，仍将强制释放锁"
            )

    # 3. 释放可能被崩溃线程持有的锁（不先检查 locked()，避免 TOCTOU）
    try:
        _tool_lock.release()
    except RuntimeError:
        pass  # 锁未被持有，无需释放

    # 4. 持锁期间清除全局状态（原子操作，防止新运行趁虚而入）
    _tool_lock.acquire()
    try:
        _current_thread = None
        _current_log_capture = None
        _current_tool_name = None
        _current_results_dir = None
    finally:
        _tool_lock.release()


def render_run_panel(
    tool_name: str,
    run_config_func,
    target_func,
    logger_names: list[str],
    results_dir: str,
    html_mode: str = 'auto',
    file_order: list[tuple[str, str, str]] | None = None,
):
    """渲染运行面板：配置区 + 运行按钮 + 实时日志 + 结果展示。

    这是所有 toolN_ui.py 的统一入口，处理：
    1. 串行锁检查（另一个工具正在运行则阻止）
    2. session_state 状态恢复（Streamlit rerun 后）
    3. 线程启动 + 实时日志轮询
    4. 完成后展示结果文件

    Parameters:
        tool_name: 工具显示名
        run_config_func: 无参可调用，渲染配置控件并在按下"运行"时返回 True/False
                         （配置值应在内部写入 session_state 或返回配置 dict）
        target_func: 无参可调用，执行工具主体（已 patch 好模块级变量）
        logger_names: 要捕获的 logger 名称列表
        results_dir: 结果输出目录绝对路径
        html_mode: 结果 HTML 展示模式
        file_order: 结果文件展示顺序，每项为 (keyword, ext, description)。
                    None 时使用旧版 display_results（按类型分组）。
    """
    st.title(tool_name)

    # 检查是否有正在运行的任务
    state = check_run_state()

    if state is not None and state.get('running'):
        st.warning(f"⏳ {state['tool_name']} 正在运行中，请等待完成 ...")
        thread = state['thread']
        log_capture = state['log_capture']
        wait_for_completion(thread, log_capture)
        st.success(f"✅ {state['tool_name']} 运行完成！")
        st.subheader("运行日志")
        st.code(log_capture.get_all(), language='log')
        st.subheader("结果文件")
        if file_order is not None:
            display_results_ordered(state['results_dir'], file_order=file_order, html_mode=html_mode)
        else:
            display_results(state['results_dir'], html_mode=html_mode)
        if st.button("🔄 清除记录，开始新运行", key="clear_state"):
            clear_run_state()
            st.rerun()
        return

    if state is not None and not state.get('running'):
        # 已完成：展示日志和结果
        st.success(f"✅ {state['tool_name']} 运行完成！")
        log_capture = state['log_capture']
        with st.expander("运行日志", expanded=False):
            st.code(log_capture.get_all(), language='log')
        st.subheader("结果文件")
        if file_order is not None:
            display_results_ordered(state['results_dir'], file_order=file_order, html_mode=html_mode)
        else:
            display_results(state['results_dir'], html_mode=html_mode)
        if st.button("🔄 清除记录，开始新运行", key="clear_state_done"):
            clear_run_state()
            st.rerun()
        st.divider()

    # 串行锁检查
    if is_tool_running():
        st.error("⛔ 另一个工具正在运行中，请等待其完成后再启动新任务。")
        st.stop()

    # 渲染配置区
    st.subheader("⚙️ 参数配置")
    should_run = run_config_func()

    if should_run:
        # 启动工具线程（全局变量会在 run_tool_threaded 中自动设置）
        run_tool_threaded(
            target_func=target_func,
            logger_names=logger_names,
            tool_name=tool_name,
            results_dir=results_dir,
        )
        st.rerun()


def parse_int_range(start: int, stop: int, step: int = 1) -> range:
    """从 start/stop/step 构建 range（确保 stop >= start）。"""
    if stop < start:
        stop = start
    if step < 1:
        step = 1
    return range(start, stop + 1, step)


def parse_float_list(text: str) -> list[float]:
    """解析逗号分隔的浮点数列表，如 '0.1, 0.2, 0.5'。"""
    return [float(x.strip()) for x in text.split(',') if x.strip()]
