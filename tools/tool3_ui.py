# -*- coding: utf-8 -*-
"""Tool3 持仓参数优化 Streamlit UI

启动方式：
    cd d:\\TraeCode\\基金轮动\\fund-rotation
    streamlit run tools/tool3_ui.py --server.port 8503
"""

import sys
import os
import time as time_module
import threading
from datetime import datetime
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

import streamlit as st

from tools import ui_common
from tools import tool3_param_optimizer as tool3


# Tool3 结果文件展示顺序及用途说明
TOOL3_FILE_ORDER = [
    ('report', '.txt',
     '参数搜索报告。包含最优参数组合、回测指标汇总等信息。'),
    ('results', '.csv',
     '所有参数组合的完整结果数据。包含每次试验的参数和回测指标，可用于离线分析。'),
    ('param_search', '.png',
     '各参数对优化目标的影响图。展示单个参数变化时目标值的变化趋势。'),
]


def main():
    st.title("Tool3 持仓参数优化")

    state = ui_common.check_run_state()

    if state is not None and state.get('running'):
        log_capture = state['log_capture']
        thread = state['thread']

        col1, col2 = st.columns(2)
        with col1:
            if st.button("⏹️ 结束运行", key="stop_tool3"):
                # 通知 tool3 停止（设置停止事件，run_backtest/main 循环检查时退出）
                _evt = threading.Event()
                _evt.set()
                tool3.set_control_events(stop_event=_evt)
                ui_common.clear_run_state()
                st.rerun()
        with col2:
            if st.button("🔄 重新开始", key="restart_tool3"):
                ui_common.clear_run_state()
                st.rerun()

        # 进度条
        current, total, stage = tool3.get_progress()
        if total > 0:
            pct = min(current / total, 1.0)
            st.progress(pct, text=f"迭代 {current} / {total}")
            st.caption(f"当前阶段: {stage}")
        else:
            st.caption("正在准备数据...")

        log_content = log_capture.get_recent_reversed(500) or '(等待输出 ...)'
        st.text_area(
            "运行日志（最新在最上方）",
            value=log_content,
            height=400,
            disabled=True,
            key=f'tool3_log_{int(time_module.time())}',
        )

        if thread.is_alive():
            time_module.sleep(2)
            st.rerun()
        else:
            ui_common.clear_run_state()
            st.success(f"✅ {state['tool_name']} 运行完成！")
            st.subheader("结果文件")
            ui_common.display_results_ordered(
                state['results_dir'],
                file_order=TOOL3_FILE_ORDER,
            )
            if st.button("🔄 开始新运行", key="new_run_tool3"):
                st.rerun()
        return

    if state is not None and not state.get('running'):
        st.success(f"✅ {state['tool_name']} 运行完成！")
        with st.expander("运行日志（最新在最上方）", expanded=False):
            st.code(state['log_capture'].get_all_reversed(), language='log')
        st.subheader("结果文件")
        ui_common.display_results_ordered(
            state['results_dir'],
            file_order=TOOL3_FILE_ORDER,
        )
        if st.button("🔄 清除记录，开始新运行", key="clear_t3_done"):
            ui_common.clear_run_state()
            st.rerun()
        st.divider()

    if ui_common.is_tool_running():
        st.error("⛔ 另一个工具正在运行中，请等待其完成。")
        if st.button("🔓 强制解锁（上次运行异常退出时使用）", key="force_unlock_t3"):
            # 修复 P0-5: 先通知工具停止并等待线程退出，再释放锁
            # 避免线程仍在跑时释放锁，导致下一个工具并发污染 HDF 缓存
            _evt = threading.Event()
            _evt.set()
            tool3.set_control_events(stop_event=_evt)
            _st = ui_common.check_run_state()
            if _st is not None and _st.get('running'):
                _th = _st.get('thread')
                if _th is not None and _th.is_alive():
                    _th.join(timeout=5)
            if ui_common._tool_lock.locked():
                ui_common._tool_lock.release()
            ui_common.clear_run_state()
            st.rerun()
        st.stop()

    st.subheader("⚙️ 参数配置")

    output_name = st.text_input(
        "输出目录名",
        value="ui_run",
        help="结果保存到 data/tool3结果/{此名称}/",
        key='tool3_output_name',
    )

    with st.expander("1. 持仓周期 (holding_period)", expanded=False):
        opt_hp = st.checkbox("启用", value=False, key='tool3_opt_hp')
        if opt_hp:
            c1, c2, c3 = st.columns(3)
            with c1: hp_start = st.number_input("start", value=3, step=1, key='tool3_hp_start')
            with c2: hp_stop = st.number_input("stop", value=19, step=1, key='tool3_hp_stop')
            with c3: hp_step = st.number_input("step", value=1, min_value=1, step=1, key='tool3_hp_step')

    with st.expander("2. 最大持仓数量 (max_holding_count)", expanded=False):
        opt_mhc = st.checkbox("启用", value=False, key='tool3_opt_mhc')
        if opt_mhc:
            c1, c2, c3 = st.columns(3)
            with c1: mhc_start = st.number_input("start", value=3, step=1, key='tool3_mhc_start')
            with c2: mhc_stop = st.number_input("stop", value=10, step=1, key='tool3_mhc_stop')
            with c3: mhc_step = st.number_input("step", value=1, min_value=1, step=1, key='tool3_mhc_step')

    with st.expander("3. 资金重新分配 (reallocate_funds)", expanded=False):
        opt_rf = st.checkbox("启用（测试 True/False 两种）", value=False, key='tool3_opt_rf')

    with st.expander("4. 偏移天数 (offset_list)", expanded=False):
        opt_ol = st.checkbox("启用", value=True, key='tool3_opt_ol')
        if opt_ol:
            c1, c2, c3 = st.columns(3)
            with c1: ol_start = st.number_input("start", value=0, step=1, key='tool3_ol_start')
            with c2: ol_stop = st.number_input("stop", value=4, step=1, key='tool3_ol_stop')
            with c3: ol_step = st.number_input("step", value=1, min_value=1, step=1, key='tool3_ol_step')

    any_enabled = any([opt_hp, opt_mhc, opt_rf, opt_ol])
    if not any_enabled:
        st.warning("请至少启用一个优化项。")

    if st.button("🚀 运行参数优化", type="primary", key="run_tool3", disabled=not any_enabled):
        results_dir = str(PROJECT_ROOT / 'data' / 'tool3结果' / output_name)
        os.makedirs(results_dir, exist_ok=True)

        tool3.output_dir = results_dir
        tool3.OPT_HOLDING_PERIOD = opt_hp
        tool3.OPT_MAX_HOLDING_COUNT = opt_mhc
        tool3.OPT_REALLOCATE_FUNDS = opt_rf
        tool3.OPT_OFFSET_LIST = opt_ol

        if opt_hp:
            tool3.HOLDING_PERIOD_RANGE = ui_common.parse_int_range(hp_start, hp_stop, hp_step)
        if opt_mhc:
            tool3.MAX_HOLDING_COUNT_RANGE = ui_common.parse_int_range(mhc_start, mhc_stop, mhc_step)
        if opt_ol:
            tool3.OFFSET_RANGE = ui_common.parse_int_range(ol_start, ol_stop, ol_step)

        ui_common.run_tool_threaded(
            target_func=tool3.main,
            logger_names=['tool3_param_optimizer'],
            tool_name="Tool3 持仓参数优化",
            results_dir=results_dir,
        )
        st.rerun()


if __name__ == '__main__':
    main()
