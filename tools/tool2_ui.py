# -*- coding: utf-8 -*-
"""Tool2 因子参数搜索 Streamlit UI"""

import sys
import os
import time as time_module
from datetime import datetime
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

import matplotlib
matplotlib.use('Agg')

import streamlit as st

from tools import ui_common
from tools import tool2_factors_search as tool2

MAX_LOG_LINES = 500
LOG_DISPLAY_HEIGHT = 400

TOOL2_FILE_ORDER = [
    ('汇总', '.csv',
     '所有因子的汇总结果。按目标指标排序，快速对比不同因子的优化效果。'),
    ('results', '.csv',
     '各因子的详细搜索结果数据。包含每个参数组合的回测指标。'),
    ('optimization', '.png',
     '因子优化直方图。展示参数取值与目标指标的关系，帮助理解参数敏感性。'),
]


def main():
    st.title("Tool2 因子参数搜索")

    state = ui_common.check_run_state()

    if state is not None and state.get('running'):
        log_capture = state['log_capture']
        thread = state['thread']
        stop_event = st.session_state.get('tool2_stop_event')
        pause_event = st.session_state.get('tool2_pause_event')
        is_paused = pause_event is not None and not pause_event.is_set()

        col1, col2, col3 = st.columns(3)
        with col1:
            if st.button("⏸️ 暂停运行" if not is_paused else "▶️ 继续运行", key="pause_tool2"):
                if pause_event is not None:
                    if is_paused:
                        pause_event.set()
                    else:
                        pause_event.clear()
                st.rerun()
        with col2:
            if st.button("⏹️ 结束运行", key="stop_tool2"):
                if stop_event is not None:
                    stop_event.set()
                if pause_event is not None:
                    pause_event.set()
                # 等待线程退出（最多 10 秒）
                if thread is not None and thread.is_alive():
                    thread.join(timeout=10)
                # 强制清理状态
                tool2._progress.set_total(0)
                tool2._stop_event = None
                tool2._pause_event = None
                ui_common.clear_run_state()
                st.session_state.pop('tool2_stop_event', None)
                st.session_state.pop('tool2_pause_event', None)
                st.rerun()
        with col3:
            if st.button("🔄 重新开始", key="restart_tool2"):
                if stop_event is not None:
                    stop_event.set()
                if pause_event is not None:
                    pause_event.set()
                if thread is not None and thread.is_alive():
                    thread.join(timeout=10)
                tool2._progress.set_total(0)
                tool2._stop_event = None
                tool2._pause_event = None
                ui_common.clear_run_state()
                st.session_state.pop('tool2_stop_event', None)
                st.session_state.pop('tool2_pause_event', None)
                st.rerun()

        current, total, stage = tool2.get_progress()
        if total > 0:
            pct = min(current / total, 1.0)
            st.progress(pct, text=f"迭代 {current} / {total}")
            st.caption(f"当前阶段: {stage}")
        else:
            st.caption("正在准备数据...")

        log_content = log_capture.get_recent_reversed(MAX_LOG_LINES) or '(等待输出 ...)'
        st.text_area(
            "运行日志（最新在最上方）",
            value=log_content,
            height=LOG_DISPLAY_HEIGHT,
            disabled=True,
            key=f'tool2_log_{int(time_module.time())}',
        )

        if thread.is_alive():
            status = "⏸️ 已暂停" if is_paused else "⏳ 正在运行中"
            st.info(f"{status}，日志每 2 秒自动刷新...")
            time_module.sleep(2)
            st.rerun()
        else:
            ui_common.clear_run_state()
            st.success(f"✅ {state['tool_name']} 运行完成！")
            st.subheader("结果文件")
            ui_common.display_results_ordered(
                state['results_dir'],
                file_order=TOOL2_FILE_ORDER,
            )
            if st.button("🔄 开始新运行", key="new_run_tool2"):
                st.rerun()
        return

    elif state is not None and not state.get('running'):
        results_dir = state.get('results_dir', '')
        st.success("✅ 运行完成！")

        log_capture = state.get('log_capture')
        if log_capture:
            log_content = log_capture.get_all_reversed()
            with st.expander("运行日志", expanded=True):
                st.text_area(
                    "日志",
                    value=log_content,
                    height=LOG_DISPLAY_HEIGHT,
                    disabled=True,
                    key='tool2_log_done',
                )

        if results_dir and os.path.exists(results_dir):
            ui_common.display_results_ordered(results_dir, TOOL2_FILE_ORDER)

        if st.button("🔄 重新运行", key="rerun_tool2"):
            ui_common.clear_run_state()
            st.rerun()

    else:
        mode = st.radio(
            "优化模式",
            options=["过滤因子优化", "筛选因子优化"],
            index=0,
            help="过滤因子优化=区域1（pre_filter/post_filter）；筛选因子优化=区域2（screening 排序选股）",
            key='tool2_mode',
        )
        enable_filter = (mode == "过滤因子优化")

        output_name = st.text_input(
            "输出目录名",
            value="ui_run",
            help="结果保存到 data/tool2结果/{此名称}/",
            key='tool2_output_name',
        )

        all_factors = ui_common.get_all_factor_names()
        config_factors = ui_common.get_config_factor_names()

        if enable_filter:
            st.markdown("#### 过滤因子配置")
            config_pf = config_factors['pre_filter']
            config_postf = config_factors['post_filter']
            st.caption(
                f"config.py 中已有前置过滤因子: {', '.join(sorted(config_pf)) if config_pf else '（无）'}；"
                f"后置过滤因子: {', '.join(sorted(config_postf)) if config_postf else '（无）'}"
            )
            filter_factors = st.multiselect(
                "因子名称",
                options=all_factors,
                default=['MaxDrawdown'],
                key='tool2_filter_factors',
            )
            if filter_factors:
                factor_types_preview = st.session_state.get('tool2_ftype', ['pre_filter'])
                if 'pre_filter' in factor_types_preview:
                    overlap_pf = [f for f in filter_factors if f in config_pf]
                    if overlap_pf:
                        st.info(f"📋 与 config.py 前置过滤重叠: {', '.join(overlap_pf)}（将覆盖 config 配置）")
                if 'post_filter' in factor_types_preview:
                    overlap_postf = [f for f in filter_factors if f in config_postf]
                    if overlap_postf:
                        st.info(f"📋 与 config.py 后置过滤重叠: {', '.join(overlap_postf)}（将覆盖 config 配置）")

            col1, col2, col3 = st.columns(3)
            with col1:
                param_start = st.number_input("参数 start", value=20, step=1, key='tool2_fparam_start')
            with col2:
                param_stop = st.number_input("参数 stop", value=250, step=1, key='tool2_fparam_stop')
            with col3:
                param_step = st.number_input("参数 step", value=10, step=1, key='tool2_fparam_step')

            st.markdown("##### 过滤规则")
            st.caption("选择预设规则，或在下方输入自定义规则（两者会合并）")

            filter_rules = st.multiselect(
                "预设规则",
                options=ui_common.PRESET_FILTER_RULES,
                default=['pct:<30'],
                key='tool2_filter_rules',
            )

            custom_rules = st.text_input(
                "自定义规则（逗号分隔，如 pct:<20, val:>0.5）",
                value="",
                key='tool2_custom_rules',
            )

            if custom_rules:
                st.info(f"自定义规则: {custom_rules}")

            keep_conditions = st.multiselect(
                "保留条件",
                options=[False, True],
                default=[False],
                format_func=lambda x: "False（淘汰）" if not x else "True（保留）",
                key='tool2_keep',
            )

            factor_types = st.multiselect(
                "因子类型",
                options=['pre_filter', 'post_filter'],
                default=['pre_filter'],
                key='tool2_ftype',
            )
        else:
            st.markdown("#### 筛选因子配置")
            config_sf = config_factors['screening']
            st.caption(
                f"config.py 中已有筛选因子: {', '.join(sorted(config_sf)) if config_sf else '（无）'}"
            )
            screening_factors = st.multiselect(
                "因子名称",
                options=all_factors,
                default=['Alpha_001'],
                key='tool2_screen_factors',
            )
            if screening_factors:
                overlap_sf = [f for f in screening_factors if f in config_sf]
                if overlap_sf:
                    st.info(f"📋 与 config.py 重叠的因子: {', '.join(overlap_sf)}（将覆盖 config 配置）")
                else:
                    st.caption("☑️ 选中因子均不在 config.py 中（将与 config 因子合并搜索）")

            col1, col2, col3 = st.columns(3)
            with col1:
                sparam_start = st.number_input("参数 start", value=10, step=1, key='tool2_sparam_start')
            with col2:
                sparam_stop = st.number_input("参数 stop", value=100, step=1, key='tool2_sparam_stop')
            with col3:
                sparam_step = st.number_input("参数 step", value=5, step=1, key='tool2_sparam_step')

            ascending = st.multiselect(
                "排序方式",
                options=[False, True],
                default=[False, True],
                format_func=lambda x: "False（降序）" if not x else "True（升序）",
                key='tool2_ascending',
            )

        results_dir = str(PROJECT_ROOT / 'data' / 'tool2结果' / output_name)

        if st.button("🚀 运行因子参数搜索", type="primary", key="run_tool2"):
            os.makedirs(results_dir, exist_ok=True)

            tool2.OUTPUT_DIR = results_dir
            tool2.ENABLE_FILTER_OPTIMIZATION = enable_filter

            if enable_filter:
                tool2.FILTER_FACTOR_NAMES = filter_factors
                tool2.FILTER_PARAM_VALUES = list(range(param_start, param_stop + 1, param_step))
                tool2.FILTER_RULES = filter_rules + [x.strip() for x in custom_rules.split(',') if x.strip()]
                tool2.FILTER_KEEP_CONDITIONS = keep_conditions
                tool2.FILTER_FACTOR_TYPES = factor_types
            else:
                tool2.SCREENING_FACTOR_NAMES = screening_factors
                tool2.SCREENING_PARAM_VALUES = list(range(sparam_start, sparam_stop + 1, sparam_step))
                tool2.SCREENING_ASCENDING = ascending

            def _run_tool2():
                tool2.main()

            thread, log_capture, pause_event, stop_event = ui_common.run_tool_with_control(
                target_func=_run_tool2,
                logger_names=['tool2_factors_search'],
                tool_name="Tool2 因子参数搜索",
                results_dir=results_dir,
            )
            
            st.session_state['tool2_stop_event'] = stop_event
            st.session_state['tool2_pause_event'] = pause_event
            tool2.set_control_events(stop_event=stop_event, pause_event=pause_event)

            st.rerun()


if __name__ == '__main__':
    main()
