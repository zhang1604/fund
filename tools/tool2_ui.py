# -*- coding: utf-8 -*-
"""Tool2 因子参数搜索 Streamlit UI"""

import sys
import os
import subprocess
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


def _is_subprocess(state):
    """判断当前运行状态是否为子进程模式。"""
    return state is not None and isinstance(state.get('thread'), subprocess.Popen)


def main():
    st.title("Tool2 因子参数搜索")

    state = ui_common.check_run_state()

    if state is not None and state.get('running'):
        log_capture = state['log_capture']
        process = state['thread']
        is_sub = _is_subprocess(state)
        progress_file = st.session_state.get('tool2_progress_file', '')
        stop_file = st.session_state.get('tool2_stop_file', '')

        col1, col2 = st.columns(2)
        with col1:
            if st.button("⏹️ 结束运行", key="stop_tool2"):
                if is_sub:
                    ui_common.kill_subprocess(process, stop_file, progress_file)
                else:
                    stop_event = st.session_state.get('tool2_stop_event')
                    pause_event = st.session_state.get('tool2_pause_event')
                    if stop_event is not None:
                        stop_event.set()
                    if pause_event is not None:
                        pause_event.set()
                    if process is not None and process.is_alive():
                        process.join(timeout=10)
                # 清理
                ui_common.clear_run_state()
                for key in ['tool2_stop_event', 'tool2_pause_event',
                            'tool2_progress_file', 'tool2_stop_file']:
                    st.session_state.pop(key, None)
                st.rerun()
        with col2:
            if st.button("🔄 重新开始", key="restart_tool2"):
                if is_sub:
                    ui_common.kill_subprocess(process, stop_file, progress_file)
                else:
                    stop_event = st.session_state.get('tool2_stop_event')
                    pause_event = st.session_state.get('tool2_pause_event')
                    if stop_event is not None:
                        stop_event.set()
                    if pause_event is not None:
                        pause_event.set()
                    if process is not None and process.is_alive():
                        process.join(timeout=10)
                ui_common.clear_run_state()
                for key in ['tool2_stop_event', 'tool2_pause_event',
                            'tool2_progress_file', 'tool2_stop_file']:
                    st.session_state.pop(key, None)
                st.rerun()

        # 进度条
        if is_sub and progress_file:
            current, total, stage = ui_common.read_progress_file(progress_file)
        else:
            from tools import tool2_factors_search as tool2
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

        # 判断是否仍在运行
        if is_sub:
            still_running = (process.poll() is None)
        else:
            still_running = process.is_alive()

        if still_running:
            st.info("⏳ 正在运行中，日志每 2 秒自动刷新...")
            time_module.sleep(2)
            st.rerun()
        else:
            # 清理临时文件
            if progress_file and os.path.exists(progress_file):
                try:
                    os.remove(progress_file)
                except Exception:
                    pass
            if stop_file and os.path.exists(stop_file):
                try:
                    os.remove(stop_file)
                except Exception:
                    pass
            ui_common.clear_run_state()
            for key in ['tool2_stop_event', 'tool2_pause_event',
                        'tool2_progress_file', 'tool2_stop_file']:
                st.session_state.pop(key, None)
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

        combine_mode = st.radio(
            "因子组合模式",
            options=["覆盖config因子", "与config因子取并集"],
            index=0,
            help="覆盖=只替换config中同类同名因子，保留其他因子；并集=选中因子与config因子组合测试",
            key='tool2_combine_mode',
        )
        combine_mode_val = 'override' if combine_mode == "覆盖config因子" else 'union'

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
                        if combine_mode_val == 'override':
                            st.info(f"📋 与 config.py 前置过滤重叠: {', '.join(overlap_pf)}（覆盖模式下将替换该同名因子，保留其他因子）")
                        else:
                            st.info(f"📋 与 config.py 前置过滤重叠: {', '.join(overlap_pf)}（并集模式下将同时使用）")
                if 'post_filter' in factor_types_preview:
                    overlap_postf = [f for f in filter_factors if f in config_postf]
                    if overlap_postf:
                        if combine_mode_val == 'override':
                            st.info(f"📋 与 config.py 后置过滤重叠: {', '.join(overlap_postf)}（覆盖模式下将替换该同名因子，保留其他因子）")
                        else:
                            st.info(f"📋 与 config.py 后置过滤重叠: {', '.join(overlap_postf)}（并集模式下将同时使用）")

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
                    if combine_mode_val == 'override':
                        st.info(f"📋 与 config.py 重叠的因子: {', '.join(overlap_sf)}（覆盖模式下将替换该同名因子，保留其他因子）")
                    else:
                        st.info(f"📋 与 config.py 重叠的因子: {', '.join(overlap_sf)}（并集模式下将同时使用）")
                else:
                    if combine_mode_val == 'union':
                        st.caption("☑️ 选中因子将与 config 因子合并搜索")
                    else:
                        st.caption("☑️ 选中因子将作为新增项加入 config（无同名因子可替换）")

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

            # 构建环境变量
            env_vars = {
                'TOOL2_OUTPUT_DIR': results_dir,
                'TOOL2_ENABLE_FILTER_OPTIMIZATION': '1' if enable_filter else '0',
                'TOOL2_FACTOR_COMBINE_MODE': combine_mode_val,
            }

            if enable_filter:
                env_vars['TOOL2_FILTER_FACTOR_NAMES'] = ','.join(filter_factors)
                env_vars['TOOL2_FILTER_PARAM_START'] = str(param_start)
                env_vars['TOOL2_FILTER_PARAM_STOP'] = str(param_stop)
                env_vars['TOOL2_FILTER_PARAM_STEP'] = str(param_step)
                env_vars['TOOL2_FILTER_RULES'] = ','.join(
                    filter_rules + [x.strip() for x in custom_rules.split(',') if x.strip()]
                )
                env_vars['TOOL2_FILTER_KEEP_CONDITIONS'] = ','.join(
                    str(c) for c in keep_conditions
                )
                env_vars['TOOL2_FILTER_FACTOR_TYPES'] = ','.join(factor_types)
            else:
                env_vars['TOOL2_SCREENING_FACTOR_NAMES'] = ','.join(screening_factors)
                env_vars['TOOL2_SCREENING_PARAM_START'] = str(sparam_start)
                env_vars['TOOL2_SCREENING_PARAM_STOP'] = str(sparam_stop)
                env_vars['TOOL2_SCREENING_PARAM_STEP'] = str(sparam_step)
                env_vars['TOOL2_SCREENING_ASCENDING'] = ','.join(str(a) for a in ascending)

            script_path = str(PROJECT_ROOT / 'tools' / 'tool2_factors_search.py')
            process, log_capture, reader_thread, progress_file, stop_file = \
                ui_common.run_subprocess_with_control(
                    script_path=script_path,
                    env_vars=env_vars,
                    tool_name="Tool2 因子参数搜索",
                    results_dir=results_dir,
                )

            st.session_state['tool2_progress_file'] = progress_file
            st.session_state['tool2_stop_file'] = stop_file

            st.rerun()


if __name__ == '__main__':
    main()
