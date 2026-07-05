# -*- coding: utf-8 -*-
"""Tool4 贝叶斯优化参数搜索 Streamlit UI

启动方式：
    cd d:\\TraeCode\\基金轮动\\fund-rotation
    streamlit run tools/tool4_ui.py --server.port 8504
"""

import os
import sys
import time as time_module
from datetime import datetime
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

import streamlit as st

from tools import ui_common
from tools import tool4_bayesian_optimizer as tool4


def _build_int_space(enable, low, high, step):
    return {
        'enable': enable,
        'type': 'int',
        'low': int(low),
        'high': int(high),
        'step': int(step),
    }


def _build_categorical_space(enable, choices):
    return {
        'enable': enable,
        'type': 'categorical',
        'choices': choices,
    }


def _build_factor_space(factor_names, start, stop, step, rule_choices=None):
    rule_list = [x.strip() for x in rule_choices.split(',')] if rule_choices else None
    param_list = list(range(int(start), int(stop) + 1, int(step)))
    space = {}
    for name in factor_names:
        if rule_list:
            space[name] = {
                'enable': True,
                'param_choices': param_list,
                'rule_choices': rule_list,
            }
        else:
            space[name] = (int(start), int(stop), int(step))
    return space


# Tool4 结果文件展示顺序及用途说明
TOOL4_FILE_ORDER = [
    ('best_params', '.txt',
     '最优参数报告。包含最优 trial 编号、优化目标值、最优参数组合等汇总信息，可直接用于 config.py 配置。'),
    ('top10', '.csv',
     '排名前 10 的试验结果。按优化目标排序，快速查看表现最好的参数组合及其回测指标。'),
    ('results', '.csv',
     '所有试验的完整结果数据。包含每次 trial 的参数和回测指标，可用于离线分析。'),
    ('slice', '.html',
     '切片图（Slice Plot）。展示每个参数单独对优化目标的影响，帮助理解单参数与目标值的关系。'),
    ('importance', '.html',
     '参数重要性图（Parameter Importance）。基于 fANOVA 评估各参数对优化目标的影响程度，'
     '数值越高表示该参数越关键，指导后续调参方向。'),
    ('history', '.html',
     '优化历史图（Optimization History）。展示每次 trial 的目标值变化趋势，'
     '观察优化是否收敛、是否还有改进空间。'),
    ('parallel', '.html',
     '平行坐标图（Parallel Coordinate）。将多参数组合可视化为平行坐标线，'
     '颜色表示目标值好坏，直观展示参数组合与性能的关系。'),
]


def main():
    st.title("Tool4 贝叶斯优化参数搜索")

    state = ui_common.check_run_state()

    if state is not None and state.get('running'):
        log_capture = state['log_capture']
        thread = state['thread']
        stop_event = st.session_state.get('tool4_stop_event')
        pause_event = st.session_state.get('tool4_pause_event')
        is_paused = pause_event is not None and not pause_event.is_set()

        col1, col2, col3 = st.columns(3)
        with col1:
            if st.button("⏸️ 暂停运行" if not is_paused else "▶️ 继续运行", key="pause_tool4"):
                if pause_event is not None:
                    if is_paused:
                        pause_event.set()
                    else:
                        pause_event.clear()
                st.rerun()
        with col2:
            if st.button("⏹️ 结束运行", key="stop_tool4"):
                if stop_event is not None:
                    stop_event.set()
                if pause_event is not None:
                    pause_event.set()  # 唤醒可能暂停的线程
                ui_common.clear_run_state()
                st.rerun()
        with col3:
            if st.button("🔄 重新开始", key="restart_tool4"):
                if stop_event is not None:
                    stop_event.set()
                if pause_event is not None:
                    pause_event.set()
                ui_common.clear_run_state()
                st.rerun()

        # 进度条
        current, total, best_value = tool4.get_progress()
        if total > 0:
            pct = min(current / total, 1.0)
            st.progress(pct, text=f"Trial {current} / {total}")
            if best_value is not None:
                st.caption(f"当前最佳值: {best_value:.6f}")
        else:
            st.caption("正在准备数据...")

        log_content = log_capture.get_recent_reversed(500) or '(等待输出 ...)'
        st.text_area(
            "运行日志（最新在最上方）",
            value=log_content,
            height=400,
            disabled=True,
            key=f'tool4_log_{int(time_module.time())}',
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
                file_order=TOOL4_FILE_ORDER,
            )
            if st.button("🔄 开始新运行", key="new_run_tool4"):
                st.rerun()
        return

    if state is not None and not state.get('running'):
        st.success(f"✅ {state['tool_name']} 运行完成！")
        with st.expander("运行日志（最新在最上方）", expanded=False):
            st.code(state['log_capture'].get_all_reversed(), language='log')
        st.subheader("结果文件")
        ui_common.display_results_ordered(
            state['results_dir'],
            file_order=TOOL4_FILE_ORDER,
        )
        if st.button("🔄 清除记录，开始新运行", key="clear_t4_done"):
            ui_common.clear_run_state()
            st.rerun()
        st.divider()

    if ui_common.is_tool_running():
        st.error("⛔ 另一个工具正在运行中，请等待其完成。")
        if st.button("🔓 强制解锁（上次运行异常退出时使用）", key="force_unlock_t4"):
            if ui_common._tool_lock.locked():
                ui_common._tool_lock.release()
            ui_common.clear_run_state()
            st.rerun()
        st.stop()

    st.subheader("⚙️ 参数配置")

    col_a, col_b, col_c = st.columns(3)
    with col_a:
        output_name = st.text_input(
            "输出目录名",
            value="ui_run",
            help="结果保存到 data/tool4结果/{此名称}/",
            key='tool4_output_name',
        )
    with col_b:
        n_trials = st.number_input(
            "迭代次数 N_TRIALS",
            value=5, min_value=1, step=1,
            help="贝叶斯优化迭代次数，次数越多搜索越充分但耗时越长",
            key='tool4_n_trials',
        )
    with col_c:
        n_jobs = st.number_input(
            "并行数 N_JOBS",
            value=1, min_value=1, step=1,
            help="并行 trial 数量。>1 可加速，但需注意 HDF 文件并发读取问题",
            key='tool4_n_jobs',
        )

    all_factors = ui_common.get_all_factor_names()
    config_factors = ui_common.get_config_factor_names()

    with st.expander("基础参数搜索空间 (SEARCH_SPACE)", expanded=True):
        st.caption("勾选启用的参数参与联合优化，未勾选的使用 config.py 默认值")

        col1, col2, col3, col4 = st.columns([1, 1, 1, 1])
        with col1:
            hp_enable = st.checkbox("holding_period", value=True, key='tool4_hp_enable')
        with col2:
            hp_low = st.number_input("low", value=10, step=1, key='tool4_hp_low', disabled=not hp_enable)
        with col3:
            hp_high = st.number_input("high", value=31, step=1, key='tool4_hp_high', disabled=not hp_enable)
        with col4:
            hp_step = st.number_input("step", value=1, min_value=1, step=1, key='tool4_hp_step', disabled=not hp_enable)

        col1, col2, col3, col4 = st.columns([1, 1, 1, 1])
        with col1:
            mhc_enable = st.checkbox("max_holding_count", value=True, key='tool4_mhc_enable')
        with col2:
            mhc_low = st.number_input("low", value=2, step=1, key='tool4_mhc_low', disabled=not mhc_enable)
        with col3:
            mhc_high = st.number_input("high", value=5, step=1, key='tool4_mhc_high', disabled=not mhc_enable)
        with col4:
            mhc_step = st.number_input("step", value=1, min_value=1, step=1, key='tool4_mhc_step', disabled=not mhc_enable)

        col1, col2, col3, col4 = st.columns([1, 1, 1, 1])
        with col1:
            off_enable = st.checkbox("offset", value=True, key='tool4_off_enable')
        with col2:
            off_low = st.number_input("low", value=0, step=1, key='tool4_off_low', disabled=not off_enable)
        with col3:
            off_high = st.number_input("high", value=30, step=1, key='tool4_off_high', disabled=not off_enable)
        with col4:
            off_step = st.number_input("step", value=1, min_value=1, step=1, key='tool4_off_step', disabled=not off_enable)

        col1, col2 = st.columns([1, 3])
        with col1:
            rf_enable = st.checkbox("reallocate_funds", value=False, key='tool4_rf_enable')
        with col2:
            rf_true = st.checkbox("包含 True", value=True, key='tool4_rf_true', disabled=not rf_enable)
            rf_false = st.checkbox("包含 False", value=True, key='tool4_rf_false', disabled=not rf_enable)

        col1, col2 = st.columns([1, 3])
        with col1:
            kho_enable = st.checkbox("keep_holding_on_empty", value=False, key='tool4_kho_enable')
        with col2:
            kho_true = st.checkbox("包含 True", value=True, key='tool4_kho_true', disabled=not kho_enable)
            kho_false = st.checkbox("包含 False", value=True, key='tool4_kho_false', disabled=not kho_enable)

    with st.expander("筛选因子空间 (SCREENING_FACTOR_SPACE)", expanded=False):
        config_sf = config_factors['screening']
        st.caption(
            f"为所有选中因子应用统一的参数范围 (start, stop, step)。"
            f"config.py 中已有筛选因子: {', '.join(sorted(config_sf)) if config_sf else '（无）'}"
        )
        sf_factors = st.multiselect(
            "因子名称",
            options=all_factors,
            default=[n for n in ['Alpha_001', 'Alpha_002', 'Alpha_003', 'Alpha_004'] if n in all_factors],
            key='tool4_sf_factors',
        )
        if sf_factors:
            overlap_sf = [f for f in sf_factors if f in config_sf]
            if overlap_sf:
                st.info(f"📋 与 config.py 重叠的因子: {', '.join(overlap_sf)}（将覆盖 config 配置）")
            else:
                st.caption("☑️ 选中因子均不在 config.py 中（将与 config 因子合并搜索）")
        col1, col2, col3 = st.columns(3)
        with col1:
            sf_start = st.number_input("param start", value=10, step=1, key='tool4_sf_start')
        with col2:
            sf_stop = st.number_input("param stop", value=61, step=1, key='tool4_sf_stop')
        with col3:
            sf_step = st.number_input("param step", value=10, min_value=1, step=1, key='tool4_sf_step')

        col1, col2 = st.columns(2)
        with col1:
            combo_min = st.number_input(
                "组合数最小值", value=2, min_value=1, step=1,
                help="SF_COMBINATION_COUNT_RANGE: (min, max)。1=单因子，2=双因子组合 ...",
                key='tool4_combo_min',
            )
        with col2:
            combo_max = st.number_input(
                "组合数最大值", value=2, min_value=1, step=1,
                key='tool4_combo_max',
            )

    with st.expander("前置过滤因子空间 (PRE_FILTER_SPACE)", expanded=False):
        config_pf = config_factors['pre_filter']
        st.caption(
            f"为所有选中因子应用统一的参数范围和过滤规则。"
            f"config.py 中已有前置过滤因子: {', '.join(sorted(config_pf)) if config_pf else '（无）'}"
        )
        pf_factors = st.multiselect(
            "因子名称",
            options=all_factors,
            default=[n for n in ['MaxDrawdown'] if n in all_factors],
            key='tool4_pf_factors',
        )
        if pf_factors:
            overlap_pf = [f for f in pf_factors if f in config_pf]
            if overlap_pf:
                st.info(f"📋 与 config.py 重叠的因子: {', '.join(overlap_pf)}（将覆盖 config 配置）")
            else:
                st.caption("☑️ 选中因子均不在 config.py 中（将与 config 因子合并搜索）")
        col1, col2, col3 = st.columns(3)
        with col1:
            pf_start = st.number_input("param start", value=10, step=1, key='tool4_pf_start')
        with col2:
            pf_stop = st.number_input("param stop", value=30, step=1, key='tool4_pf_stop')
        with col3:
            pf_step = st.number_input("param step", value=10, min_value=1, step=1, key='tool4_pf_step')
        pf_rules = st.text_input(
            "过滤规则（逗号分隔，如 pct:<30, pct:<50, val:==0）",
            value="pct:<30, pct:<50, pct:<70, pct:<80",
            key='tool4_pf_rules',
        )

    with st.expander("后置过滤因子空间 (POST_FILTER_SPACE)", expanded=False):
        config_postf = config_factors['post_filter']
        st.caption(
            f"为所有选中因子应用统一的参数范围和过滤规则。"
            f"config.py 中已有后置过滤因子: {', '.join(sorted(config_postf)) if config_postf else '（无）'}"
        )
        postf_factors = st.multiselect(
            "因子名称",
            options=all_factors,
            default=[],
            key='tool4_postf_factors',
        )
        if postf_factors:
            overlap_postf = [f for f in postf_factors if f in config_postf]
            if overlap_postf:
                st.info(f"📋 与 config.py 重叠的因子: {', '.join(overlap_postf)}（将覆盖 config 配置）")
            else:
                st.caption("☑️ 选中因子均不在 config.py 中（将与 config 因子合并搜索）")
        col1, col2, col3 = st.columns(3)
        with col1:
            postf_start = st.number_input("param start", value=10, step=1, key='tool4_postf_start')
        with col2:
            postf_stop = st.number_input("param stop", value=30, step=1, key='tool4_postf_stop')
        with col3:
            postf_step = st.number_input("param step", value=10, min_value=1, step=1, key='tool4_postf_step')
        postf_rules = st.text_input(
            "过滤规则（逗号分隔，如 pct:<50, pct:<70, val:>0）",
            value="pct:<50, pct:<70, pct:<80",
            key='tool4_postf_rules',
        )

    st.subheader("🔄 断点续传")
    resume_mode = st.radio(
        "运行模式",
        options=["resume", "restart"],
        index=0,
        format_func=lambda x: "继续优化（保留历史数据）" if x == "resume" else "删除历史，从头重新优化",
        help="resume=在已有 study 基础上继续；restart=删除 bayesian_study.db 全新运行",
        key='tool4_resume_mode',
    )

    if st.button("🚀 运行贝叶斯优化", type="primary", key="run_tool4"):
        results_dir = str(PROJECT_ROOT / 'data' / 'tool4结果' / output_name)
        os.makedirs(results_dir, exist_ok=True)

        search_space = {}
        if hp_enable:
            search_space['holding_period'] = _build_int_space(True, hp_low, hp_high, hp_step)
        else:
            search_space['holding_period'] = _build_int_space(False, hp_low, hp_high, hp_step)

        if mhc_enable:
            search_space['max_holding_count'] = _build_int_space(True, mhc_low, mhc_high, mhc_step)
        else:
            search_space['max_holding_count'] = _build_int_space(False, mhc_low, mhc_high, mhc_step)

        if off_enable:
            search_space['offset'] = _build_int_space(True, off_low, off_high, off_step)
        else:
            search_space['offset'] = _build_int_space(False, off_low, off_high, off_step)

        rf_choices = []
        if rf_enable:
            if rf_true:
                rf_choices.append(True)
            if rf_false:
                rf_choices.append(False)
        if not rf_choices:
            rf_choices = [True, False]
        search_space['reallocate_funds'] = _build_categorical_space(rf_enable, rf_choices)

        kho_choices = []
        if kho_enable:
            if kho_true:
                kho_choices.append(True)
            if kho_false:
                kho_choices.append(False)
        if not kho_choices:
            kho_choices = [True, False]
        search_space['keep_holding_on_empty'] = _build_categorical_space(kho_enable, kho_choices)

        sf_space = _build_factor_space(sf_factors, sf_start, sf_stop, sf_step) if sf_factors else {}
        pf_space = _build_factor_space(pf_factors, pf_start, pf_stop, pf_step, pf_rules) if pf_factors else {}
        postf_space = _build_factor_space(postf_factors, postf_start, postf_stop, postf_step, postf_rules) if postf_factors else {}

        combo_min_val = int(combo_min)
        combo_max_val = int(combo_max)
        if combo_max_val < combo_min_val:
            combo_max_val = combo_min_val

        tool4.OUTPUT_DIR = results_dir
        tool4.N_TRIALS = int(n_trials)
        tool4.N_JOBS = int(n_jobs)
        tool4.SEARCH_SPACE = search_space
        tool4.SCREENING_FACTOR_SPACE = sf_space
        tool4.PRE_FILTER_SPACE = pf_space
        tool4.POST_FILTER_SPACE = postf_space
        tool4.SF_COMBINATION_COUNT_RANGE = (combo_min_val, combo_max_val)
        tool4._SF_COMBINATIONS = None

        # 标记 UI 模式，避免 _prompt_resume 调用 input() 导致 EOFError
        os.environ['TOOL_UI_MODE'] = '1'
        if resume_mode == 'restart':
            os.environ['BAYESIAN_FORCE_RESTART'] = '1'
        else:
            os.environ.pop('BAYESIAN_FORCE_RESTART', None)

        thread, log_capture, pause_event, stop_event = ui_common.run_tool_with_control(
            target_func=tool4.main,
            logger_names=['fund_rotation.bayesian'],
            tool_name="Tool4 贝叶斯优化",
            results_dir=results_dir,
        )
        # 保存控制事件到 session_state，供按钮使用
        st.session_state['tool4_stop_event'] = stop_event
        st.session_state['tool4_pause_event'] = pause_event
        # 传递给 tool4 模块
        tool4.set_control_events(stop_event=stop_event, pause_event=pause_event)
        st.rerun()


if __name__ == '__main__':
    main()
