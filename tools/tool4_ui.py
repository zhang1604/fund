# -*- coding: utf-8 -*-
"""Tool4 贝叶斯优化参数搜索 Streamlit UI

启动方式：
    cd d:\\TraeCode\\基金轮动\\fund-rotation
    streamlit run tools/tool4_ui.py --server.port 8504
"""

import os
import sys
import time as time_module
import threading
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


def _build_factor_space(factor_names, start, stop, step, rule_choices=None, ascending_choices=None, weight_range=None, keep_condition_choices=None):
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
            if keep_condition_choices is not None:
                space[name]['keep_condition_choices'] = keep_condition_choices
        else:
            space[name] = {
                'enable': True,
                'param_range': (int(start), int(stop), int(step)),
            }
            if ascending_choices is not None:
                space[name]['ascending_choices'] = ascending_choices
            if weight_range is not None:
                space[name]['weight_range'] = weight_range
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
                # C11 修复: 使用 force_unlock 替代直接 clear_run_state
                # 原 bug: stop_event.set() 后立即 clear_run_state()，未 thread.join，
                # 旧线程仍在持有 _tool_lock 并可能写入 HDF/CSV，新线程启动后 _tool_lock.acquire() 永久卡死
                def _stop_tool4():
                    if stop_event is not None:
                        stop_event.set()
                    if pause_event is not None:
                        pause_event.set()  # 唤醒可能暂停的线程
                ui_common.force_unlock(stop_func=_stop_tool4)
                st.rerun()
        with col3:
            if st.button("🔄 重新开始", key="restart_tool4"):
                # C11 修复: 同上，使用 force_unlock 确保 thread.join
                def _stop_tool4_restart():
                    if stop_event is not None:
                        stop_event.set()
                    if pause_event is not None:
                        pause_event.set()
                ui_common.force_unlock(stop_func=_stop_tool4_restart)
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
            # 修复 H-6/H-11: 使用原子化 force_unlock 替代内联 TOCTOU 竞争逻辑
            def _stop_tool4():
                _evt = threading.Event()
                _evt.set()
                tool4.set_control_events(stop_event=_evt)
            ui_common.force_unlock(stop_func=_stop_tool4)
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

    # 检测历史 checkpoint 中的运行参数配置（必须在所有引用 saved_config/reuse_config 的控件之前）
    results_dir = str(PROJECT_ROOT / 'data' / 'tool4结果' / output_name)
    ckpt_path = os.path.join(results_dir, "checkpoint", "tool4_checkpoint.json")
    saved_config = None
    if os.path.exists(ckpt_path):
        try:
            from tools.checkpoint_manager import CheckpointManager
            ckpt = CheckpointManager(ckpt_path)
            if ckpt.has_run_config():
                saved_config = ckpt.get_run_config()
        except Exception as e:
            # checkpoint 损坏或格式不兼容时回退到默认配置
            import logging
            logging.getLogger('fund_rotation').warning(f"加载历史运行参数失败，使用默认配置: {e}")

    # 如果存在历史参数，询问是否复用
    reuse_config = False
    if saved_config:
        st.markdown("---")
        st.info(
            f"🔄 检测到历史运行参数（{saved_config.get('mode', '未知')}模式），是否复用？"
        )
        with st.expander("查看历史参数", expanded=False):
            st.json(saved_config)
        reuse_config = st.checkbox(
            "复用历史参数",
            value=True,
            help="勾选后将使用上次保存的参数配置，不再询问",
            key='tool4_reuse_config',
        )

    # 当 reuse_config 状态变化时，清除所有 tool4 widget 的 session_state，
    # 避免 Streamlit "widget created with default but also set via Session State" 冲突
    _reuse_state_key = '_tool4_reuse_config_prev'
    _prev_reuse = st.session_state.get(_reuse_state_key, None)
    if _prev_reuse is not None and _prev_reuse != reuse_config:
        # 清除所有 tool4_ 前缀的 session_state key（除了控制类 key）
        _keep_keys = {'tool4_reuse_config', '_tool4_reuse_config_prev',
                      'tool4_output_name', 'tool4_stop_event', 'tool4_pause_event'}
        _to_delete = [k for k in list(st.session_state.keys())
                      if k.startswith('tool4_') and k not in _keep_keys]
        for k in _to_delete:
            del st.session_state[k]
        st.session_state[_reuse_state_key] = reuse_config
        st.rerun()
    st.session_state[_reuse_state_key] = reuse_config

    with col_b:
        n_trials_default = saved_config.get('n_trials', 5) if (reuse_config and saved_config) else 5
        n_trials = st.number_input(
            "迭代次数 N_TRIALS",
            value=n_trials_default, min_value=1, step=1,
            help="贝叶斯优化迭代次数，次数越多搜索越充分但耗时越长",
            key='tool4_n_trials',
        )
    with col_c:
        n_jobs_default = saved_config.get('n_jobs', 1) if (reuse_config and saved_config) else 1
        n_jobs = st.number_input(
            "并行数 N_JOBS",
            value=n_jobs_default, min_value=1, step=1,
            help="并行 trial 数量。>1 可加速，但需注意 HDF 文件并发读取问题",
            key='tool4_n_jobs',
        )

    all_factors = ui_common.get_all_factor_names()
    config_factors = ui_common.get_config_factor_names()

    with st.expander("基础参数搜索空间 (SEARCH_SPACE)", expanded=True):
        st.caption("勾选启用的参数参与联合优化，未勾选的使用 config.py 默认值")

        # 从 saved_config 提取基础参数（如果存在）
        search_space = saved_config.get('search_space', {}) if (reuse_config and saved_config) else {}

        col1, col2, col3, col4 = st.columns([1, 1, 1, 1])
        with col1:
            hp_space = search_space.get('holding_period', {})
            hp_enable = st.checkbox("holding_period", value=hp_space.get('enable', True), key='tool4_hp_enable')
        with col2:
            hp_low = st.number_input("low", value=hp_space.get('low', 10), step=1, key='tool4_hp_low', disabled=not hp_enable)
        with col3:
            hp_high = st.number_input("high", value=hp_space.get('high', 31), step=1, key='tool4_hp_high', disabled=not hp_enable)
        with col4:
            hp_step = st.number_input("step", value=hp_space.get('step', 1), min_value=1, step=1, key='tool4_hp_step', disabled=not hp_enable)

        col1, col2, col3, col4 = st.columns([1, 1, 1, 1])
        with col1:
            mhc_space = search_space.get('max_holding_count', {})
            mhc_enable = st.checkbox("max_holding_count", value=mhc_space.get('enable', True), key='tool4_mhc_enable')
        with col2:
            mhc_low = st.number_input("low", value=mhc_space.get('low', 2), step=1, key='tool4_mhc_low', disabled=not mhc_enable)
        with col3:
            mhc_high = st.number_input("high", value=mhc_space.get('high', 5), step=1, key='tool4_mhc_high', disabled=not mhc_enable)
        with col4:
            mhc_step = st.number_input("step", value=mhc_space.get('step', 1), min_value=1, step=1, key='tool4_mhc_step', disabled=not mhc_enable)

        col1, col2, col3, col4 = st.columns([1, 1, 1, 1])
        with col1:
            off_space = search_space.get('offset', {})
            off_enable = st.checkbox("offset", value=off_space.get('enable', True), key='tool4_off_enable')
        with col2:
            off_low = st.number_input("low", value=off_space.get('low', 0), step=1, key='tool4_off_low', disabled=not off_enable)
        with col3:
            off_high = st.number_input("high", value=off_space.get('high', 30), step=1, key='tool4_off_high', disabled=not off_enable)
        with col4:
            off_step = st.number_input("step", value=off_space.get('step', 1), min_value=1, step=1, key='tool4_off_step', disabled=not off_enable)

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

    use_unified = st.checkbox(
        "启用统一因子池（三角色共用同一因子集合，避免重复计算）",
        value=False,
        help="开启后，筛选/前置过滤/后置过滤三角色从同一因子集合中选取，同一因子参数只计算一次。"
             "关闭时使用下方三个独立空间配置。",
        key='tool4_use_unified',
    )

    if use_unified:
        with st.expander("统一因子池 (UNIFIED_FACTOR_SPACE)", expanded=True):
            st.caption(
                "三角色（筛选/前置过滤/后置过滤）从同一因子集合中选取，"
                "同一 (因子名, 参数) 只计算一次。config.py 中已有的因子会被对应角色覆盖。"
            )
            # 从 saved_config 提取统一模式参数（如果存在）
            uni_space = saved_config.get('unified_factor_space', {}) if (reuse_config and saved_config) else {}
            uni_sf_enabled_default = saved_config.get('unified_sf_enabled', []) if (reuse_config and saved_config) else []
            uni_pf_enabled_default = saved_config.get('unified_pf_enabled', []) if (reuse_config and saved_config) else []
            uni_postf_enabled_default = saved_config.get('unified_postf_enabled', []) if (reuse_config and saved_config) else []

            # 统一因子空间默认值
            default_unified_factors = list(uni_space.keys()) if uni_space else [n for n in ['MaxDrawdown', 'NATR_Pct'] if n in all_factors]
            unified_factors = ui_common.render_factor_selector(
                "因子池（统一参数范围）",
                all_factors,
                default=default_unified_factors,
                key='tool4_unified_factors',
            )

            # 参数范围默认值
            first_factor = list(uni_space.keys())[0] if uni_space else None
            default_range = uni_space.get(first_factor, (10, 40, 5)) if first_factor else (10, 40, 5)
            col1, col2, col3 = st.columns(3)
            with col1:
                uni_start = st.number_input("param start", value=default_range[0], step=1, key='tool4_uni_start')
            with col2:
                uni_stop = st.number_input("param stop", value=default_range[1], step=1, key='tool4_uni_stop')
            with col3:
                uni_step = st.number_input("param step", value=default_range[2], min_value=1, step=1, key='tool4_uni_step')

            st.markdown("**三角色空间开关**（不启用的角色采用 config 配置，不参与搜索）")
            col1, col2, col3 = st.columns(3)
            with col1:
                uni_sf_enable = st.checkbox(
                    "筛选角色启用搜索", value=saved_config.get('unified_sf_enable', True) if (reuse_config and saved_config) else True,
                    help="关闭后筛选角色完全采用 config.py 的 screening_factors 配置",
                    key='tool4_uni_sf_enable',
                )
            with col2:
                uni_pf_enable = st.checkbox(
                    "前置过滤角色启用搜索", value=saved_config.get('unified_pf_enable', False) if (reuse_config and saved_config) else False,
                    help="关闭后前置过滤角色完全采用 config.py 的 pre_filter_factors 配置",
                    key='tool4_uni_pf_enable',
                )
            with col3:
                uni_postf_enable = st.checkbox(
                    "后置过滤角色启用搜索", value=saved_config.get('unified_postf_enable', False) if (reuse_config and saved_config) else False,
                    help="关闭后后置过滤角色完全采用 config.py 的 post_filter_factors 配置",
                    key='tool4_uni_postf_enable',
                )

            st.markdown(
                "**三角色覆盖/合并模式**（默认取并集）\n\n"
                "⚠️ 注意：即使某角色未启用搜索（ENABLE=False），config.py 中该角色的因子"
                "仍会完整保留并参与回测。取并集（overlap）仅在启用搜索时才额外追加统一池因子。"
            )
            # 三角色模式默认索引：复用历史时取历史值，否则默认 overlap(index=1)
            _uni_sf_mode_val = saved_config.get('unified_sf_mode', 'overlap') if (reuse_config and saved_config) else 'overlap'
            _uni_pf_mode_val = saved_config.get('unified_pf_mode', 'overlap') if (reuse_config and saved_config) else 'overlap'
            _uni_postf_mode_val = saved_config.get('unified_postf_mode', 'overlap') if (reuse_config and saved_config) else 'overlap'

            col1, col2, col3 = st.columns(3)
            with col1:
                uni_sf_mode_idx = 1 if _uni_sf_mode_val == 'overlap' else 0
                uni_sf_mode = st.radio(
                    "筛选角色模式",
                    options=['replace', 'overlap'],
                    index=uni_sf_mode_idx,
                    help="replace=覆盖 config 同名因子；overlap=与 config 取并集（保留 config 全部因子 + 追加统一池因子）",
                    key='tool4_uni_sf_mode',
                )
            with col2:
                uni_pf_mode_idx = 1 if _uni_pf_mode_val == 'overlap' else 0
                uni_pf_mode = st.radio(
                    "前置过滤角色模式",
                    options=['replace', 'overlap'],
                    index=uni_pf_mode_idx,
                    help="replace=覆盖 config 同名因子；overlap=与 config 取并集",
                    key='tool4_uni_pf_mode',
                )
            with col3:
                uni_postf_mode_idx = 1 if _uni_postf_mode_val == 'overlap' else 0
                uni_postf_mode = st.radio(
                    "后置过滤角色模式",
                    options=['replace', 'overlap'],
                    index=uni_postf_mode_idx,
                    help="replace=覆盖 config 同名因子；overlap=与 config 取并集",
                    key='tool4_uni_postf_mode',
                )

            st.markdown("**三角色启用因子列表**（同一因子可同时出现在多个角色中）")
            col1, col2, col3 = st.columns(3)
            with col1:
                # 复用历史参数时使用 saved_config 的值，否则用默认逻辑
                sf_default = uni_sf_enabled_default if (reuse_config and saved_config) else (unified_factors[:2] if len(unified_factors) >= 2 else unified_factors)
                uni_sf_enabled = st.multiselect(
                    "筛选角色启用", options=unified_factors,
                    default=sf_default,
                    disabled=not uni_sf_enable,
                    key='tool4_uni_sf',
                )
            with col2:
                pf_default = uni_pf_enabled_default if (reuse_config and saved_config) else []
                uni_pf_enabled = st.multiselect(
                    "前置过滤角色启用", options=unified_factors, default=pf_default,
                    disabled=not uni_pf_enable,
                    key='tool4_uni_pf',
                )
            with col3:
                postf_default = uni_postf_enabled_default if (reuse_config and saved_config) else []
                uni_postf_enabled = st.multiselect(
                    "后置过滤角色启用", options=unified_factors, default=postf_default,
                    disabled=not uni_postf_enable,
                    key='tool4_uni_postf',
                )

            # 从 saved_config 提取筛选角色参数（如果存在）
            sf_asc_choices = saved_config.get('unified_sf_ascending_choices', [False, True]) if (reuse_config and saved_config) else [False, True]
            sf_weight_range = saved_config.get('unified_sf_weight_range', (0.1, 1.0, 0.1)) if (reuse_config and saved_config) else (0.1, 1.0, 0.1)

            st.markdown("**筛选角色参数**（排序方向、权重范围）")
            col1, col2, col3, col4 = st.columns(4)
            with col1:
                uni_sf_asc_false = st.checkbox("降序 (False)", value=(False in sf_asc_choices), key='tool4_uni_sf_asc_false')
            with col2:
                uni_sf_asc_true = st.checkbox("升序 (True)", value=(True in sf_asc_choices), key='tool4_uni_sf_asc_true')
            with col3:
                uni_sf_weight_min = st.number_input(
                    "权重最小", value=sf_weight_range[0], min_value=0.0, max_value=1.0, step=0.1,
                    key='tool4_uni_sf_wmin',
                )
            with col4:
                uni_sf_weight_max = st.number_input(
                    "权重最大", value=sf_weight_range[1], min_value=0.0, max_value=1.0, step=0.1,
                    key='tool4_uni_sf_wmax',
                )

            # 从 saved_config 提取前置过滤规则（如果存在）
            pf_rule_list = saved_config.get('unified_pf_rule_choices', ['pct:<30', 'pct:<50', 'pct:<70', 'pct:<80']) if (reuse_config and saved_config) else ['pct:<30', 'pct:<50', 'pct:<70', 'pct:<80']
            pf_keep_choices = saved_config.get('unified_pf_keep_choices', [True, False]) if (reuse_config and saved_config) else [True, False]

            st.markdown("**前置过滤角色规则**（独立配置）")
            uni_pf_rules = st.text_input(
                "前置过滤规则（逗号分隔）",
                value=", ".join(pf_rule_list),
                key='tool4_uni_pf_rules',
            )
            col1, col2 = st.columns(2)
            with col1:
                uni_pf_keep_true = st.checkbox("保留满足 (True)", value=(True in pf_keep_choices), key='tool4_uni_pf_kt')
            with col2:
                uni_pf_keep_false = st.checkbox("删除满足 (False)", value=(False in pf_keep_choices), key='tool4_uni_pf_kf')

            # 从 saved_config 提取后置过滤规则（如果存在）
            postf_rule_list = saved_config.get('unified_postf_rule_choices', ['pct:<50', 'pct:<70', 'pct:<80']) if (reuse_config and saved_config) else ['pct:<50', 'pct:<70', 'pct:<80']
            postf_keep_choices = saved_config.get('unified_postf_keep_choices', [True, False]) if (reuse_config and saved_config) else [True, False]

            st.markdown("**后置过滤角色规则**（独立配置）")
            uni_postf_rules = st.text_input(
                "后置过滤规则（逗号分隔）",
                value=", ".join(postf_rule_list),
                key='tool4_uni_postf_rules',
            )
            col1, col2 = st.columns(2)
            with col1:
                uni_postf_keep_true = st.checkbox("保留满足 (True)", value=(True in postf_keep_choices), key='tool4_uni_postf_kt')
            with col2:
                uni_postf_keep_false = st.checkbox("删除满足 (False)", value=(False in postf_keep_choices), key='tool4_uni_postf_kf')

            # 从 saved_config 提取组合数范围（如果存在）
            sf_combo_range = saved_config.get('sf_combination_count_range', (2, 2)) if (reuse_config and saved_config) else (2, 2)
            pf_combo_range = saved_config.get('pf_combination_count_range', (1, 1)) if (reuse_config and saved_config) else (1, 1)
            postf_combo_range = saved_config.get('postf_combination_count_range', (1, 1)) if (reuse_config and saved_config) else (1, 1)

            st.markdown("**三角色组合数范围**（控制各角色实际采样的因子数量）")
            st.caption("组合数范围 (min, max) 决定每个 trial 采样多少个因子。例如 (2,2)=双因子组合，(1,1)=单因子。")
            col1, col2, col3 = st.columns(3)
            with col1:
                sf_combo_min = st.number_input(
                    "筛选组合数最小", value=sf_combo_range[0], min_value=1, step=1,
                    disabled=not uni_sf_enable,
                    key='tool4_sf_combo_min',
                )
                sf_combo_max = st.number_input(
                    "筛选组合数最大", value=sf_combo_range[1], min_value=1, step=1,
                    disabled=not uni_sf_enable,
                    key='tool4_sf_combo_max',
                )
            with col2:
                pf_combo_min = st.number_input(
                    "前置过滤组合数最小", value=pf_combo_range[0], min_value=1, step=1,
                    disabled=not uni_pf_enable,
                    key='tool4_pf_combo_min',
                )
                pf_combo_max = st.number_input(
                    "前置过滤组合数最大", value=pf_combo_range[1], min_value=1, step=1,
                    disabled=not uni_pf_enable,
                    key='tool4_pf_combo_max',
                )
            with col3:
                postf_combo_min = st.number_input(
                    "后置过滤组合数最小", value=postf_combo_range[0], min_value=1, step=1,
                    disabled=not uni_postf_enable,
                    key='tool4_postf_combo_min',
                )
                postf_combo_max = st.number_input(
                    "后置过滤组合数最大", value=postf_combo_range[1], min_value=1, step=1,
                    disabled=not uni_postf_enable,
                    key='tool4_postf_combo_max',
                )
            # 保留旧变量名兼容性（旧模式下使用）
            combo_min = sf_combo_min
            combo_max = sf_combo_max
    else:
        with st.expander("筛选因子空间 (SCREENING_FACTOR_SPACE)", expanded=False):
            config_sf = config_factors['screening']
            st.caption(
                f"为所有选中因子应用统一的参数范围 (start, stop, step)。"
                f"config.py 中已有筛选因子: {', '.join(sorted(config_sf)) if config_sf else '（无）'}"
            )

            # 从 saved_config 提取旧模式参数（如果存在）
            sf_space = saved_config.get('screening_factor_space', {}) if (reuse_config and saved_config) else {}
            default_sf_factors = list(sf_space.keys()) if sf_space else [n for n in ['Alpha_001', 'Alpha_002', 'Alpha_003', 'Alpha_004'] if n in all_factors]

            sf_factors = ui_common.render_factor_selector(
                "因子名称",
                all_factors,
                default=default_sf_factors,
                key='tool4_sf_factors',
            )
            if sf_factors:
                overlap_sf = [f for f in sf_factors if f in config_sf]
                if overlap_sf:
                    st.info(f"📋 与 config.py 重叠的因子: {', '.join(overlap_sf)}（按当前模式处理：replace=覆盖，overlap=并集）")
                else:
                    st.caption("☑️ 选中因子均不在 config.py 中（将与 config 因子合并搜索）")

            # 参数范围默认值
            first_sf_factor = list(sf_space.keys())[0] if sf_space else None
            sf_default_range = sf_space.get(first_sf_factor, {}).get('param_range', (10, 61, 10)) if first_sf_factor else (10, 61, 10)

            col1, col2, col3 = st.columns(3)
            with col1:
                sf_start = st.number_input("param start", value=sf_default_range[0], step=1, key='tool4_sf_start')
            with col2:
                sf_stop = st.number_input("param stop", value=sf_default_range[1], step=1, key='tool4_sf_stop')
            with col3:
                sf_step = st.number_input("param step", value=sf_default_range[2], min_value=1, step=1, key='tool4_sf_step')

            col1, col2, col3 = st.columns(3)
            with col1:
                sf_asc_false = st.checkbox(
                    "降序 (False)", value=True,
                    help="值越大越好，如收益率因子",
                    key='tool4_sf_asc_false',
                )
            with col2:
                sf_asc_true = st.checkbox(
                    "升序 (True)", value=True,
                    help="值越小越好，如回撤因子",
                    key='tool4_sf_asc_true',
                )
            with col3:
                st.caption("排序方向：选择让贝叶斯优化尝试哪些排序方式")

            col1, col2, col3 = st.columns(3)
            with col1:
                sf_weight_min = st.number_input(
                    "权重最小值", value=0.1, min_value=0.0, max_value=1.0, step=0.1,
                    key='tool4_sf_weight_min',
                )
            with col2:
                sf_weight_max = st.number_input(
                    "权重最大值", value=1.0, min_value=0.0, max_value=1.0, step=0.1,
                    key='tool4_sf_weight_max',
                )
            with col3:
                st.caption("权重范围：因子权重的搜索范围")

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
            pf_factors = ui_common.render_factor_selector(
                "因子名称",
                all_factors,
                default=[n for n in ['MaxDrawdown'] if n in all_factors],
                key='tool4_pf_factors',
            )
            if pf_factors:
                overlap_pf = [f for f in pf_factors if f in config_pf]
                if overlap_pf:
                    st.info(f"📋 与 config.py 重叠的因子: {', '.join(overlap_pf)}（按当前模式处理：replace=覆盖，overlap=并集）")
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
                value="pct:<20, pct:<30, pct:<40,pct:<50, pct:<60, pct:<70, pct:<80",
                key='tool4_pf_rules',
            )

            col1, col2 = st.columns(2)
            with col1:
                pf_keep_true = st.checkbox(
                    "保留满足条件 (True)", value=True,
                    help="保留满足过滤规则的基金",
                    key='tool4_pf_keep_true',
                )
            with col2:
                pf_keep_false = st.checkbox(
                    "删除满足条件 (False)", value=True,
                    help="删除满足过滤规则的基金（保留不满足的）",
                    key='tool4_pf_keep_false',
                )

        with st.expander("后置过滤因子空间 (POST_FILTER_SPACE)", expanded=False):
            config_postf = config_factors['post_filter']
            st.caption(
                f"为所有选中因子应用统一的参数范围和过滤规则。"
                f"config.py 中已有后置过滤因子: {', '.join(sorted(config_postf)) if config_postf else '（无）'}"
            )
            postf_factors = ui_common.render_factor_selector(
                "因子名称",
                all_factors,
                default=[],
                key='tool4_postf_factors',
            )
            if postf_factors:
                overlap_postf = [f for f in postf_factors if f in config_postf]
                if overlap_postf:
                    st.info(f"📋 与 config.py 重叠的因子: {', '.join(overlap_postf)}（按当前模式处理：replace=覆盖，overlap=并集）")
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
                value="pct:<20, pct:<30, pct:<40,pct:<50, pct:<60, pct:<70, pct:<80",
                key='tool4_postf_rules',
            )

            col1, col2 = st.columns(2)
            with col1:
                postf_keep_true = st.checkbox(
                    "保留满足条件 (True)", value=True,
                    help="保留满足过滤规则的基金",
                    key='tool4_postf_keep_true',
                )
            with col2:
                postf_keep_false = st.checkbox(
                    "删除满足条件 (False)", value=True,
                    help="删除满足过滤规则的基金（保留不满足的）",
                    key='tool4_postf_keep_false',
                )

    st.subheader("🔄 断点续传")

    # === 启动前扫描候选 study（新增）===
    # 让用户在点击"运行"前就能看到历史缓存，并主动选择使用哪一个。
    # 把候选写进 session_state，运行按钮读取后通过 TOOL4_RESUME_CHOICE env 传给 tool4。
    results_dir = str(PROJECT_ROOT / 'data' / 'tool4结果' / output_name)
    os.makedirs(results_dir, exist_ok=True)

    # 仅在 results_dir 变化或 widget 交互后重新扫描（避免每次 rerun 都重扫）
    scan_key = f'tool4_scan_{output_name}'
    if scan_key not in st.session_state:
        # m27 修复: _scan_resume_candidates 已接收 results_dir 参数，
        # 无需临时切换全局 OUTPUT_DIR（原代码为 dead code，且非线程安全）
        st.session_state[scan_key] = tool4._scan_resume_candidates(results_dir)

    candidates = st.session_state[scan_key]
    resume_choice = 'new'  # 默认值

    if candidates:
        st.caption(
            f"检测到 {len(candidates)} 个历史断点续传 study（按修改时间倒序）："
        )
        # 构建选项：[("new", "不使用历史缓存，从头开始")] + candidates
        choice_options = [('new', '不使用历史缓存，从头开始')]
        for c in candidates:
            best_str = f"{c['best_value']:.4f}" if c['best_value'] is not None else "N/A"
            label = (f"📁 {os.path.basename(c['db_path'])} | "
                     f"已完成={c['completed']}, 失败={c['failed']}, "
                     f"最优={best_str}, "
                     f"修改={c['mtime_str']}")
            choice_options.append((c['db_path'], label))

        default_idx = 0  # 默认选"不使用历史"
        # 如果 session_state 已有选择，保持它
        choice_state_key = f'tool4_resume_choice_{output_name}'
        if choice_state_key in st.session_state:
            prev = st.session_state[choice_state_key]
            for i, (k, _) in enumerate(choice_options):
                if k == prev:
                    default_idx = i
                    break

        selected = st.radio(
            "选择断点续传策略",
            options=choice_options,
            index=default_idx,
            format_func=lambda x: x[1],
            key=choice_state_key,
            help="选择'不使用历史缓存'将创建新 study；选择一个历史 study 将从其 trials 继续追加",
        )
        resume_choice = selected[0]
    else:
        st.caption("未发现历史断点续传文件，将创建新 study")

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

        # 旧模式组合数范围（使用 combo_min/combo_max 变量）
        combo_min_val = int(combo_min)
        combo_max_val = int(combo_max)
        if combo_max_val < combo_min_val:
            combo_max_val = combo_min_val

        tool4.OUTPUT_DIR = results_dir
        tool4.N_TRIALS = int(n_trials)
        tool4.N_JOBS = int(n_jobs)
        tool4.SEARCH_SPACE = search_space

        if use_unified:
            # === 统一因子池模式 ===
            # 三角色组合数范围设置
            sf_combo_min_val = int(sf_combo_min)
            sf_combo_max_val = int(sf_combo_max)
            if sf_combo_max_val < sf_combo_min_val:
                sf_combo_max_val = sf_combo_min_val
            pf_combo_min_val = int(pf_combo_min)
            pf_combo_max_val = int(pf_combo_max)
            if pf_combo_max_val < pf_combo_min_val:
                pf_combo_max_val = pf_combo_min_val
            postf_combo_min_val = int(postf_combo_min)
            postf_combo_max_val = int(postf_combo_max)
            if postf_combo_max_val < postf_combo_min_val:
                postf_combo_max_val = postf_combo_min_val

            tool4.SF_COMBINATION_COUNT_RANGE = (sf_combo_min_val, sf_combo_max_val)
            tool4.PF_COMBINATION_COUNT_RANGE = (pf_combo_min_val, pf_combo_max_val)
            tool4.POSTF_COMBINATION_COUNT_RANGE = (postf_combo_min_val, postf_combo_max_val)
            # 构建统一池 dict {因子名: (low, high, step)}
            unified_space = {}
            if unified_factors:
                for name in unified_factors:
                    unified_space[name] = (int(uni_start), int(uni_stop), int(uni_step))

            # 筛选角色排序方向
            uni_sf_asc_choices = []
            if uni_sf_asc_false:
                uni_sf_asc_choices.append(False)
            if uni_sf_asc_true:
                uni_sf_asc_choices.append(True)
            if not uni_sf_asc_choices:
                uni_sf_asc_choices = [False, True]

            # 筛选角色权重范围
            uni_sf_wmin = float(uni_sf_weight_min)
            uni_sf_wmax = float(uni_sf_weight_max)
            if uni_sf_wmax < uni_sf_wmin:
                uni_sf_wmax = uni_sf_wmin
            uni_sf_weight_range = (uni_sf_wmin, uni_sf_wmax, 0.1)

            # 前置过滤角色 keep 选项
            uni_pf_keep_choices = []
            if uni_pf_keep_true:
                uni_pf_keep_choices.append(True)
            if uni_pf_keep_false:
                uni_pf_keep_choices.append(False)
            if not uni_pf_keep_choices:
                uni_pf_keep_choices = [True, False]

            # 后置过滤角色 keep 选项
            uni_postf_keep_choices = []
            if uni_postf_keep_true:
                uni_postf_keep_choices.append(True)
            if uni_postf_keep_false:
                uni_postf_keep_choices.append(False)
            if not uni_postf_keep_choices:
                uni_postf_keep_choices = [True, False]

            # 解析过滤规则字符串
            uni_pf_rule_list = [x.strip() for x in uni_pf_rules.split(',') if x.strip()]
            uni_postf_rule_list = [x.strip() for x in uni_postf_rules.split(',') if x.strip()]
            if not uni_pf_rule_list:
                uni_pf_rule_list = ['pct:<50']
            if not uni_postf_rule_list:
                uni_postf_rule_list = ['pct:<50']

            tool4.USE_UNIFIED_FACTOR_SPACE = True
            tool4.UNIFIED_FACTOR_SPACE = unified_space
            tool4.UNIFIED_SF_ENABLED = list(uni_sf_enabled)
            tool4.UNIFIED_PF_ENABLED = list(uni_pf_enabled)
            tool4.UNIFIED_POSTF_ENABLED = list(uni_postf_enabled)
            tool4.UNIFIED_SF_ENABLE = bool(uni_sf_enable)
            tool4.UNIFIED_PF_ENABLE = bool(uni_pf_enable)
            tool4.UNIFIED_POSTF_ENABLE = bool(uni_postf_enable)
            tool4.UNIFIED_SF_MODE = uni_sf_mode
            tool4.UNIFIED_PF_MODE = uni_pf_mode
            tool4.UNIFIED_POSTF_MODE = uni_postf_mode
            tool4.UNIFIED_SF_ASCENDING_CHOICES = uni_sf_asc_choices
            tool4.UNIFIED_SF_WEIGHT_RANGE = uni_sf_weight_range
            tool4.UNIFIED_PF_RULE_CHOICES = uni_pf_rule_list
            tool4.UNIFIED_PF_KEEP_CHOICES = uni_pf_keep_choices
            tool4.UNIFIED_POSTF_RULE_CHOICES = uni_postf_rule_list
            tool4.UNIFIED_POSTF_KEEP_CHOICES = uni_postf_keep_choices
            # 清空所有组合缓存，避免模式切换时残留
            tool4._UNIFIED_SF_COMBINATIONS = None
            tool4._UNIFIED_PF_COMBINATIONS = None
            tool4._UNIFIED_POSTF_COMBINATIONS = None
            tool4._SF_COMBINATIONS = None
        else:
            # === 旧模式（三独立空间） ===
            tool4.USE_UNIFIED_FACTOR_SPACE = False
            # 旧模式只有筛选因子有组合数限制
            tool4.SF_COMBINATION_COUNT_RANGE = (combo_min_val, combo_max_val)

            sf_asc_choices = []
            if sf_asc_false:
                sf_asc_choices.append(False)
            if sf_asc_true:
                sf_asc_choices.append(True)
            if not sf_asc_choices:
                sf_asc_choices = [False, True]

            sf_weight_min_val = float(sf_weight_min)
            sf_weight_max_val = float(sf_weight_max)
            if sf_weight_max_val < sf_weight_min_val:
                sf_weight_max_val = sf_weight_min_val
            sf_weight_range = (sf_weight_min_val, sf_weight_max_val, 0.1)

            pf_keep_choices = []
            if pf_keep_true:
                pf_keep_choices.append(True)
            if pf_keep_false:
                pf_keep_choices.append(False)
            if not pf_keep_choices:
                pf_keep_choices = [True, False]

            postf_keep_choices = []
            if postf_keep_true:
                postf_keep_choices.append(True)
            if postf_keep_false:
                postf_keep_choices.append(False)
            if not postf_keep_choices:
                postf_keep_choices = [True, False]

            sf_space = _build_factor_space(
                sf_factors, sf_start, sf_stop, sf_step,
                ascending_choices=sf_asc_choices,
                weight_range=sf_weight_range,
            ) if sf_factors else {}
            pf_space = _build_factor_space(
                pf_factors, pf_start, pf_stop, pf_step, pf_rules,
                keep_condition_choices=pf_keep_choices,
            ) if pf_factors else {}
            postf_space = _build_factor_space(
                postf_factors, postf_start, postf_stop, postf_step, postf_rules,
                keep_condition_choices=postf_keep_choices,
            ) if postf_factors else {}

            tool4.SCREENING_FACTOR_SPACE = sf_space
            tool4.PRE_FILTER_SPACE = pf_space
            tool4.POST_FILTER_SPACE = postf_space
            # 清空所有组合缓存，避免模式切换时残留
            tool4._SF_COMBINATIONS = None
            tool4._UNIFIED_SF_COMBINATIONS = None
            tool4._UNIFIED_PF_COMBINATIONS = None
            tool4._UNIFIED_POSTF_COMBINATIONS = None

        # 标记 UI 模式，避免 _prompt_resume 调用 input() 导致 EOFError
        os.environ['TOOL_UI_MODE'] = '1'
        # 写入启动前扫描的断点续传选择（'new' / 完整 db_path）
        os.environ['TOOL4_RESUME_CHOICE'] = str(resume_choice)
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
