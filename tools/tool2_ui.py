# -*- coding: utf-8 -*-
"""Tool2 因子参数搜索 Streamlit UI"""

import sys
import os
import logging
import subprocess
import time as time_module
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

import matplotlib
matplotlib.use('Agg')

import streamlit as st

from tools import ui_common

# 修复 B4-4: 添加模块 logger，替代静默 except Exception: pass
# 修复 B5-8: 添加 handler 守卫，防止 Streamlit rerun 时重复添加 handler
_logger = logging.getLogger('tool2_ui')
if not _logger.handlers:
    _handler = logging.StreamHandler()
    _handler.setFormatter(logging.Formatter('[%(levelname)s] %(message)s'))
    _logger.addHandler(_handler)
_logger.setLevel(logging.INFO)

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
                        # M2-5 修复: join 超时后检查线程是否仍存活
                        # 原 bug: 仅 join(timeout=10) 不检查结果，僵尸线程无告警
                        if process.is_alive():
                            _logger.warning("停止按钮按下后线程 10 秒内未退出，可能存在僵尸线程")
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
                        # M2-5 修复: join 超时后检查线程是否仍存活
                        if process.is_alive():
                            _logger.warning("重新开始按钮按下后线程 10 秒内未退出，可能存在僵尸线程")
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
                except Exception as e:
                    # 修复 B4-4 + M2-4: 提升至 warning（生产可见），便于发现权限/占用问题
                    _logger.warning(f"清理 progress_file 失败: {e}")
            if stop_file and os.path.exists(stop_file):
                try:
                    os.remove(stop_file)
                except Exception as e:
                    # 修复 B4-4 + M2-4: 提升至 warning（生产可见），便于发现权限/占用问题
                    _logger.warning(f"清理 stop_file 失败: {e}")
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

        # 断点续传开关（默认开启，推荐保持）
        with st.expander("⏯️ 断点续传（推荐开启）", expanded=False):
            enable_checkpoint = st.checkbox(
                "启用断点续传",
                value=True,
                help="勾选后，已评估的参数组合会自动保存到 checkpoint.json。"
                     "再次运行时将自动跳过已完成的评估，从中断处继续。"
                     "修改因子列表/类型/规则后会自动重置 checkpoint。",
                key='tool2_enable_checkpoint',
            )
            ckpt_dir = st.text_input(
                "Checkpoint 目录（留空 = 默认）",
                value="",
                help="留空则保存到 <输出目录>/checkpoint/。指定后会保存到该路径。",
                key='tool2_ckpt_dir',
            )
            if enable_checkpoint:
                st.caption("💡 关闭后每次运行都会重新评估全部参数（不读取历史结果）")

        output_name = st.text_input(
            "输出目录名",
            value="ui_run",
            help="结果保存到 data/tool2结果/{此名称}/",
            key='tool2_output_name',
        )

        # 检测历史 checkpoint 中的运行参数配置
        results_dir = str(PROJECT_ROOT / 'data' / 'tool2结果' / output_name)
        ckpt_path = os.path.join(results_dir, "checkpoint", "tool2_checkpoint.json")
        saved_config = None
        if os.path.exists(ckpt_path):
            try:
                from tools.checkpoint_manager import CheckpointManager
                ckpt = CheckpointManager(ckpt_path)
                if ckpt.has_run_config():
                    saved_config = ckpt.get_run_config()
            except Exception as e:
                # 修复 B4-4: 记录 checkpoint 加载失败日志
                _logger.warning(f"加载历史 checkpoint 失败: {e}")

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
                key='tool2_reuse_config',
            )

        # 当 reuse_config 状态变化时，清除所有 tool2 widget 的 session_state，
        # 避免 Streamlit "widget created with default but also set via Session State" 冲突
        _reuse_state_key = '_tool2_reuse_config_prev'
        _prev_reuse = st.session_state.get(_reuse_state_key, None)
        if _prev_reuse is not None and _prev_reuse != reuse_config:
            _keep_keys = {'tool2_reuse_config', '_tool2_reuse_config_prev',
                          'tool2_output_name', 'tool2_stop_event', 'tool2_pause_event'}
            _to_delete = [k for k in list(st.session_state.keys())
                          if k.startswith('tool2_') and k not in _keep_keys]
            for k in _to_delete:
                del st.session_state[k]
            st.session_state[_reuse_state_key] = reuse_config
            st.rerun()
        st.session_state[_reuse_state_key] = reuse_config

        # 图表生成开关（默认关闭，减少磁盘 I/O 和运行时间）
        enable_chart = st.checkbox(
            "📊 生成图表",
            value=False,
            help="勾选后每个因子生成参数搜索结果柱状图。关闭可加快运行速度。",
            key='tool2_enable_chart',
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

            # 复用历史参数时使用 saved_config 的值
            default_filter_factors = saved_config.get('factor_names', ['MaxDrawdown']) if (reuse_config and saved_config and saved_config.get('mode') == 'filter') else ['MaxDrawdown']
            filter_factors = st.multiselect(
                "因子名称",
                options=all_factors,
                default=default_filter_factors,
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
                default_param_start = saved_config.get('param_start', 20) if (reuse_config and saved_config) else 20
                param_start = st.number_input("参数 start", value=default_param_start, step=1, key='tool2_fparam_start')
            with col2:
                default_param_stop = saved_config.get('param_stop', 250) if (reuse_config and saved_config) else 250
                param_stop = st.number_input("参数 stop", value=default_param_stop, step=1, key='tool2_fparam_stop')
            with col3:
                default_param_step = saved_config.get('param_step', 10) if (reuse_config and saved_config) else 10
                param_step = st.number_input("参数 step", value=default_param_step, step=1, key='tool2_fparam_step')

            st.markdown("##### 过滤规则")
            st.caption("选择预设规则，或在下方输入自定义规则（两者会合并）")

            default_filter_rules = saved_config.get('filter_rules', ['pct:<30']) if (reuse_config and saved_config) else ['pct:<30']
            filter_rules = st.multiselect(
                "预设规则",
                options=ui_common.PRESET_FILTER_RULES,
                default=default_filter_rules,
                key='tool2_filter_rules',
            )

            custom_rules = st.text_input(
                "自定义规则（逗号分隔，如 pct:<20, val:>0.5）",
                value="",
                key='tool2_custom_rules',
            )

            if custom_rules:
                st.info(f"自定义规则: {custom_rules}")

            default_keep_conditions = saved_config.get('keep_conditions', [False]) if (reuse_config and saved_config) else [False]
            keep_conditions = st.multiselect(
                "保留条件",
                options=[False, True],
                default=default_keep_conditions,
                format_func=lambda x: "False（淘汰）" if not x else "True（保留）",
                key='tool2_keep',
            )

            default_factor_types = saved_config.get('factor_types', ['pre_filter']) if (reuse_config and saved_config) else ['pre_filter']
            factor_types = st.multiselect(
                "因子类型",
                options=['pre_filter', 'post_filter'],
                default=default_factor_types,
                key='tool2_ftype',
            )
        else:
            st.markdown("#### 筛选因子配置")
            config_sf = config_factors['screening']
            st.caption(
                f"config.py 中已有筛选因子: {', '.join(sorted(config_sf)) if config_sf else '（无）'}"
            )

            # 复用历史参数时使用 saved_config 的值
            default_screening_factors = saved_config.get('factor_names', ['Alpha_001']) if (reuse_config and saved_config and saved_config.get('mode') == 'screening') else ['Alpha_001']
            screening_factors = st.multiselect(
                "因子名称",
                options=all_factors,
                default=default_screening_factors,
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
                default_sparam_start = saved_config.get('param_start', 10) if (reuse_config and saved_config) else 10
                sparam_start = st.number_input("参数 start", value=default_sparam_start, step=1, key='tool2_sparam_start')
            with col2:
                default_sparam_stop = saved_config.get('param_stop', 100) if (reuse_config and saved_config) else 100
                sparam_stop = st.number_input("参数 stop", value=default_sparam_stop, step=1, key='tool2_sparam_stop')
            with col3:
                default_sparam_step = saved_config.get('param_step', 5) if (reuse_config and saved_config) else 5
                sparam_step = st.number_input("参数 step", value=default_sparam_step, step=1, key='tool2_sparam_step')

            default_ascending = saved_config.get('ascending', [False, True]) if (reuse_config and saved_config) else [False, True]
            ascending = st.multiselect(
                "排序方式",
                options=[False, True],
                default=default_ascending,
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

            # 断点续传开关（注入到子进程）
            env_vars['TOOL2_ENABLE_CHECKPOINT'] = '1' if enable_checkpoint else '0'
            if ckpt_dir:
                env_vars['TOOL2_CHECKPOINT_DIR'] = ckpt_dir

            # 图表生成开关（注入到子进程）
            env_vars['TOOL2_ENABLE_CHART'] = '1' if enable_chart else '0'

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
