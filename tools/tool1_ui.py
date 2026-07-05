# -*- coding: utf-8 -*-
"""Tool1 因子分析 Streamlit UI

启动方式：
    cd d:\\TraeCode\\基金轮动\\fund-rotation
    streamlit run tools/tool1_ui.py --server.port 8501
"""

import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

import streamlit as st

from tools import ui_common
from tools import tool1_factor_analysis as tool1


# Tool1 结果文件展示顺序及用途说明
TOOL1_FILE_ORDER = [
    ('分析报告', '.html',
     '单因子分析报告。包含因子的IC分析、分组收益、换手率等详细分析。'),
    ('综合分析报告', '.html',
     '多因子综合分析报告。汇总所有因子的表现对比和相关性分析。'),
    ('排序', '.csv',
     '因子对比排序。按预测能力排序的因子列表，用于快速筛选优质因子。'),
    ('group_analysis', '.png',
     '分组分析图。展示因子不同分组的累计收益对比，直观体现因子的选股能力。'),
    ('correlation', '.png',
     '相关性热力图。展示因子间的相关系数矩阵，用于识别冗余因子。'),
]


def main():
    results_dir = str(PROJECT_ROOT / 'data' / 'tool1结果')

    def run_config():
        col1, col2 = st.columns(2)
        with col1:
            st.checkbox(
                "跳过因子计算（直接读缓存）",
                value=True,
                help="勾选后跳过 prepare_data + calc_factors，直接加载已计算的因子数据。首次运行或 config 变更后需取消勾选。",
                key='tool1_skip_calc',
            )
        with col2:
            st.checkbox(
                "使用前置过滤",
                value=True,
                help="勾选后应用 config 中的前置过滤条件再分析因子。",
                key='tool1_use_pre_filter',
            )

        st.info(
            f"将从 config.py 加载 {len(tool1.config.factor_config.get('screening_factors', []))} 个筛选因子进行分析。\n"
            f"结果输出到: `data/因子分析结果/`"
        )
        return st.button("🚀 运行因子分析", type="primary", key="run_tool1")

    def target():
        tool1.run_factor_analysis(
            use_pre_filter=st.session_state.get('tool1_use_pre_filter', True),
            skip_factor_calculation=st.session_state.get('tool1_skip_calc', True),
        )

    ui_common.render_run_panel(
        tool_name="Tool1 因子分析",
        run_config_func=run_config,
        target_func=target,
        logger_names=[],
        results_dir=results_dir,
        html_mode='main',
        file_order=TOOL1_FILE_ORDER,
    )


if __name__ == '__main__':
    main()
