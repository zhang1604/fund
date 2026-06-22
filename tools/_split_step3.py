"""一次性脚本: 拆分 step3_select_fund.calculate_capital_growth 到独立模块"""
import re
from pathlib import Path

src_path = Path('program/step3_select_fund.py')
src = src_path.read_text(encoding='utf-8')

# 1. 找 load_from_hdf 的完整范围
m_hdf = re.search(r'^def\s+load_from_hdf\s*\(', src, re.MULTILINE)
hdf_start = m_hdf.start()

# 2. 找 calculate_capital_growth 范围
m_cg = re.search(r'^def\s+calculate_capital_growth\s*\(', src, re.MULTILINE)
cg_start = m_cg.start()
hdf_src = src[hdf_start:cg_start]

# 3. 找 save_results 起始 (= calculate_capital_growth 结束)
m_save = re.search(r'^def\s+save_results\s*\(', src[cg_start:], re.MULTILINE)
cg_src = src[cg_start:cg_start + m_save.start()]

# 4. 写新文件
new_header = '''"""
修复 P2-07: 把 step3_select_fund 中过长的 calculate_capital_growth (391 行)
与配套的 load_from_hdf (37 行) 抽到独立模块, 减少 step3 文件行数与认知负担.

为保持向后兼容, step3_select_fund 仍 re-export 这两个函数.
"""

import os
import logging
from datetime import datetime, timedelta
from typing import Any, Dict, Optional, Tuple

import numpy as np
import pandas as pd
from tqdm import tqdm

logger = logging.getLogger('fund_rotation.capital_growth')

'''
new_module = new_header + hdf_src + '\n\n' + cg_src
Path('program/utils/capital_growth.py').write_text(new_module, encoding='utf-8')
print(f'Wrote capital_growth.py: {new_module.count(chr(10))} lines')

# 5. 改 step3
new_top_import = 'from program.utils.capital_growth import calculate_capital_growth, load_from_hdf\n'
new_src = src[:cg_start] + new_top_import + '\n\n' + src[cg_start + m_save.start():]
Path('program/step3_select_fund.py').write_text(new_src, encoding='utf-8')
print(f'Updated step3_select_fund.py: {new_src.count(chr(10))} lines')

print('OK')
