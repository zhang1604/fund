"""把 load_benchmark_data 写回 step3_select_fund.py"""
import re
from pathlib import Path

# 从 git HEAD 取原文 (包含函数体)
import subprocess
r = subprocess.run(
    ['git', '-C', r'D:\TraeCode\基金轮动', 'show', 'HEAD:program/step3_select_fund.py'],
    capture_output=True, encoding='utf-8', errors='replace'
)
src = r.stdout

# 提取 load_benchmark_data 完整范围
m = re.search(r'^def\s+load_benchmark_data\s*\(', src, re.MULTILINE)
n = re.search(r'^def\s+load_from_hdf\s*\(', src, re.MULTILINE)
fn = src[m.start():n.start()]

# 写回 step3
path = Path(r'D:\TraeCode\基金轮动\program\step3_select_fund.py')
text = path.read_text(encoding='utf-8')
new = text.replace(
    "def load_benchmark_data(config):\n    \"\"\"加载基准数据 (沪深300ETF / 创业板ETF)\"\"\"\n\n\n",
    "def load_benchmark_data(config):\n" + fn.split('\n', 2)[2]  # 取函数体去掉首行 def
)
path.write_text(new, encoding='utf-8')
print('len(new) - len(text) =', len(new) - len(text))
print('Inserted lines:', fn.count('\n'))
print('OK')
