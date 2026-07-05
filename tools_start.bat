@echo off
cd /d "%~dp0"

if not exist ".venv\Scripts\streamlit.exe" (
  echo [ERROR] 未找到 .venv\Scripts\streamlit.exe
  echo 请先安装依赖: pip install streamlit
  pause
  exit /b 1
)

:MENU
chcp 936 >nul 2>&1
cls
echo.
echo ========================================
echo        基金轮动 - Streamlit UI 启动器
echo ========================================
echo.
echo  [1] Tool1 因子分析       (端口 8501)
echo  [2] Tool2 因子参数搜索   (端口 8502)
echo  [3] Tool3 持仓参数优化   (端口 8503)
echo  [4] Tool4 贝叶斯优化     (端口 8504)
echo  [5] 全部启动（各自打开新窗口）
echo  [0] 退出
echo.
set /p choice=请选择 (0-5):

if "%choice%"=="1" goto RUN1
if "%choice%"=="2" goto RUN2
if "%choice%"=="3" goto RUN3
if "%choice%"=="4" goto RUN4
if "%choice%"=="5" goto RUN_ALL
if "%choice%"=="0" exit /b
goto MENU

:RUN1
echo.
echo 正在启动 Tool1 ... http://localhost:8501
echo 按 Ctrl+C 可停止
echo.
chcp 65001 >nul 2>&1
.venv\Scripts\streamlit.exe run tools\tool1_ui.py --server.port 8501 --server.headless false
echo.
echo Tool1 已退出 (代码 %errorlevel%)
chcp 936 >nul 2>&1
pause
goto MENU

:RUN2
echo.
echo 正在启动 Tool2 ... http://localhost:8502
echo 按 Ctrl+C 可停止
echo.
chcp 65001 >nul 2>&1
.venv\Scripts\streamlit.exe run tools\tool2_ui.py --server.port 8502 --server.headless false
echo.
echo Tool2 已退出 (代码 %errorlevel%)
chcp 936 >nul 2>&1
pause
goto MENU

:RUN3
echo.
echo 正在启动 Tool3 ... http://localhost:8503
echo 按 Ctrl+C 可停止
echo.
chcp 65001 >nul 2>&1
.venv\Scripts\streamlit.exe run tools\tool3_ui.py --server.port 8503 --server.headless false
echo.
echo Tool3 已退出 (代码 %errorlevel%)
chcp 936 >nul 2>&1
pause
goto MENU

:RUN4
echo.
echo 正在启动 Tool4 ... http://localhost:8504
echo 按 Ctrl+C 可停止
echo.
chcp 65001 >nul 2>&1
.venv\Scripts\streamlit.exe run tools\tool4_ui.py --server.port 8504 --server.headless false
echo.
echo Tool4 已退出 (代码 %errorlevel%)
chcp 936 >nul 2>&1
pause
goto MENU

:RUN_ALL
start "Tool1-8501" cmd /c "chcp 65001 >nul & .venv\Scripts\streamlit.exe run tools\tool1_ui.py --server.port 8501 --server.headless false & pause"
start "Tool2-8502" cmd /c "chcp 65001 >nul & .venv\Scripts\streamlit.exe run tools\tool2_ui.py --server.port 8502 --server.headless false & pause"
start "Tool3-8503" cmd /c "chcp 65001 >nul & .venv\Scripts\streamlit.exe run tools\tool3_ui.py --server.port 8503 --server.headless false & pause"
start "Tool4-8504" cmd /c "chcp 65001 >nul & .venv\Scripts\streamlit.exe run tools\tool4_ui.py --server.port 8504 --server.headless false & pause"
echo.
echo 全部已启动:
echo   Tool1: http://localhost:8501
echo   Tool2: http://localhost:8502
echo   Tool3: http://localhost:8503
echo   Tool4: http://localhost:8504
echo.
pause
goto MENU
