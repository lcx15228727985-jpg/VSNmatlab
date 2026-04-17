@echo off
REM ============================================
REM MATLAB Engine Python 3.8 环境配置脚本
REM ============================================
REM 使用方法:
REM 1. 复制此脚本到任意位置
REM 2. 双击运行
REM 3. 按提示操作
REM ============================================

echo ============================================
echo MATLAB Engine 环境配置
echo ============================================

REM 检查 Python 3.8 是否存在
echo.
echo [1/4] 检查现有环境...
python --version >nul 2>&1
if exist "D:\Miniconda\envs\py38" (
    echo   发现 Python 3.8 环境: D:\Miniconda\envs\py38
    set EXIST_PY38=1
) else (
    echo   未发现 Python 3.8 环境，将创建新环境
    set EXIST_PY38=0
)

REM 创建或激活环境
if %EXIST_PY38%==0 (
    echo.
    echo [2/4] 创建 Python 3.8 环境...
    conda create -n py38 python=3.8 -y
    if errorlevel 1 (
        echo   错误: 无法创建 Python 3.8 环境
        pause
        exit /b 1
    )
)

echo.
echo [3/4] 激活环境并安装 MATLAB Engine...
call conda activate py38

REM 切换到 MATLAB 引擎目录
cd /d "D:\Program Files\MATLAB\R2021a\extern\engines\python"

echo   正在安装 MATLAB Engine...
python setup.py install

if errorlevel 1 (
    echo   错误: MATLAB Engine 安装失败
    pause
    exit /b 1
)

echo.
echo [4/4] 安装其他依赖...
pip install fastapi uvicorn python-multipart librosa scipy numpy soundfile

echo.
echo ============================================
echo 配置完成！
echo ============================================
echo.
echo 使用方法:
echo   conda activate py38
echo   cd D:\MATLABsys\VSN\whisper_onnx_final
echo   python api.py
echo.
pause