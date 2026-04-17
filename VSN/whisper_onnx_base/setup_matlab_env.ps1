# ============================================
# MATLAB Engine 环境配置脚本 (PowerShell)
# ============================================
# 使用方法:
# 1. 复制此脚本到任意位置
# 2. 双击运行或用 PowerShell 执行
# ============================================

Write-Host "============================================" -ForegroundColor Cyan
Write-Host "MATLAB Engine 环境配置" -ForegroundColor Cyan
Write-Host "============================================" -ForegroundColor Cyan

# 检查 Python 3.8 是否存在
Write-Host ""
Write-Host "[1/4] 检查现有环境..." -ForegroundColor Yellow

$py38Exists = Test-Path "D:\Miniconda\envs\py38"
if ($py38Exists) {
    Write-Host "  发现 Python 3.8 环境" -ForegroundColor Green
} else {
    Write-Host "  未发现 Python 3.8 环境，将创建..." -ForegroundColor Yellow

    Write-Host ""
    Write-Host "[2/4] 创建 Python 3.8 环境..." -ForegroundColor Yellow
    conda create -n py38 python=3.8 -y

    if ($LASTEXITCODE -ne 0) {
        Write-Host "  错误: 无法创建环境" -ForegroundColor Red
        Read-Host "按回车退出"
        exit 1
    }
}

Write-Host ""
Write-Host "[3/4] 激活环境并安装 MATLAB Engine..." -ForegroundColor Yellow

# 激活环境并安装
cmd /c "conda activate py38 && cd /d "D:\Program Files\MATLAB\R2021a\extern\engines\python" && python setup.py install"

if ($LASTEXITCODE -ne 0) {
    Write-Host "  警告: MATLAB Engine 安装可能有问题，尝试继续..." -ForegroundColor Yellow
}

Write-Host ""
Write-Host "[4/4] 安装其他依赖..." -ForegroundColor Yellow
cmd /c "conda activate py38 && pip install fastapi uvicorn python-multipart librosa scipy numpy soundfile onnxruntime transformers torch"

Write-Host ""
Write-Host "============================================" -ForegroundColor Cyan
Write-Host "配置完成！" -ForegroundColor Green
Write-Host "============================================" -ForegroundColor Cyan
Write-Host ""
Write-Host "使用说明:" -ForegroundColor White
Write-Host "  1. 激活环境: conda activate py38" -ForegroundColor White
Write-Host "  2. 进入目录: cd D:\MATLABsys\VSN\whisper_onnx_final" -ForegroundColor White
Write-Host "  3. 启动服务: python api.py" -ForegroundColor White
Write-Host ""

# 询问是否立即测试
$testNow = Read-Host "是否立即测试 MATLAB 连接? (Y/N)"
if ($testNow -eq "Y" -or $testNow -eq "y") {
    cmd /c "conda activate py38 && python -c ""import matlab.engine; eng = matlab.engine.start_matlab(); print('MATLAB 连接成功!'); eng.exit()"""
}