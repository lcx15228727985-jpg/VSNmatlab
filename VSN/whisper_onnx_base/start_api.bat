# 启动脚本 - 启动后端 API 服务
# 使用方法: 双击运行或在终端执行

@echo off
chcp 65001 >nul
title Whisper ONNX API 服务

echo ============================================
echo   Whisper ONNX 语音识别 API 服务
echo ============================================

:: 激活 py38 环境
call D:\Miniconda\condabin\conda.bat activate py38

:: 切换到项目目录
cd /d D:\MATLABsys\VSN\whisper_onnx_final

:: 添加 MATLAB Engine 路径
set PYTHONPATH=D:\MATLABsys\VSN\whisper_onnx_final\matlab_engine_patched;%PYTHONPATH%

echo.
echo 正在启动服务...
echo 访问地址: http://localhost:8000
echo API 文档: http://localhost:8000/docs
echo.

:: 启动 FastAPI 服务
python api.py

pause