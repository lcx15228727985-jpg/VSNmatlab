# 启动前端开发服务器
# 使用方法: 双击运行或在终端执行

@echo off
chcp 65001 >nul
title Whisper Frontend

echo ============================================
echo   Whisper 前端开发服务器
echo ============================================

cd /d D:\MATLABsys\VSN\whisper_onnx_final\frontend

echo.
echo 正在启动前端服务...
echo 访问地址: http://localhost:5173
echo.

npm run dev

pause