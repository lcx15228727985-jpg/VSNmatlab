# ============================================
# py38 环境依赖安装脚本 - 使用官方 PyPI
# ============================================

echo 正在安装依赖，请稍候...
echo.

echo [1/8] 安装基础依赖...
pip install --timeout 1000 -i https://pypi.org/simple/ fastapi uvicorn python-multipart

echo.
echo [2/8] 安装音频处理依赖...
pip install --timeout 1000 -i https://pypi.org/simple/ librosa scipy numpy soundfile

echo.
echo [3/8] 安装小波降噪...
pip install --timeout 1000 -i https://pypi.org/simple/ PyWavelets

echo.
echo [4/8] 安装 ONNX Runtime...
pip install --timeout 1000 -i https://pypi.org/simple/ onnxruntime

echo.
echo [5/8] 安装 Transformers...
pip install --timeout 1000 -i https://pypi.org/simple/ transformers

echo.
echo [6/8] 安装 Torch...
pip install --timeout 1000 -i https://pypi.org/simple/ torch

echo.
echo [7/8] 检查安装...
python -c "import fastapi; import librosa; import scipy; import numpy; import soundfile; import onnxruntime; import transformers; import torch; print('所有依赖安装成功!')"

echo.
echo ============================================
echo 依赖安装完成！
echo ============================================
pause