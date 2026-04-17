#!/bin/bash
# 确保脚本遇到错误即停止
set -e

echo "🚀 开始配置 Whisper 炼丹炉..."

# 1. 安装所有依赖包
echo "📦 正在安装 Python 依赖..."
pip install -r requirements.txt --upgrade

# 2. 强行把 HuggingFace 的缓存转移到共享盘，保护 30GB 系统盘！
export HF_HOME="/root/shared-nvme/hf_cache"
echo "📂 Hugging Face 缓存目录已重定向至: $HF_HOME"

# 3. 配置 Wandb
echo "🔑 正在使用预设的 API Key 登录 Wandb..."
export WANDB_API_KEY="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"
wandb login $WANDB_API_KEY

# 4. 创建并启动 tmux 后台任务
echo "🌙 环境就绪！正在将任务放入 tmux 后台 (窗口名: whisper_train)..."
tmux new-session -d -s whisper_train "python3 train_whisper.py"

echo "✅ 任务已成功在后台启动！"
echo "📺 你可以使用命令 'tmux attach -t whisper_train' 进入后台查看实时输出。"
echo "💤 现在你可以关掉电脑，安心去睡觉了！明早见！"