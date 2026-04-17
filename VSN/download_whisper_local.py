#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Whisper 模型离线下载脚本
功能：通过国内镜像站将 Whisper 模型下载到本地

使用方法：
    python download_whisper_local.py
"""

# ============================================================================
# 编码修复：防止 Windows 终端中文乱码
# ============================================================================
import sys
import io

if sys.platform == "win32":
    sys.stdout = io.TextIOWrapper(sys.stdout.buffer, encoding='utf-8')
    sys.stderr = io.TextIOWrapper(sys.stderr.buffer, encoding='utf-8')

# ============================================================================
# 强制使用国内镜像站
# ============================================================================
import os
os.environ["HF_ENDPOINT"] = "https://hf-mirror.com"

# 禁用 SSL 验证（解决内网环境 SSL 问题）
os.environ["CURL_CA_BUNDLE"] = ""
os.environ["REQUESTS_CA_BUNDLE"] = ""
os.environ["HF_HUB_DISABLE_SSL_VERIFY"] = "1"

from huggingface_hub import snapshot_download
import time

# ============================================================================
# 配置参数
# ============================================================================

# 模型配置
REPO_ID = "openai/whisper-base"          # HuggingFace 模型仓库 ID
LOCAL_DIR = r"D:\MATLABsys\VSN\whisper-base-local"  # 本地保存路径

# 文件过滤（只下载必要的文件，节省时间和磁盘空间）
ALLOW_PATTERNS = [
    "*.json",       # 配置文件
    "*.txt",        # 词汇表
    "*.safetensors", # 模型权重
    "*.py",         # Python 代码
    "config.json",  # 模型配置
    "vocab.json",   # 词汇表
    "tokenizer.json", # 分词器
    "tokenizer_config.json", # 分词器配置
]

# ============================================================================
# 下载函数
# ============================================================================

def download_model():
    """
    从 HuggingFace 镜像站下载 Whisper 模型
    """
    print("=" * 60)
    print("[下载] Whisper 模型离线下载工具")
    print("=" * 60)
    print(f"模型仓库: {REPO_ID}")
    print(f"保存路径: {LOCAL_DIR}")
    print(f"文件过滤: {ALLOW_PATTERNS}")
    print("=" * 60)

    # 确保目录存在
    os.makedirs(LOCAL_DIR, exist_ok=True)

    start_time = time.time()

    try:
        print("\n[进度] 正在连接镜像站...")

        # 使用 snapshot_download 下载整个模型仓库
        downloaded_path = snapshot_download(
            repo_id=REPO_ID,
            local_dir=LOCAL_DIR,
            allow_patterns=ALLOW_PATTERNS,
            resume_download=True,      # 断点续传
            local_files_only=False,     # 强制从远程下载
        )

        elapsed_time = time.time() - start_time

        print("\n" + "=" * 60)
        print("[完成] 模型下载成功！")
        print("=" * 60)
        print(f"保存路径: {downloaded_path}")
        print(f"耗时: {elapsed_time:.2f} 秒")

        # 列出下载的文件
        print("\n[文件列表]")
        for root, dirs, files in os.walk(LOCAL_DIR):
            for file in files:
                file_path = os.path.join(root, file)
                size_mb = os.path.getsize(file_path) / (1024 * 1024)
                rel_path = os.path.relpath(file_path, LOCAL_DIR)
                print(f"  - {rel_path} ({size_mb:.2f} MB)")

        return True

    except Exception as e:
        print("\n[错误] 下载失败！")
        print(f"错误信息: {str(e)}")
        print("\n可能的解决方案：")
        print("  1. 检查网络连接")
        print("  2. 尝试使用 VPN")
        print("  3. 手动下载模型后放置到目标目录")
        return False


# ============================================================================
# 主程序入口
# ============================================================================

if __name__ == "__main__":
    success = download_model()

    if success:
        print("\n[提示] 现在可以使用以下命令运行训练：")
        print(f"  python train_whisper_wandb.py --model_name {LOCAL_DIR}")
    else:
        print("\n[失败] 请检查网络或手动下载模型")
        sys.exit(1)
