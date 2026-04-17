"""
FastAPI Backend for VSN Demo System
=====================================
纯 Mock 模式的演示后端，用于验证前后端数据流

运行方式:
    uvicorn backend.api:app --reload --port 8000
"""

import os
import time
import uuid
from fastapi import FastAPI, UploadFile, File, HTTPException
from fastapi.responses import JSONResponse
from fastapi.staticfiles import StaticFiles
from fastapi.middleware.cors import CORSMiddleware
import shutil

# ================= 配置区 =================
STATIC_DIR = r"D:\MATLABsys\backend\static"
UPLOAD_DIR = os.path.join(STATIC_DIR, "uploads")
MOCK_CLEAN_PATH = os.path.join(STATIC_DIR, "mock_clean.wav")

# 确保目录存在
os.makedirs(STATIC_DIR, exist_ok=True)
os.makedirs(UPLOAD_DIR, exist_ok=True)


# ================= FastAPI 应用 =================
app = FastAPI(
    title="VSN 语音降噪识别系统 API",
    description="Mock 模式演示后端 - 验证前后端链路",
    version="1.0.0"
)

# CORS 中间件
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# 挂载静态文件目录
app.mount("/static", StaticFiles(directory=STATIC_DIR), name="static")


# ================= 核心接口 =================

@app.get("/")
async def root():
    """根路径健康检查"""
    return {
        "status": "online",
        "service": "VSN Demo API",
        "version": "1.0.0"
    }


@app.get("/api/health")
async def health_check():
    """详细健康检查"""
    return {
        "status": "healthy",
        "mode": "mock",
        "static_directory": STATIC_DIR,
        "mock_audio_available": os.path.exists(MOCK_CLEAN_PATH)
    }


@app.post("/api/v1/engine/analyze")
async def analyze_audio(file: UploadFile = File(...)):
    """
    音频分析与降噪接口 (Mock 模式 - 桩代码注入)
    ------------------------
    参数:
        file: 上传的音频文件

    返回:
        JSON: {
            "status": "success",
            "data": {
                "audio_url": "http://<server>/static/uploads/processed_<timestamp>.wav",
                "transcription": "...",
                "metrics": {...}
            }
        }
    """
    # ---------- 接收并保存上传的音频 ----------
    try:
        # 生成唯一文件名
        unique_id = str(uuid.uuid4())[:8]
        timestamp = int(time.time())
        original_filename = file.filename or "upload.wav"
        ext = os.path.splitext(original_filename)[1] or ".wav"

        # 保存上传的原始文件到 uploads 目录
        upload_filename = f"{unique_id}_{original_filename}"
        upload_path = os.path.join(UPLOAD_DIR, upload_filename)
        with open(upload_path, "wb") as buffer:
            shutil.copyfileobj(file.file, buffer)

        print(f"[Upload] 已接收音频: {upload_filename}")

    except Exception as e:
        raise HTTPException(status_code=400, detail=f"音频接收失败: {str(e)}")

    # ---------- Mock 处理流程 (桩代码) ----------
    # 暂时不调用真实的 MATLAB 或 Whisper 引擎
    # 使用 Python shutil 复制上传文件作为"处理后"的音频

    print("[Mock] 正在进行 VAD 检测...")
    time.sleep(0.2)

    print("[Mock] 正在调用 MATLAB 去噪处理...")
    time.sleep(1.0)

    print("[Mock] 正在调用 Whisper 进行特征解码...")
    time.sleep(0.5)

    # 桩代码: 复制文件作为处理结果
    processed_filename = f"processed_{timestamp}{ext}"
    processed_path = os.path.join(UPLOAD_DIR, processed_filename)
    shutil.copy(upload_path, processed_path)

    # 构建处理后音频的 URL
    processed_audio_url = f"http://localhost:8000/static/uploads/{processed_filename}"

    # ---------- 返回标准 JSON 契约 ----------
    return JSONResponse(content={
        "status": "success",
        "data": {
            "audio_url": processed_audio_url,
            "transcription": f"[VSN 引擎] 这是一段模拟的识别结果，原始文件: {original_filename}",
            "metrics": {
                "vad_status": "检测到语音",
                "vad_segments": 3,
                "dsp_time_ms": 1000,
                "asr_time_ms": 500,
                "snr_improvement_db": 12.5
            }
        }
    })


# ================= 运行入口 =================
if __name__ == "__main__":
    import uvicorn
    uvicorn.run(app, host="0.0.0.0", port=8000)
