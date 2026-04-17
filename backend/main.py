"""
FastAPI Main Entry Point
========================
RobustAudio Engine 后端服务 - 语音增强与识别流水线

API 端点:
    - GET  /:                    健康检查
    - GET  /api/health:          详细状态
    - GET  /api/v1/algorithms:   获取支持的算法列表
    - POST /api/v1/engine/analyze: 执行完整流水线 (降噪 + 识别)

运行方式:
    python -m uvicorn backend.main:app --reload --host 0.0.0.0 --port 8000
    或
    python backend/main.py

Author: RobustAudio Engine
"""

import os
import sys
import uuid
import logging
from typing import Optional
from pathlib import Path

from fastapi import FastAPI, UploadFile, File, HTTPException, Form
from fastapi.responses import JSONResponse
from fastapi.staticfiles import StaticFiles
from fastapi.middleware.cors import CORSMiddleware

# 配置日志
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s - %(name)s - %(levelname)s - %(message)s"
)
logger = logging.getLogger(__name__)

# ================= 配置 =================
# 项目根目录
PROJECT_ROOT = Path(__file__).parent.parent.resolve()

# 后端目录
BACKEND_DIR = Path(__file__).parent.resolve()

# 静态资源目录
STATIC_DIR = BACKEND_DIR / "static"
UPLOAD_DIR = STATIC_DIR / "uploads"

# 确保目录存在
STATIC_DIR.mkdir(exist_ok=True, parents=True)
UPLOAD_DIR.mkdir(exist_ok=True, parents=True)

# 服务器地址 (用于生成 URL)
SERVER_HOST = "localhost"
SERVER_PORT = 8000


# ================= FastAPI 应用 =================
app = FastAPI(
    title="RobustAudio Engine API",
    description="语音增强与识别流水线服务",
    version="2.0.0",
    docs_url="/docs",
    redoc_url="/redoc"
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
app.mount("/static", StaticFiles(directory=str(STATIC_DIR)), name="static")


# ================= 路由 =================

@app.get("/")
async def root():
    """根路径健康检查"""
    return {
        "status": "online",
        "service": "RobustAudio Engine",
        "version": "2.0.0",
        "docs": "/docs"
    }


@app.get("/api/health")
async def health_check():
    """详细健康检查"""
    # 检查 MATLAB 引擎
    matlab_status = "unknown"
    try:
        from backend.engine.matlab_wrapper import get_matlab_wrapper
        wrapper = get_matlab_wrapper()
        matlab_status = "available"
    except Exception as e:
        matlab_status = f"unavailable: {str(e)}"

    # 检查 Whisper 模型
    whisper_status = "unknown"
    try:
        from backend.engine.whisper_infer import get_whisper_inferencer
        inferencer = get_whisper_inferencer()
        whisper_status = "available"
    except Exception as e:
        whisper_status = f"unavailable: {str(e)}"

    return {
        "status": "healthy",
        "matlab_engine": matlab_status,
        "whisper_model": whisper_status,
        "static_directory": str(STATIC_DIR),
        "upload_directory": str(UPLOAD_DIR)
    }


@app.get("/api/v1/algorithms")
async def get_algorithms():
    """获取支持的算法列表"""
    try:
        from backend.engine.matlab_wrapper import get_matlab_wrapper
        wrapper = get_matlab_wrapper()
        algorithms = wrapper.get_supported_algorithms()

        # 构建算法信息
        algorithm_info = []
        for alg in algorithms:
            algorithm_info.append({
                "name": alg,
                "url": f"/api/v1/engine/analyze?algorithm={alg}",
                "description": _get_algorithm_description(alg)
            })

        return {
            "status": "success",
            "count": len(algorithm_info),
            "algorithms": algorithm_info
        }
    except Exception as e:
        logger.error(f"获取算法列表失败: {e}")
        raise HTTPException(status_code=500, detail=str(e))


def _get_algorithm_description(algorithm_name: str) -> str:
    """获取算法描述"""
    descriptions = {
        "apply_filter": "统一滤波器入口 (支持 none/wiener/wavelet/dl_onnx)",
        "wienerFilter": "Wiener 维纳滤波 - 基于先验 SNR 估计的自适应滤波",
        "wiener": "Wiener 维纳滤波 (简写)",
        "spectralSubtraction": "谱减法 - 幅度谱减 + 过减因子 + 谱下限",
        "spectral_subtraction": "谱减法 (简写)",
        "spectralSubtractionSimple": "简化谱减法",
        "dlDenoisingBuiltin": "深度学习降噪 (内置模型)",
        "dlDenoisingONNX": "深度学习降噪 (ONNX 模型)",
        "waveletDenoising": "小波降噪 - 多尺度阈值去噪",
        "wavelet": "小波降噪 (简写)",
    }
    return descriptions.get(algorithm_name, "语音增强算法")


# ================= Python 降噪实现 (无 MATLAB 后备) =================
async def python_denoise(input_path: Path, output_dir: Path) -> str:
    """
    Python 实现的谱减法降噪 (无 MATLAB 时的后备方案)
    改进版：使用更好的噪声估计和过减因子
    """
    import numpy as np
    import scipy.io.wavfile as wavfile

    logger.info("使用 Python 谱减法进行降噪...")

    # 读取音频
    sr, audio = wavfile.read(str(input_path))
    if len(audio.shape) > 1:
        audio = audio.mean(axis=1)
    audio = audio.astype(np.float32) / 32768.0

    # 谱减法参数
    frame_length = 2048
    hop_length = 512
    alpha = 10.0  # 更强的过减因子
    beta = 0.001  # 谱下限 (更小以保留更多语音)

    # 使用 Hanning 窗
    window = np.hanning(frame_length)
    window = window.astype(np.float32)

    # 噪声估计：使用前 0.5 秒作为噪声样本 (假设音频开头是噪声)
    num_noise_frames = int(0.5 * sr / hop_length)
    noise_segment = audio[:num_noise_frames * hop_length]

    if len(noise_segment) < frame_length:
        # 如果音频太短，使用整个信号作为噪声参考
        noise_segment = audio

    # 计算噪声功率谱 (取平均)
    noise_spectra = []
    for i in range(0, len(noise_segment) - frame_length, hop_length):
        frame = noise_segment[i:i + frame_length] * window
        spectrum = np.fft.fft(frame, frame_length)
        # 功率谱 = 幅度^2
        mag = np.abs(spectrum[:frame_length // 2 + 1])
        psd = mag ** 2
        noise_spectra.append(psd)

    noise_spectra = np.array(noise_spectra)
    # 使用 min 而不是 median，更能抗噪声
    noise_power = np.min(noise_spectra, axis=0) * 1.5  # 稍微放大作为保守估计
    noise_amplitude = np.sqrt(noise_power)

    # 分帧处理
    num_frames = 1 + (len(audio) - frame_length) // hop_length
    output = np.zeros(len(audio), dtype=np.float32)
    window_sum = np.zeros(len(audio), dtype=np.float32)

    # 处理每一帧
    for i in range(num_frames):
        start = i * hop_length
        end = start + frame_length
        if end > len(audio):
            break

        frame = audio[start:end] * window
        spectrum = np.fft.fft(frame, frame_length)

        # 只取正频率部分
        mag = np.abs(spectrum[:frame_length // 2 + 1])
        phase = np.angle(spectrum[:frame_length // 2 + 1])

        # 谱减: |Y| - alpha * |N_noise|
        enhanced_mag = mag - alpha * noise_amplitude
        enhanced_mag = np.maximum(enhanced_mag, beta * mag)  # 保留 beta 比例的原始幅度

        # 重建完整频谱
        enhanced_spectrum = enhanced_mag * np.exp(1j * phase)
        full_spectrum = np.concatenate([
            enhanced_spectrum,
            np.conj(enhanced_spectrum[-2:0:-1])
        ])

        # IDFT
        enhanced_frame = np.real(np.fft.ifft(full_spectrum))
        output[start:end] += enhanced_frame * window
        window_sum[start:end] += window ** 2

    # OLA 归一化
    window_sum = np.maximum(window_sum, 1e-8)
    output = output / window_sum

    # 归一化到合理范围
    max_val = np.max(np.abs(output))
    if max_val > 0:
        output = output / max_val * 0.9

    # 保存
    output_int16 = (output * 32767).astype(np.int16)
    output_filename = f"{input_path.stem}_denoised.wav"
    output_path = output_dir / output_filename
    wavfile.write(str(output_path), sr, output_int16)

    logger.info(f"Python 降噪完成: {output_path}")
    return str(output_path)


@app.post("/api/v1/engine/analyze")
async def analyze_audio(
    file: UploadFile = File(..., description="音频文件 (WAV/MP3)"),
    algorithm: str = Form(default="apply_filter", description="降噪算法名称")
):
    """
    核心流水线: 接收音频 -> 降噪 -> 识别 -> 返回结果

    Parameters:
        file: 上传的音频文件
        algorithm: 降噪算法 (默认 apply_filter)

    Returns:
        JSON:
        {
            "status": "success",
            "data": {
                "text": "识别出的文字",
                "algorithm_used": "wienerFilter",
                "original_audio_url": "/static/uploads/xxx_original.wav",
                "denoised_audio_url": "/static/uploads/xxx_denoised.wav"
            }
        }
    """
    # ========== 参数验证 ==========
    if not file:
        raise HTTPException(status_code=400, detail="未上传音频文件")

    # 检查文件类型
    allowed_extensions = {".wav", ".mp3", ".flac", ".m4a", ".ogg"}
    file_ext = Path(file.filename).suffix.lower()
    if file_ext not in allowed_extensions:
        raise HTTPException(
            status_code=400,
            detail=f"不支持的文件类型: {file_ext}。支持: {allowed_extensions}"
        )

    # ========== 保存原始音频 ==========
    unique_id = str(uuid.uuid4())[:8]
    original_filename = f"{unique_id}_original{file_ext}"
    original_path = UPLOAD_DIR / original_filename

    try:
        content = await file.read()
        with open(original_path, "wb") as f:
            f.write(content)
        logger.info(f"原始音频已保存: {original_path}")
    except Exception as e:
        logger.error(f"保存原始音频失败: {e}")
        raise HTTPException(status_code=500, detail=f"音频保存失败: {str(e)}")

    # ========== Step 1: 降噪处理 (优先 MATLAB，失败则用 Python) ==========
    denoised_path = None
    denoised_url = None
    use_python_denoise = False

    try:
        from backend.engine.matlab_wrapper import get_matlab_wrapper

        logger.info(f"开始降噪处理 (算法: {algorithm})")
        wrapper = get_matlab_wrapper()

        # 检查 MATLAB 是否真正可用
        if wrapper._engine is None:
            raise ImportError("MATLAB engine not initialized")

        # 调用降噪算法
        denoised_path = wrapper.call_algorithm(
            input_audio_path=str(original_path),
            algorithm_name=algorithm,
            output_dir=str(UPLOAD_DIR)
        )

        # 生成 URL
        denoised_filename = Path(denoised_path).name
        denoised_url = f"/static/uploads/{denoised_filename}"
        logger.info(f"MATLAB 降噪完成: {denoised_path}")

    except Exception as e:
        # MATLAB 不可用，使用 Python 实现的谱减法作为后备
        logger.warning(f"MATLAB 不可用，使用 Python 谱减法: {e}")
        use_python_denoise = True

    if use_python_denoise or denoised_path is None:
        try:
            denoised_path = await python_denoise(original_path, UPLOAD_DIR)
            denoised_filename = Path(denoised_path).name
            denoised_url = f"/static/uploads/{denoised_filename}"
        except Exception as pe:
            logger.error(f"Python 降噪也失败: {pe}")
            # 使用原始音频
            denoised_path = str(original_path)
            denoised_filename = Path(denoised_path).name
            denoised_url = f"/static/uploads/{denoised_filename}"

    # ========== Step 2: 语音识别 ==========
    transcription = ""

    try:
        from backend.engine.whisper_infer import get_whisper_inferencer
        import os
        os.environ['KMP_DUPLICATE_LIB_OK'] = 'TRUE'

        logger.info("开始 Whisper 识别...")
        inferencer = get_whisper_inferencer()
        logger.info(f"Inferencer type: {type(inferencer)}, model: {type(inferencer.model) if inferencer.model else 'None'}")

        # 对降噪后的音频进行识别
        result = inferencer.transcribe(str(denoised_path), language="zh")
        transcription = result["text"]

        logger.info(f"识别完成: {transcription[:50]}...")

    except Exception as e:
        logger.error(f"识别失败: {e}")
        import traceback
        traceback.print_exc()
        transcription = f"[识别失败: {str(e)}]"
        # 不中断，继续返回结果

    # ========== 返回结果 ==========
    original_url = f"/static/uploads/{original_filename}"

    return JSONResponse(content={
        "status": "success",
        "data": {
            "text": transcription,
            "algorithm_used": algorithm,
            "original_audio_url": original_url,
            "denoised_audio_url": denoised_url
        }
    })


# ================= 错误处理 =================

@app.exception_handler(Exception)
async def global_exception_handler(request, exc):
    """全局异常处理"""
    logger.error(f"未处理的异常: {exc}")
    return JSONResponse(
        status_code=500,
        content={
            "status": "error",
            "detail": "服务器内部错误",
            "error": str(exc)
        }
    )


# ================= 启动入口 =================

if __name__ == "__main__":
    import uvicorn

    logger.info("=" * 50)
    logger.info("RobustAudio Engine 后端服务启动")
    logger.info(f"静态目录: {STATIC_DIR}")
    logger.info(f"上传目录: {UPLOAD_DIR}")
    logger.info("=" * 50)

    uvicorn.run(
        "backend.main:app",
        host="0.0.0.0",
        port=8000,
        reload=True,
        log_level="info"
    )