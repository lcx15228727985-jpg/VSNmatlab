# RobustAudio Engine

智能语音处理与识别全栈系统

## 系统架构

```
┌─────────────────────────────────────────────────────────────┐
│                    前端 (Vue3 + Vite)                   │
│                   http://localhost:5173                   │
└─────────────────────────────────────────────────────────────┘
                              │
                              ▼ POST /api/v1/engine/analyze
┌─────────────────────────────────────────────────────────────┐
│                  后端 (FastAPI + Uvicorn)                  │
│                  http://localhost:8000                   │
│                                                           │
│  ┌─────────────────┐    ┌────────────────────────┐       │
│  │ MATLAB 降噪     │    │ ONNX Whisper 识别    │       │
│  │ (Python 谱减法) │    │ (optimum/ort)       │       │
│  └─────────────────┘    └────────────────────────┘       │
└─────────────────────────────────────────────────────────────┘
```

## 技术栈

- **后端**: Python 3.8+ / FastAPI / Uvicorn / SciPy / NumPy
- **降噪引擎**: MATLAB Engine API (优先) / Python 谱减法 (后备)
- **语音识别**: ONNX Runtime + Transformers Whisper
- **前端**: Vue 3 / Vite / Naive UI / WaveSurfer.js
- **部署**: Mac mini (后端重计算) + 移动端/Web (轻量展示)

## 快速启动

### 1. 后端 (py38 环境)

```bash
cd D:\MATLABsys
conda activate py38

# 安装依赖
pip install fastapi uvicorn[standard] scipy numpy librosa transformers optimum onnxruntime

# 启动后端
python -m uvicorn backend.main:app --port 8000
```

### 2. 前端

```bash
cd D:\MATLABsys\workspace

# 安装依赖
npm install

# 启动前端
npm run dev
```

### 3. 访问

- 前端: http://localhost:5173
- API 文档: http://localhost:8000/docs
- 健康检查: http://localhost:8000/api/health

## API 接口

### 语音分析与识别

```bash
curl -X POST http://localhost:8000/api/v1/engine/analyze \
  -F "file=@audio.wav" \
  -F "algorithm=apply_filter"
```

响应:
```json
{
  "status": "success",
  "data": {
    "text": "识别文本",
    "algorithm_used": "apply_filter",
    "original_audio_url": "/static/uploads/xxx_original.wav",
    "denoised_audio_url": "/static/uploads/xxx_denoised.wav"
  }
}
```

## 功能特性

1. **音频增强**: Wiener 滤波 / 谱减法 / 小波降噪 / 深度学习降噪
2. **语音识别**: Whisper ONNX 实时识别 (中文普通话)
3. **可视化**: 波形对比 / 独立播放控制
4. **跨平台**: 支持移动端/Web 访问

## 项目结构

```
D:\MATLABsys\
├── backend/                  # FastAPI 后端
│   ├── main.py            # 主入口
│   ├── engine/          # 核心引擎
│   │   ├── matlab_wrapper.py
│   │   └── whisper_infer.py
│   └── static/          # 静态资源
│       └── uploads/      # 上传目录
├── workspace/           # Vue3 前端
│   ├── src/
│   │   └── App.vue
│   └── vite.config.ts
├── VSN/                 # 算法与模型
│   ├── algorithms/       # MATLAB 降噪算法
│   └── whisper_sota_onnx/ # ONNX 模型
├── requirement.txt      # Python 依赖
└── .gitignore
```

## 环境要求

- Python 3.8+
- Node.js 16+
- 推荐: Mac mini (作为后端服务器)

## License

MIT