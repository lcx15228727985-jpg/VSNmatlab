"""
Whisper ASR Inference Module (ONNX)
============================
使用 ONNX Runtime 进行 Whisper 语音识别。

Author: RobustAudio Engine
"""

import os
import logging
from typing import Optional, Tuple

import numpy as np

# ================= 日志配置 =================
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

# ================= 常量定义 =================
# 使用 os.path 获取绝对路径
_CURRENT_FILE = os.path.abspath(__file__)
_PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.dirname(_CURRENT_FILE)))
_MODELS_DIR = os.path.join(_PROJECT_ROOT, "VSN", "whisper_sota_onnx")

logger.info(f"当前文件: {_CURRENT_FILE}")
logger.info(f"项目根目录: {_PROJECT_ROOT}")
logger.info(f"模型目录: {_MODELS_DIR}")

# 目标采样率
TARGET_SAMPLE_RATE = 16000


class WhisperInferenceError(Exception):
    """Whisper 推理相关错误"""
    pass


class WhisperInferencer:
    """
    Whisper 推理单例类 (ONNX 版本)

    负责:
    - 加载 ONNX 模型和 Processor
    - 音频预处理 (重采样到 16kHz)
    - 执行推理并返回识别文本
    """

    _instance: Optional['WhisperInferencer'] = None
    _model = None
    _processor = None

    def __new__(cls):
        if cls._instance is None:
            cls._instance = super().__new__(cls)
        return cls._instance

    def __init__(self):
        """初始化时加载模型"""
        if self._model is None:
            self._load_model()

    def _load_model(self) -> None:
        """加载 ONNX 模型和 Processor"""
        import traceback

        model_path = _MODELS_DIR
        print(f"正在加载模型: {model_path}")

        if not os.path.exists(model_path):
            raise FileNotFoundError(f"模型目录不存在: {model_path}")

        try:
            # 检查 optimum 可用性
            try:
                from optimum.onnxruntime import ORTModelForSpeechSeq2Seq
                use_optimum = True
                logger.info("使用 optimum ONNX 加载")
            except ImportError:
                use_optimum = False
                logger.warning("optimum 不可用，使用手动 ONNX 加载")

            # 1. 加载 Processor (Tokenizer + Feature Extractor)
            from transformers import WhisperProcessor
            logger.info("加载 Processor...")
            self._processor = WhisperProcessor.from_pretrained(str(model_path))
            logger.info(f"Processor OK: {type(self._processor)}")

            if use_optimum:
                # 使用 optimum 加载 (推荐)
                logger.info("加载 ORTModelForSpeechSeq2Seq...")
                self._model = ORTModelForSpeechSeq2Seq.from_pretrained(
                    str(model_path),
                    export=False  # 已导出，不重新导出
                )
                logger.info(f"Model OK: {type(self._model)}")
            else:
                # 手动加载 ONNX sessions 作为后备
                import onnxruntime as ort
                sess_options = ort.SessionOptions()
                sess_options.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL

                encoder_path = os.path.join(model_path, "encoder_model.onnx")
                decoder_path = os.path.join(model_path, "decoder_model.onnx")

                if not os.path.exists(encoder_path):
                    raise FileNotFoundError(f"encoder_model.onnx 不存在")
                if not os.path.exists(decoder_path):
                    raise FileNotFoundError(f"decoder_model.onnx 不存在")

                logger.info("加载 ONNX sessions (后备模式)...")
                self._encoder_session = ort.InferenceSession(
                    encoder_path, sess_options=sess_options, providers=['CPUExecutionProvider']
                )
                self._decoder_session = ort.InferenceSession(
                    decoder_path, sess_options=sess_options, providers=['CPUExecutionProvider']
                )
                self._use_optimum = False
                logger.info("手动 ONNX 加载完成")

            self._use_optimum = use_optimum
            logger.info("Whisper 模型加载完成")

        except ImportError as e:
            logger.error(f"缺少依赖: {e}")
            raise WhisperInferenceError(f"依赖库缺失: 请安装 pip install onnxruntime transformers optimum")
        except Exception as e:
            logger.error(f"模型加载详细错误: {e}")
            traceback.print_exc()
            raise WhisperInferenceError(f"Whisper 模型加载失败: {e}")

    @property
    def device(self) -> str:
        return "ONNX"

    @property
    def model(self):
        if self._model is None:
            self._load_model()
        return self._model

    @property
    def processor(self):
        if self._processor is None:
            self._load_model()
        return self._processor

    def _load_audio(self, audio_path: str) -> Tuple[np.ndarray, int]:
        """加载音频文件并转换为 16kHz"""
        try:
            import librosa
            audio, sr = librosa.load(audio_path, sr=TARGET_SAMPLE_RATE, mono=True)
            logger.info(f"音频加载: {audio_path}, 采样率: {sr}")
            return audio, TARGET_SAMPLE_RATE
        except Exception as e:
            logger.error(f"音频加载失败: {e}")
            raise WhisperInferenceError(f"音频加载失败: {e}")

    def transcribe(
        self,
        audio_path: str,
        language: str = "zh",
        task: str = "transcribe"
    ) -> dict:
        """执行语音识别"""
        try:
            # 1. 加载音频
            audio, sr = self._load_audio(audio_path)

            # 2. 精确提取输入特征
            inputs = self.processor(
                audio,
                sampling_rate=sr,
                return_tensors="pt"
            )
            input_features = inputs.input_features
            logger.info(f"input_features shape: {input_features.shape}")

            # 3. 手动构建语种强制 ID
            forced_decoder_ids = self.processor.get_decoder_prompt_ids(
                language=language,
                task=task
            )
            logger.info(f"forced_decoder_ids: {forced_decoder_ids}")

            # 4. 调用 generate
            if self._use_optimum:
                # optimum 模式
                generated_ids = self._model.generate(
                    input_features=input_features,
                    forced_decoder_ids=forced_decoder_ids,
                    max_new_tokens=440
                )
            else:
                # 手动 ONNX 模式 (简化版: 只跑一次 decoder)
                import torch
                # encoder
                encoder_outputs = self._encoder_session.run(
                    None,
                    {"input_features": input_features.numpy()}
                )[0]

                # decoder ( greedy search )
                max_length = 448
                decoder_ids = [forced_decoder_ids]
                for _ in range(max_length):
                    decoder_input = np.array([decoder_ids], dtype=np.int64)
                    decoder_output = self._decoder_session.run(
                        None,
                        {
                            "encoder_hidden_states": encoder_outputs,
                            "decoder_input_ids": decoder_input
                        }
                    )[0]

                    # 取最后一个 token 的最大概率
                    next_token = decoder_output[0, -1, :].argmax()
                    if next_token == self.processor.tokenizer.eos_token_id:
                        break
                    decoder_ids.append(next_token.item())

                generated_ids = torch.tensor([decoder_ids]).unsqueeze(0)

            # 5. 解码
            transcription = self.processor.batch_decode(
                generated_ids,
                skip_special_tokens=True
            )[0]

            logger.info(f"识别完成: {transcription[:50]}...")

            return {
                "text": transcription,
                "language": language,
                "task": task,
                "audio_duration": len(audio) / sr,
                "sample_rate": sr
            }

        except Exception as e:
            logger.error(f"推理失败: {e}")
            import traceback
            traceback.print_exc()
            raise WhisperInferenceError(f"Whisper 推理失败: {e}")

    def transcribe_simple(self, audio_path: str) -> str:
        """简单接口"""
        result = self.transcribe(audio_path)
        return result["text"]

    def unload_model(self) -> None:
        """卸载模型"""
        if self._model is not None:
            del self._model
            del self._processor
            self._model = None
            self._processor = None
            logger.info("ONNX 模型已卸载")


# ================= 模块级函数 =================

def get_whisper_inferencer() -> WhisperInferencer:
    return WhisperInferencer()


def transcribe_audio(audio_path: str, language: str = "zh") -> str:
    inferencer = get_whisper_inferencer()
    return inferencer.transcribe_simple(audio_path)


# ================= 便捷调用 =================
if __name__ == "__main__":
    print("Whisper ONNX Inference 模块")
    print(f"模型目录: {_MODELS_DIR}")

    if not os.path.exists(_MODELS_DIR):
        print(f"警告: 模型目录不存在: {_MODELS_DIR}")
    else:
        print(f"模型文件: {os.listdir(_MODELS_DIR)}")