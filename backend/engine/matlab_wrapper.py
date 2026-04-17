"""
MATLAB Engine Wrapper for Python
=================================
用于封装 MATLAB 引擎调用的模块，支持动态调用各类降噪算法。

注意: 需要安装 MATLAB Runtime 或完整版 MATLAB，并配置 matlab.engine
      在 Windows 上可能需要添加 MATLAB 到 PATH

Author: RobustAudio Engine
"""

import os
import sys
import tempfile
import shutil
import logging
from typing import Optional
from pathlib import Path

# 配置日志
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

# ================= 常量定义 =================
# 算法名称到 MATLAB 函数的映射
ALGORITHM_FUNCTION_MAP = {
    "apply_filter": "apply_filter",
    "wienerFilter": "wienerFilter",
    "wiener": "wienerFilter",
    "spectralSubtraction": "spectralSubtraction",
    "spectral_subtraction": "spectralSubtraction",
    "spectralSubtractionSimple": "spectralSubtractionSimple",
    "dlDenoisingBuiltin": "dlDenoisingBuiltin",
    "dlDenoisingONNX": "dlDenoisingONNX",
    "waveletDenoising": "waveletDenoising",
    "wavelet": "waveletDenoising",
}

# 支持的算法列表
SUPPORTED_ALGORITHMS = list(ALGORITHM_FUNCTION_MAP.keys())

# MATLAB 算法文件所在目录 (相对于项目根目录)
ALGORITHMS_DIR = Path(__file__).parent.parent.parent / "VSN" / "algorithms"

# ONNX 模型目录
ONNX_MODELS_DIR = Path(__file__).parent.parent.parent / "VSN" / "whisper_onnx_base"


class MatlabEngineError(Exception):
    """MATLAB 引擎相关错误"""
    pass


class MatlabWrapper:
    """
    MATLAB 引擎单例封装类

    负责:
    - 初始化 MATLAB 引擎 (仅一次)
    - 管理 MATLAB 路径
    - 动态调用各类降噪算法
    """

    _instance: Optional['MatlabWrapper'] = None
    _engine = None

    def __new__(cls):
        if cls._instance is None:
            cls._instance = super().__new__(cls)
        return cls._instance

    def __init__(self):
        """初始化 MATLAB 引擎 (仅首次)"""
        if self._engine is None:
            self._initialize_engine()

    def _initialize_engine(self) -> None:
        """初始化 MATLAB 引擎并配置路径"""
        try:
            import matlab.engine

            logger.info("正在启动 MATLAB 引擎...")
            self._engine = matlab.engine.start_matlab()

            # 添加算法目录到 MATLAB 路径
            algorithms_path = str(ALGORITHMS_DIR.resolve())
            self._engine.addpath(algorithms_path, nargout=0)
            logger.info(f"MATLAB 路径已添加: {algorithms_path}")

            # 可选: 添加 ONNX 模型目录
            onnx_path = str(ONNX_MODELS_DIR.resolve())
            if os.path.exists(onnx_path):
                self._engine.addpath(onnx_path, nargout=0)
                logger.info(f"ONNX 路径已添加: {onnx_path}")

        except ImportError:
            logger.error("未安装 matlab.engine，请运行: pip install matlabengine")
            raise MatlabEngineError("MATLAB Engine Python API 不可用，请安装 MATLAB")
        except Exception as e:
            logger.error(f"MATLAB 引擎初始化失败: {e}")
            raise MatlabEngineError(f"MATLAB 引擎启动失败: {e}")

    @property
    def engine(self):
        """获取 MATLAB 引擎实例"""
        if self._engine is None:
            self._initialize_engine()
        return self._engine

    def get_supported_algorithms(self) -> list:
        """获取支持的算法列表"""
        return SUPPORTED_ALGORITHMS.copy()

    def is_algorithm_supported(self, algorithm_name: str) -> bool:
        """检查算法是否支持"""
        return algorithm_name.lower() in [a.lower() for a in SUPPORTED_ALGORITHMS]

    def apply_filter(
        self,
        input_audio_path: str,
        filter_type: str = "wiener",
        output_dir: Optional[str] = None
    ) -> str:
        """
        使用 apply_filter 统一入口进行降噪

        Parameters:
            input_audio_path: 输入音频路径
            filter_type: 滤波器类型 (none, wiener, wavelet, dl_onnx)
            output_dir: 输出目录 (可选)

        Returns:
            处理后音频的保存路径
        """
        filter_type = filter_type.lower()

        if filter_type not in ["none", "wiener", "wavelet", "dl_onnx"]:
            raise ValueError(f"不支持的 filter_type: {filter_type}")

        # 准备输出路径
        if output_dir is None:
            output_dir = tempfile.gettempdir()

        input_filename = Path(input_audio_path).stem
        output_filename = f"{input_filename}_denoised_{filter_type}.wav"
        output_path = os.path.join(output_dir, output_filename)

        # 转换为 MATLAB 兼容类型
        import matlab

        # 读取音频数据
        audio_data, fs = self.engine.audioread(input_audio_path)

        # 调用 apply_filter
        logger.info(f"调用 apply_filter (filter_type={filter_type})...")

        if filter_type == "dl_onnx":
            # ONNX 模式需要模型路径
            onnx_model_path = str(ONNX_MODELS_DIR / "denoiser.onnx")
            if not os.path.exists(onnx_model_path):
                raise FileNotFoundError(f"ONNX 模型不存在: {onnx_model_path}")

            audio_out = self.engine.apply_filter(
                audio_data, filter_type, fs, onnx_model_path, nargout=1
            )
        else:
            audio_out = self.engine.apply_filter(
                audio_data, filter_type, fs, "", nargout=1
            )

        # 保存结果
        self.engine.audiowrite(output_path, audio_out, fs, nargout=0)
        logger.info(f"降噪完成: {output_path}")

        return output_path

    def call_algorithm(
        self,
        input_audio_path: str,
        algorithm_name: str,
        output_dir: Optional[str] = None
    ) -> str:
        """
        通用算法调用入口

        Parameters:
            input_audio_path: 输入音频路径
            algorithm_name: 算法名称 (如 wienerFilter, spectralSubtraction)
            output_dir: 输出目录

        Returns:
            处理后音频的保存路径
        """
        algorithm_name = algorithm_name.lower()

        # 检查算法是否支持
        if not self.is_algorithm_supported(algorithm_name):
            raise ValueError(
                f"不支持的算法: {algorithm_name}. "
                f"支持的算法: {SUPPORTED_ALGORITHMS}"
            )

        # 准备输出路径
        if output_dir is None:
            output_dir = tempfile.gettempdir()

        input_filename = Path(input_audio_path).stem
        output_filename = f"{input_filename}_denoised_{algorithm_name}.wav"
        output_path = os.path.join(output_dir, output_filename)

        # 转换路径为 MATLAB 兼容格式
        input_path_matlab = input_audio_path.replace('\\', '/')
        output_path_matlab = output_path.replace('', '/')

        logger.info(f"调用算法: {algorithm_name}")

        # 特殊处理 apply_filter 统一入口
        if algorithm_name == "apply_filter" or algorithm_name not in ALGORITHM_FUNCTION_MAP:
            return self.apply_filter(input_audio_path, "wiener", output_dir)

        # 通用调用 (部分算法需要 noiseProfile 参数)
        matlab_func = ALGORITHM_FUNCTION_MAP[algorithm_name]
        import matlab

        # 调用 MATLAB 函数
        try:
            if matlab_func == "wienerFilter":
                noise_profile = []  # 空矩阵，自适应估计噪声
                fs = 16000
                self.engine.wienerFilter(
                    input_path_matlab, noise_profile, fs, output_path_matlab, nargout=0
                )

            elif matlab_func == "spectralSubtraction":
                noise_profile = []
                fs = 16000
                self.engine.spectralSubtraction(
                    input_path_matlab, noise_profile, output_path_matlab, fs, nargout=0
                )

            elif matlab_func == "spectralSubtractionSimple":
                self.engine.spectralSubtractionSimple(
                    input_path_matlab, output_path_matlab, nargout=0
                )

            elif matlab_func == "dlDenoisingBuiltin":
                self.engine.dlDenoisingBuiltin(
                    input_path_matlab, output_path_matlab, nargout=0
                )

            elif matlab_func == "dlDenoisingONNX":
                onnx_path = str(ONNX_MODELS_DIR / "denoiser.onnx")
                self.engine.dlDenoisingONNX(
                    input_path_matlab, fs, onnx_path, output_path_matlab, nargout=0
                )

            elif matlab_func == "waveletDenoising":
                self.engine.waveletDenoising(
                    input_path_matlab, 'NoiseThreshold', 0.5, nargout=0
                )
                # waveletDenoising 默认保存在同目录下
                default_output = input_audio_path.replace('.wav', '_denoised.wav')
                if os.path.exists(default_output):
                    shutil.move(default_output, output_path)

            else:
                raise ValueError(f"未实现的算法: {algorithm_name}")

        except Exception as e:
            logger.error(f"MATLAB 函数调用失败: {e}")
            raise MatlabEngineError(f"算法 {algorithm_name} 调用失败: {e}")

        # 验证输出文件
        if not os.path.exists(output_path):
            raise MatlabEngineError(f"算法执行后未生成输出文件: {output_path}")

        logger.info(f"降噪完成: {output_path}")
        return output_path

    def shutdown(self) -> None:
        """关闭 MATLAB 引擎"""
        if self._engine is not None:
            try:
                self._engine.quit()
                logger.info("MATLAB 引擎已关闭")
            except Exception as e:
                logger.warning(f"关闭 MATLAB 引擎时出错: {e}")
            finally:
                self._engine = None


# ================= 模块级函数 =================

def get_matlab_wrapper() -> MatlabWrapper:
    """获取 MATLAB 封装单例"""
    return MatlabWrapper()


def denoise_audio(
    input_path: str,
    algorithm: str = "apply_filter",
    output_dir: Optional[str] = None
) -> str:
    """
    模块级降噪函数

    Parameters:
        input_path: 输入音频路径
        algorithm: 算法名称
        output_dir: 输出目录

    Returns:
        处理后音频路径
    """
    wrapper = get_matlab_wrapper()
    return wrapper.call_algorithm(input_path, algorithm, output_dir)


# ================= 便捷调用 =================
if __name__ == "__main__":
    # 测试代码
    print("MATLAB Wrapper 模块")
    print(f"支持算法: {SUPPORTED_ALGORITHMS}")
    print(f"算法目录: {ALGORITHMS_DIR}")