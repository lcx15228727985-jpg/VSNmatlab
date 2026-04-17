# -*- coding: utf-8 -*-
"""
================================================================================
MUSAN 噪声混合测试集生成脚本
================================================================================
功能：
    - 读取干净语音音频
    - 随机混合 MUSAN 噪声
    - 生成不同 SNR 级别的带噪测试集

依赖：
    - librosa
    - soundfile
    - numpy

作者：Claude Code
日期：2026-04-02

使用说明:
    需要提供干净语音文件放入 test_audio 文件夹
    如果没有，会自动生成合成测试音频
================================================================================
"""

import os
import random
import numpy as np
import librosa
import soundfile as sf
from typing import List, Tuple


def generate_test_audio(duration: float = 3.0, sr: int = 16000) -> np.ndarray:
    """
    生成合成测试音频 (模拟中文语音)

    参数:
        duration: 时长 (秒)
        sr: 采样率

    返回:
        合成的音频信号
    """
    t = np.linspace(0, duration, int(sr * duration))
    # 模拟基频 100-200Hz
    f0 = random.uniform(100, 200)
    # 谐波叠加
    audio = np.sin(2 * np.pi * f0 * t)
    audio += 0.5 * np.sin(2 * np.pi * f0 * 2 * t)
    audio += 0.3 * np.sin(2 * np.pi * f0 * 3 * t)
    # 添加一些调制模拟语句间的停顿
    envelope = np.exp(-0.5 * ((t - duration/2) / (duration/4))**2)
    audio = audio * envelope
    # 添加少量随机噪声模拟环境
    audio += np.random.normal(0, 0.02, len(audio))
    # 归一化
    audio = audio / (np.max(np.abs(audio)) + 1e-8) * 0.8
    return audio.astype(np.float32)


def generate_white_noise(duration: float = 3.0, sr: int = 16000) -> np.ndarray:
    """生成白噪声"""
    return np.random.normal(0, 0.1, int(sr * duration)).astype(np.float32)


def calculate_noise_power(noise: np.ndarray) -> float:
    """
    计算噪声信号的功率

    参数:
        noise: 噪声波形

    返回:
        噪声功率 (float)
    """
    return np.mean(noise ** 2)


def mix_audio_with_noise(
    clean_audio: np.ndarray,
    noise_audio: np.ndarray,
    snr: float
) -> Tuple[np.ndarray, np.ndarray]:
    """
    根据指定 SNR 将噪声混合到干净语音中

    参数:
        clean_audio: 干净语音信号
        noise_audio: 噪声信号
        snr: 目标信噪比 (dB)

    返回:
        mixed_audio: 混合后的音频
        noise_scaled: 缩放后的噪声
    """
    # 计算干净语音功率
    clean_power = np.mean(clean_audio ** 2)

    # 根据 SNR 计算所需噪声功率: SNR = 10 * log10(P_signal / P_noise)
    # => P_noise = P_signal / (10^(SNR/10))
    target_noise_power = clean_power / (10 ** (snr / 10.0))

    # 计算当前噪声功率
    current_noise_power = calculate_noise_power(noise_audio)

    # 计算缩放因子
    if current_noise_power > 0:
        scale_factor = np.sqrt(target_noise_power / current_noise_power)
    else:
        scale_factor = 0

    # 缩放噪声
    noise_scaled = noise_audio * scale_factor

    # 混合
    mixed_audio = clean_audio + noise_scaled

    return mixed_audio, noise_scaled


def prevent_clipping(audio: np.ndarray, max_amplitude: float = 0.99) -> np.ndarray:
    """
    防止音频爆音 (Clipping)
    如果音频振幅超过 max_amplitude，则进行归一化

    参数:
        audio: 输入音频
        max_amplitude: 最大允许振幅 (默认 0.99)

    返回:
        处理后的音频
    """
    max_val = np.max(np.abs(audio))
    if max_val > max_amplitude:
        # 归一化到 max_amplitude
        audio = audio * (max_amplitude / max_val)
    return audio


def prepare_noise(
    noise_audio: np.ndarray,
    target_length: int
) -> np.ndarray:
    """
    准备噪声：根据目标长度进行截断或循环拼接

    参数:
        noise_audio: 原始噪声信号
        target_length: 目标长度（采样点数）

    返回:
        处理后的噪声信号
    """
    noise_length = len(noise_audio)

    if noise_length < target_length:
        # 循环拼接噪声直到达到目标长度
        repeats = int(np.ceil(target_length / noise_length))
        noise_audio = np.tile(noise_audio, repeats)

    # 截断到目标长度
    return noise_audio[:target_length]


def get_random_noise_file(noise_dir: str) -> str:
    """
    从噪声目录中随机选择一个噪声文件

    参数:
        noise_dir: 噪声目录路径

    Returns:
        噪声文件路径
    """
    # 收集所有 wav 文件
    noise_files = []
    for root, dirs, files in os.walk(noise_dir):
        for file in files:
            if file.lower().endswith('.wav'):
                noise_files.append(os.path.join(root, file))

    if not noise_files:
        raise ValueError(f"在目录 {noise_dir} 中未找到任何 .wav 文件")

    return random.choice(noise_files)


def generate_noisy_testset(
    clean_audio_dir: str,
    noise_dir: str,
    output_dir: str,
    snr_list: List[int] = [0, 5, 10, 15, 20],
    max_amplitude: float = 0.99,
    seed: int = 42
):
    """
    生成带噪测试集

    参数:
        clean_audio_dir: 干净音频目录路径
        noise_dir: MUSAN 噪声目录路径
        output_dir: 输出目录路径
        snr_list: SNR 列表 (dB)
        max_amplitude: 最大振幅阈值，防止爆音
        seed: 随机种子
    """
    # 设置随机种子
    random.seed(seed)
    np.random.seed(seed)

    # 确保输出目录存在
    os.makedirs(output_dir, exist_ok=True)

    # 获取所有干净音频文件
    clean_files = []
    for file in os.listdir(clean_audio_dir):
        if file.lower().endswith('.wav'):
            clean_files.append(os.path.join(clean_audio_dir, file))

    if not clean_files:
        raise ValueError(f"在目录 {clean_audio_dir} 中未找到任何 .wav 文件")

    print(f"找到 {len(clean_files)} 个干净音频文件")
    print(f"将使用 SNR 级别: {snr_list}")
    print(f"输出目录: {output_dir}")
    print("-" * 60)

    # 统计
    total_generated = 0

    # 遍历每个干净音频
    for clean_file in clean_files:
        clean_filename = os.path.basename(clean_file)
        base_name = os.path.splitext(clean_filename)[0]

        print(f"处理: {clean_filename}")

        # 读取干净音频
        clean_audio, sr = librosa.load(clean_file, sr=None, mono=True)
        print(f"  采样率: {sr}Hz, 时长: {len(clean_audio)/sr:.2f}s")

        # 对每个 SNR 级别生成带噪音频
        for snr in snr_list:
            # 随机选择一个噪声文件
            noise_file = get_random_noise_file(noise_dir)

            # 读取噪声
            noise_audio, _ = librosa.load(noise_file, sr=sr, mono=True)

            # 准备噪声长度
            noise_prepared = prepare_noise(noise_audio, len(clean_audio))

            # 混合音频
            mixed_audio, noise_scaled = mix_audio_with_noise(
                clean_audio, noise_prepared, snr
            )

            # 防止爆音
            mixed_audio = prevent_clipping(mixed_audio, max_amplitude)

            # 保存
            output_filename = f"{base_name}_snr{snr}.wav"
            output_path = os.path.join(output_dir, output_filename)
            sf.write(output_path, mixed_audio, sr)

            total_generated += 1
            print(f"  [SNR={snr}dB] -> {output_filename}")

    print("-" * 60)
    print(f"完成! 共生成 {total_generated} 个带噪音频文件")
    print(f"输出位置: {output_dir}")


# =============================================================================
# 主程序入口
# =============================================================================

def main():
    """
    主函数：生成合成测试集
    当没有真实音频时，自动生成合成测试音频和噪声
    """
    # 工作目录
    script_dir = os.path.dirname(os.path.abspath(__file__))
    output_base = os.path.join(script_dir, "test_dataset")
    os.makedirs(output_base, exist_ok=True)

    # 配置
    clean_dir = os.path.join(output_base, "clean")
    noise_dir = os.path.join(output_base, "noise")
    output_dir = os.path.join(output_base, "noisy")
    os.makedirs(clean_dir, exist_ok=True)
    os.makedirs(noise_dir, exist_ok=True)

    print("=" * 60)
    print("MUSAN 噪声混合测试集生成器")
    print("=" * 60)
    print(f"输出目录: {output_base}")

    # 1. 生成合成干净语音 (如果没有)
    clean_files = [f for f in os.listdir(clean_dir) if f.endswith('.wav')]
    if len(clean_files) < 5:
        print("\n[1/3] 生成合成干净语音...")
        for i in range(10):
            audio = generate_test_audio(duration=random.uniform(2.0, 4.0))
            sf.write(os.path.join(clean_dir, f"speech_{i:02d}.wav"), audio, 16000)
        print(f"      生成 10 个合成语音文件")

    # 2. 生成合成噪声 (如果没有)
    noise_files = [f for f in os.listdir(noise_dir) if f.endswith('.wav')]
    if len(noise_files) < 3:
        print("\n[2/3] 生成合成噪声...")
        # 白噪声
        noise_white = generate_white_noise(duration=5.0)
        sf.write(os.path.join(noise_dir, "white_noise.wav"), noise_white, 16000)
        # 粉红噪声
        noise_pink = np.cumsum(np.random.randn(80000)) * 0.01
        noise_pink = noise_pink / (np.max(np.abs(noise_pink)) + 1e-8) * 0.3
        sf.write(os.path.join(noise_dir, "pink_noise.wav"), noise_pink[:80000], 16000)
        # 布朗噪声
        noise_brown = np.cumsum(np.random.randn(80000)) * 0.02
        noise_brown = noise_brown / (np.max(np.abs(noise_brown)) + 1e-8) * 0.3
        sf.write(os.path.join(noise_dir, "brown_noise.wav"), noise_brown[:80000], 16000)
        print(f"      生成 3 种噪声文件")

    # 3. 混合生成带噪测试集
    print("\n[3/3] 混合生成带噪测试集...")
    generate_noisy_testset(
        clean_audio_dir=clean_dir,
        noise_dir=noise_dir,
        output_dir=output_dir,
        snr_list=[0, 5, 10, 15, 20],
        max_amplitude=0.99,
        seed=42
    )

    print("\n" + "=" * 60)
    print("测试集生成完成!")
    print(f"位置: {output_dir}")
    print("=" * 60)


if __name__ == "__main__":
    main()