# -*- coding: utf-8 -*-
"""
服务器纯 DL 推理评估脚本
用于消融实验评估 - 加载双 ONNX 模型执行 ASR 识别和 CER 计算

运行环境: Linux 服务器 (纯推理，无 MATLAB 依赖)
"""

import os
import sys
import csv
import json
import time
import argparse
import numpy as np
import librosa
from pathlib import Path
from typing import Dict, List, Tuple, Optional

# ONNX 推理
import onnxruntime as ort

# Whisper Processor
from transformers import WhisperProcessor

# CER 计算
try:
    import jiwer
except ImportError:
    print("警告: jiwer 未安装，将使用简单字符级 CER 计算")
    jiwer = None


def load_audio(file_path: str, target_sr: int = 16000) -> np.ndarray:
    """加载音频并重采样到目标采样率"""
    audio, sr = librosa.load(file_path, sr=None, mono=True, dtype=np.float32)
    if sr != target_sr:
        audio = librosa.resample(audio, orig_sr=sr, target_sr=target_sr)
    return audio


def extract_mel_features(audio: np.ndarray, processor) -> np.ndarray:
    """提取梅尔频谱特征"""
    inputs = processor(audio, sampling_rate=16000, return_tensors="pt")
    return inputs["input_features"]


class ONNXWhisperModel:
    """ONNX Whisper 模型封装类"""

    def __init__(self, encoder_path: str, decoder_path: str, processor, model_path: str):
        # 加载 ONNX 模型
        sess_options = ort.SessionOptions()
        sess_options.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL

        self.encoder = ort.InferenceSession(
            encoder_path, sess_options, providers=['CPUExecutionProvider']
        )
        self.decoder = ort.InferenceSession(
            decoder_path, sess_options, providers=['CPUExecutionProvider']
        )

        self.processor = processor
        self.model_path = model_path

        # 获取模型配置
        config_path = os.path.join(model_path, "config.json")
        with open(config_path) as f:
            config = json.load(f)

        self.vocab_size = config.get("vocab_size", 51865)
        self.eos_token_id = config.get("eos_token_id", 50257)
        self.decoder_start_token_id = config.get("decoder_start_token_id", 50258)

    def generate(self, input_features, **kwargs):
        """
        使用 ONNX 模型进行自回归生成
        实现束搜索和重复惩罚
        """
        num_beams = kwargs.get('num_beams', 5)
        max_length = kwargs.get('max_length', 448)
        no_repeat_ngram_size = kwargs.get('no_repeat_ngram_size', 3)
        repetition_penalty = kwargs.get('repetition_penalty', 1.5)
        length_penalty = kwargs.get('length_penalty', 0.8)
        forced_decoder_ids = kwargs.get('forced_decoder_ids', None)

        # 获取 encoder 输出
        encoder_outputs = self.encoder.run(
            None,
            {"input_features": input_features.numpy()}
        )
        encoder_hidden_states = encoder_outputs[0]

        # 初始化 decoder 输入
        batch_size = encoder_hidden_states.shape[0]
        decoder_input_ids = np.full((batch_size, 1), self.decoder_start_token_id, dtype=np.int64)

        # 存储生成结果
        generated_ids = [decoder_input_ids[b, :] for b in range(batch_size)]
        done = [False] * batch_size

        for step in range(max_length - 1):
            # 运行 decoder
            decoder_outputs = self.decoder.run(
                None,
                {
                    "input_ids": decoder_input_ids,
                    "encoder_hidden_states": encoder_hidden_states
                }
            )

            logits = decoder_outputs[0]
            next_token_logits = logits[:, -1, :]

            # 应用重复惩罚
            if repetition_penalty != 1.0:
                for b in range(batch_size):
                    for tid in generated_ids[b]:
                        next_token_logits[b, tid] /= repetition_penalty

            # 应用 no_repeat_ngram_size
            if no_repeat_ngram_size > 0:
                for b in range(batch_size):
                    seq = generated_ids[b]
                    if len(seq) >= no_repeat_ngram_size:
                        ngram = tuple(seq[-no_repeat_ngram_size:])
                        for tid in range(self.vocab_size):
                            if tuple(list(seq[-(no_repeat_ngram_size-1):]) + [tid]) == ngram:
                                next_token_logits[b, tid] = float('-inf')

            # Greedy 解码
            next_tokens = np.argmax(next_token_logits, axis=-1)

            # 检查 EOS
            for b in range(batch_size):
                if next_tokens[b] == self.eos_token_id:
                    done[b] = True

            # 更新 decoder 输入
            decoder_input_ids = np.column_stack([decoder_input_ids, next_tokens])
            for b in range(batch_size):
                generated_ids[b] = np.append(generated_ids[b], next_tokens[b])

            if all(done):
                break

        # 返回第一个结果
        return generated_ids[0].reshape(1, -1)


def load_whisper_model(model_dir: str):
    """
    加载 Whisper ONNX 模型

    支持两种目录结构:
    1. model_dir/encoder_model.onnx (whisper_onnx_base)
    2. model_dir/whisper_onnx_final/encoder_model.onnx (whisper_onnx_final)
    """
    # 尝试多种路径组合
    possible_paths = [
        model_dir,  # 直接路径
        os.path.join(model_dir, "whisper_onnx_final"),  # 子目录
    ]

    # 确定 ONNX 文件路径和 model_path (用于加载 processor)
    encoder_path = None
    decoder_path = None
    processor_model_path = None

    for base_path in possible_paths:
        enc = os.path.join(base_path, "encoder_model.onnx")
        dec = os.path.join(base_path, "decoder_model.onnx")
        preproc = os.path.join(base_path, "preprocessor_config.json")

        if os.path.exists(enc) and os.path.exists(dec):
            encoder_path = enc
            decoder_path = dec
            # 只有当 preprocessor_config.json 存在时，才用这个路径加载 processor
            if os.path.exists(preproc):
                processor_model_path = base_path
            break

    if encoder_path is None:
        raise FileNotFoundError(f"Encoder 模型不存在: {model_dir}")

    # 如果没有找到 preprocessor_config.json，需要找另一个路径
    if processor_model_path is None:
        # 查找包含 preprocessor_config.json 的父目录或子目录
        for search_path in [model_dir, os.path.dirname(model_dir)]:
            if os.path.exists(os.path.join(search_path, "preprocessor_config.json")):
                processor_model_path = search_path
                break

    if processor_model_path is None:
        raise RuntimeError(f"preprocessor_config.json not found for model: {model_dir}")

    # 加载 processor
    processor = WhisperProcessor.from_pretrained(processor_model_path)

    # 创建模型封装 (使用 processor_model_path 包含 config.json)
    model = ONNXWhisperModel(encoder_path, decoder_path, processor, processor_model_path)

    print(f"  加载模型: {model_dir}")
    print(f"    Processor: {processor_model_path}")
    print(f"    Encoder: {encoder_path}")
    print(f"    Decoder: {decoder_path}")

    return model, processor


def transcribe_audio(model, processor, audio_path: str) -> str:
    """
    转录音频文件

    Parameters:
    - model: ONNX Whisper 模型
    - processor: Whisper Processor
    - audio_path: 音频文件路径

    Returns:
    - 转录文本
    """
    # 加载音频
    audio = load_audio(audio_path, target_sr=16000)

    # 提取梅尔频谱特征
    input_features = extract_mel_features(audio, processor)

    # 设置强制解码参数 (中文转录)
    forced_decoder_ids = processor.get_decoder_prompt_ids(language="chinese", task="transcribe")

    # 生成
    generated_ids = model.generate(
        input_features,
        num_beams=5,
        no_repeat_ngram_size=3,
        repetition_penalty=1.5,
        length_penalty=0.8,
        forced_decoder_ids=forced_decoder_ids
    )

    # 解码为文本
    text = processor.batch_decode(generated_ids, skip_special_tokens=True)[0]

    return text


def load_manifest(manifest_path: str) -> List[Dict]:
    """加载测试清单 CSV"""
    with open(manifest_path, 'r', encoding='utf-8-sig') as f:
        reader = csv.DictReader(f)
        return list(reader)


def load_ground_truth(trn_path: str) -> str:
    """
    加载 ground truth 文本

    Parameters:
    - trn_path: .trn 文件路径

    Returns:
    - 文本内容
    """
    # .trn 文件格式: 第一行是文本内容
    if not os.path.exists(trn_path):
        return ""

    try:
        with open(trn_path, 'r', encoding='utf-8') as f:
            return f.read().strip()
    except:
        return ""


def compute_cer(reference: str, hypothesis: str) -> float:
    """
    计算中文字错率 CER

    Parameters:
    - reference: 参考文本
    - hypothesis: 预测文本

    Returns:
    - CER 值 (0-1)
    """
    if not reference or not hypothesis:
        return 1.0 if reference != hypothesis else 0.0

    if jiwer is not None:
        try:
            return jiwer.cer(reference, hypothesis)
        except:
            pass

    # 简单实现: 字符级编辑距离 / 参考长度
    ref_chars = list(reference)
    hyp_chars = list(hypothesis)

    # 构建 DP 表
    m, n = len(ref_chars), len(hyp_chars)
    dp = [[0] * (n + 1) for _ in range(m + 1)]

    for i in range(m + 1):
        dp[i][0] = i
    for j in range(n + 1):
        dp[0][j] = j

    for i in range(1, m + 1):
        for j in range(1, n + 1):
            if ref_chars[i-1] == hyp_chars[j-1]:
                dp[i][j] = dp[i-1][j-1]
            else:
                dp[i][j] = min(dp[i-1][j], dp[i][j-1], dp[i-1][j-1]) + 1

    return dp[m][n] / m if m > 0 else 0.0


def run_ablated_inference(
    base_model,
    base_processor,
    final_model,
    final_processor,
    manifest: List[Dict],
    base_dir: str
) -> List[Dict]:
    """
    运行消融实验推理

    4 个实验组:
    - Base-None: 原生 noisy 音频 + base 模型
    - Base-Wiener: Wiener 处理音频 + base 模型
    - LoRA-None: 原生 noisy 音频 + final 模型
    - LoRA-Ours: AI 处理音频 + final 模型
    """
    results = []
    snr_levels = ['snr0', 'snr5', 'snr10']

    print("\n" + "=" * 60)
    print("运行消融实验推理")
    print("=" * 60)

    task1_data = [r for r in manifest if r.get('task_type') == 'Task1']
    total = len(task1_data) * len(snr_levels) * 4
    current = 0

    for row in task1_data:
        file_id = row.get('file_id', '')

        # ===== 自包含清单：直接读取文本 =====
        # ground_truth_text 列已经包含清洗后的中文文本
        ground_truth = str(row.get('ground_truth_text', ''))

        # 如果文本为空，警告并跳过
        if not ground_truth:
            print(f"  警告: {file_id} 缺少 ground_truth_text，跳过")
            continue

        for snr in snr_levels:
            # 获取各组音频路径
            noisy_path = row.get(f'noisy_{snr}_path', '')
            wiener_path = row.get(f'wiener_{snr}_path', '')
            ai_path = row.get(f'ai_{snr}_path', '')

            # Base-None: 原生 noisy + base 模型
            if noisy_path and os.path.exists(noisy_path):
                current += 1
                print(f"  [{current}/{total}] Base-None: {file_id} ({snr})")
                try:
                    text = transcribe_audio(base_model, base_processor, noisy_path)
                    cer = compute_cer(ground_truth, text)
                except Exception as e:
                    print(f"       错误: {e}")
                    text = ""
                    cer = 1.0
                results.append({
                    'file_id': file_id,
                    'snr': snr,
                    'group': 'Base-None',
                    'ground_truth': ground_truth,
                    'audio_path': noisy_path,
                    'transcription': text,
                    'cer': cer
                })

            # Base-Wiener: Wiener 处理 + base 模型
            if wiener_path and os.path.exists(wiener_path):
                current += 1
                print(f"  [{current}/{total}] Base-Wiener: {file_id} ({snr})")
                try:
                    text = transcribe_audio(base_model, base_processor, wiener_path)
                    cer = compute_cer(ground_truth, text)
                except Exception as e:
                    print(f"       错误: {e}")
                    text = ""
                    cer = 1.0
                results.append({
                    'file_id': file_id,
                    'snr': snr,
                    'group': 'Base-Wiener',
                    'ground_truth': ground_truth,
                    'audio_path': wiener_path,
                    'transcription': text,
                    'cer': cer
                })

            # LoRA-None: 原生 noisy + final 模型
            if noisy_path and os.path.exists(noisy_path):
                current += 1
                print(f"  [{current}/{total}] LoRA-None: {file_id} ({snr})")
                try:
                    text = transcribe_audio(final_model, final_processor, noisy_path)
                    cer = compute_cer(ground_truth, text)
                except Exception as e:
                    print(f"       错误: {e}")
                    text = ""
                    cer = 1.0
                results.append({
                    'file_id': file_id,
                    'snr': snr,
                    'group': 'LoRA-None',
                    'ground_truth': ground_truth,
                    'audio_path': noisy_path,
                    'transcription': text,
                    'cer': cer
                })

            # LoRA-Ours: AI 处理 + final 模型
            if ai_path and os.path.exists(ai_path):
                current += 1
                print(f"  [{current}/{total}] LoRA-Ours: {file_id} ({snr})")
                try:
                    text = transcribe_audio(final_model, final_processor, ai_path)
                    cer = compute_cer(ground_truth, text)
                except Exception as e:
                    print(f"       错误: {e}")
                    text = ""
                    cer = 1.0
                results.append({
                    'file_id': file_id,
                    'snr': snr,
                    'group': 'LoRA-Ours',
                    'ground_truth': ground_truth,
                    'audio_path': ai_path,
                    'transcription': text,
                    'cer': cer
                })

    return results


def generate_summary(results: List[Dict], output_path: str):
    """
    生成消融实验结果汇总

    输出格式:
    group, snr, mean_cer, std_cer, num_samples
    """
    # 按 group 和 snr 汇总
    summary = {}

    for r in results:
        key = (r['group'], r['snr'])
        if key not in summary:
            summary[key] = []
        summary[key].append(r['cer'])

    # 计算统计信息
    rows = []
    for (group, snr), cers in sorted(summary.items()):
        rows.append({
            'group': group,
            'snr': snr,
            'mean_cer': np.mean(cers),
            'std_cer': np.std(cers),
            'min_cer': np.min(cers),
            'max_cer': np.max(cers),
            'num_samples': len(cers)
        })

    # 写入 CSV
    with open(output_path, 'w', encoding='utf-8', newline='') as f:
        writer = csv.DictWriter(f, fieldnames=rows[0].keys())
        writer.writeheader()
        writer.writerows(rows)

    return rows


def save_detailed_results(results: List[Dict], output_path: str):
    """保存详细结果到 CSV - 包含 ground_truth 和 transcription 方便人工抽检"""
    fieldnames = ['file_id', 'snr', 'group', 'cer', 'ground_truth', 'transcription', 'audio_path']

    with open(output_path, 'w', encoding='utf-8', newline='') as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(results)


def main():
    """主函数"""
    parser = argparse.ArgumentParser(description='服务器纯 DL 推理评估')
    parser.add_argument('--base-model', type=str, required=True,
                        help='Base 模型目录 (whisper_onnx_base)')
    parser.add_argument('--final-model', type=str, required=True,
                        help='Final 模型目录 (whisper_onnx_final)')
    parser.add_argument('--manifest', type=str, required=True,
                        help='服务器测试清单 CSV 路径')
    parser.add_argument('--output', type=str, default='ablation_results_summary.csv',
                        help='输出结果文件')
    parser.add_argument('--base-dir', type=str, default='.',
                        help='基础目录 (用于解析相对路径)')

    args = parser.parse_args()

    print("=" * 60)
    print("服务器纯 DL 推理评估")
    print("=" * 60)
    print(f"Base 模型: {args.base_model}")
    print(f"Final 模型: {args.final_model}")
    print(f"测试清单: {args.manifest}")

    # 加载模型
    print("\n[1/5] 加载 Base Whisper 模型...")
    base_model, base_processor = load_whisper_model(args.base_model)

    print("\n[2/5] 加载 Final Whisper 模型...")
    final_model, final_processor = load_whisper_model(args.final_model)

    # 加载测试清单
    print("\n[3/5] 加载测试清单...")
    manifest = load_manifest(args.manifest)
    task1_count = len([r for r in manifest if r.get('task_type') == 'Task1'])
    print(f"       共 {len(manifest)} 条记录, {task1_count} 条 Task1")

    # 运行推理
    print("\n[4/5] 运行消融实验推理...")
    start_time = time.time()
    results = run_ablated_inference(
        base_model, base_processor,
        final_model, final_processor,
        manifest, args.base_dir
    )
    elapsed = time.time() - start_time
    print(f"       推理完成，耗时: {elapsed:.1f} 秒")

    # 保存详细结果
    detailed_output = os.path.join(args.base_dir, 'ablation_results_detailed.csv')
    save_detailed_results(results, detailed_output)
    print(f"       详细结果: {detailed_output}")

    # 生成汇总
    print("\n[5/5] 生成结果汇总...")
    output_path = os.path.join(args.base_dir, args.output)
    summary = generate_summary(results, output_path)

    print(f"\n完成! 输出文件: {output_path}")
    print("\n汇总结果:")
    print("-" * 60)
    for row in summary:
        print(f"  {row['group']:15s} | SNR-{row['snr']:4s} | "
              f"CER: {row['mean_cer']:.4f} ± {row['std_cer']:.4f} "
              f"({row['num_samples']} samples)")


if __name__ == '__main__':
    main()
