import os
import random
import pandas as pd
from tqdm import tqdm
import soundfile as sf
import numpy as np
import shutil
import librosa

# ================= 配置区 =================
BASE_DIR = r"D:\MATLABsys\Dataset"
THCHS_TEST_DIR = os.path.join(BASE_DIR, r"data_thchs30\data_thchs30\test")
MUSAN_DIR = os.path.join(BASE_DIR, r"musan\musan")
OUTPUT_DIR = os.path.join(BASE_DIR, "Ablation_Test_Suite")

TASK1_DIR = os.path.join(OUTPUT_DIR, "Task1_Chinese_ASR")
os.makedirs(os.path.join(TASK1_DIR, "clean"), exist_ok=True)
for snr in [0, 5, 10]:
    os.makedirs(os.path.join(TASK1_DIR, f"noisy_snr{snr}"), exist_ok=True)

# ================= 核心工具函数 =================

def read_clean_trn(wav_path):
    """递归读取 trn 文件直到获取真正的中文文本"""
    trn_path_1 = wav_path + ".trn"
    trn_path_2 = wav_path.replace(".wav", ".trn")

    # 检查多个可能的 trn 文件位置
    possible_trn_paths = [
        trn_path_1,
        trn_path_2,
        os.path.join(THCHS_TEST_DIR, os.path.basename(wav_path) + ".trn"),
    ]

    trn_path = None
    for p in possible_trn_paths:
        if os.path.exists(p):
            trn_path = p
            break

    if trn_path is None:
        return None

    with open(trn_path, 'r', encoding='utf-8') as f:
        first_line = f.readline().strip()

        # 检查第一行是否为另一个 trn 文件路径引用
        if first_line.endswith('.trn'):
            # 递归读取真正的文本
            return read_clean_trn_recursive(first_line)
        else:
            # 第一行直接就是文本，去除空格
            return first_line.replace(" ", "").strip()

def read_clean_trn_recursive(trn_path):
    """递归读取 trn 文件，处理路径引用链"""
    # 尝试多种路径解析方式
    possible_paths = [
        trn_path,
        os.path.join(THCHS_TEST_DIR, trn_path),
        os.path.join(THCHS_TEST_DIR, "..", trn_path.replace("../", "")),
        os.path.join(BASE_DIR, "data_thchs30", "data_thchs30", "data", os.path.basename(trn_path)),
    ]

    actual_path = None
    for p in possible_paths:
        if os.path.exists(p):
            actual_path = p
            break

    if actual_path is None:
        return None

    with open(actual_path, 'r', encoding='utf-8') as f:
        first_line = f.readline().strip()

        # 如果还是路径引用，继续递归
        if first_line.endswith('.trn'):
            return read_clean_trn_recursive(first_line)
        else:
            return first_line.replace(" ", "").strip()

def add_noise(clean_wav_path, noise_wav_path, snr_db, output_path):
    clean, sr_c = librosa.load(clean_wav_path, sr=16000)
    noise, sr_n = librosa.load(noise_wav_path, sr=16000)

    if len(clean.shape) > 1: clean = clean[:, 0]
    if len(noise.shape) > 1: noise = noise[:, 0]

    if len(noise) < len(clean):
        repeats = int(np.ceil(len(clean) / len(noise)))
        noise = np.tile(noise, repeats)
    noise = noise[:len(clean)]

    p_clean = np.mean(clean ** 2)
    p_noise = np.mean(noise ** 2)
    if p_noise == 0: p_noise = 1e-10

    scale = np.sqrt(p_clean / (10 ** (snr_db / 10) * p_noise))
    noisy = clean + noise * scale

    max_val = np.max(np.abs(noisy))
    if max_val > 1.0:
        noisy = noisy / max_val * 0.99

    sf.write(output_path, noisy, 16000)

# ================= 主逻辑 =================

def main():
    print("===================================================")
    print("🚀 开始构建带真实文本的测试集清单...")

    all_wavs = [f for f in os.listdir(THCHS_TEST_DIR) if f.endswith('.wav')]
    random.seed(42)
    selected_wavs = random.sample(all_wavs, min(50, len(all_wavs)))

    noise_files = []
    for root, _, files in os.walk(MUSAN_DIR):
        for f in files:
            if f.endswith('.wav'):
                noise_files.append(os.path.join(root, f))

    records = []

    print(f"正在处理 {len(selected_wavs)} 个音频文件...")
    for wav_file in tqdm(selected_wavs):
        src_clean_path = os.path.join(THCHS_TEST_DIR, wav_file)

        ground_truth = read_clean_trn(src_clean_path)
        if ground_truth is None:
            continue

        dst_clean_path = os.path.join(TASK1_DIR, "clean", wav_file)
        shutil.copy2(src_clean_path, dst_clean_path)

        noise_path = random.choice(noise_files)

        row_data = {
            'task_type': 'Task1',
            'file_id': wav_file,
            'clean_path': dst_clean_path,
            'ground_truth_text': ground_truth
        }

        for snr in [0, 5, 10]:
            noisy_out = os.path.join(TASK1_DIR, f"noisy_snr{snr}", wav_file)
            add_noise(dst_clean_path, noise_path, snr, noisy_out)
            row_data[f'noisy_snr{snr}_path'] = noisy_out

        records.append(row_data)

    manifest_path = os.path.join(OUTPUT_DIR, "test_manifest.csv")
    df = pd.DataFrame(records)
    df.to_csv(manifest_path, index=False, encoding='utf-8-sig')

    print(f"\n🎉 基础测试清单已生成: {manifest_path}")
    print("===================================================")

if __name__ == "__main__":
    main()
