import os
import pandas as pd
import soundfile as sf
import numpy as np
import matlab.engine
from tqdm import tqdm

# ================= 配置区 =================
BASE_DIR = r"D:\MATLABsys\Dataset\Ablation_Test_Suite"
ALGO_DIR = r"D:\MATLABsys\VSN\algorithms"

INPUT_MANIFEST = os.path.join(BASE_DIR, "test_manifest.csv")
OUTPUT_MANIFEST = os.path.join(BASE_DIR, "test_manifest_server.csv")

DIR_WIENER = os.path.join(BASE_DIR, "processed_wiener")
DIR_AI = os.path.join(BASE_DIR, "processed_ai")

os.makedirs(DIR_WIENER, exist_ok=True)
os.makedirs(DIR_AI, exist_ok=True)

# ================= 核心函数 =================

def clean_trn_text(clean_audio_path):
    """读取并清洗 THCHS-30 的 .trn 文件文本"""
    trn_path_1 = clean_audio_path + ".trn"
    trn_path_2 = clean_audio_path.replace(".wav", ".trn")

    trn_path = trn_path_1 if os.path.exists(trn_path_1) else trn_path_2

    if not os.path.exists(trn_path):
        return "文本缺失"

    with open(trn_path, 'r', encoding='utf-8') as f:
        first_line = f.readline()
        clean_text = first_line.replace(" ", "").strip()
        return clean_text

def run_batch():
    print("===================================================")
    print("🚀 开始本地数据集制备与 MATLAB 批量滤波 (自包含模式)")
    print("===================================================")

    print("[1/3] 正在唤醒 MATLAB 引擎...")
    eng = matlab.engine.start_matlab()
    eng.addpath(ALGO_DIR, nargout=0)
    print("✅ MATLAB 引擎就绪！")

    df = pd.read_csv(INPUT_MANIFEST)
    df_task1 = df[df['task_type'] == 'Task1'].copy()
    print(f"✅ 找到 {len(df_task1)} 条 Task1 测试记录，准备批量处理...")

    new_rows = []

    for index, row in tqdm(df_task1.iterrows(), total=len(df_task1), desc="[2/3] 批量预处理进度"):
        clean_path = row['clean_path']
        file_id = row['file_id']

        real_text = clean_trn_text(clean_path)
        row['ground_truth_text'] = real_text

        for snr in ['snr0', 'snr5', 'snr10']:
            noisy_col = f'noisy_{snr}_path'
            noisy_audio_path = row[noisy_col]

            # 增加类型检查，防止 NaN 导致错误
            if not isinstance(noisy_audio_path, str) or not os.path.exists(noisy_audio_path):
                continue

            audio_data, fs = sf.read(noisy_audio_path)
            if len(audio_data.shape) > 1:
                audio_data = audio_data[:, 0]

            mat_audio = matlab.double(audio_data.tolist())

            # ---------------------------------------------------------
            # 1. 执行 Wiener 滤波
            # ---------------------------------------------------------
            wiener_out_name = f"{file_id.replace('.wav', '')}_{snr}_wiener.wav"
            wiener_out_path = os.path.join(DIR_WIENER, wiener_out_name)
            
            # 提取前 0.25 秒的音频作为环境噪声特征 (noiseProfile)
            noise_len = min(int(0.25 * fs), len(audio_data))
            noise_profile = matlab.double(audio_data[:noise_len].tolist())
            
            # 直接调用原函数写入文件，nargout=0
            eng.wienerFilter(mat_audio, noise_profile, float(fs), wiener_out_path, nargout=0)
            
            row[f'wiener_{snr}_path'] = wiener_out_path

            # ---------------------------------------------------------
            # 2. 执行 AI 深度降噪
            # ---------------------------------------------------------
            ai_out_name = f"{file_id.replace('.wav', '')}_{snr}_ai.wav"
            ai_out_path = os.path.join(DIR_AI, ai_out_name)
            
            # 直接调用原函数写入文件，nargout=0
            eng.dlDenoisingBuiltin(mat_audio, float(fs), ai_out_path, nargout=0)
            
            row[f'ai_{snr}_path'] = ai_out_path

        new_rows.append(row)

    print("\n[3/3] 正在生成服务器专用测试清单...")
    df_server = pd.DataFrame(new_rows)
    df_server.to_csv(OUTPUT_MANIFEST, index=False, encoding='utf-8-sig')

    print("===================================================")
    print(f"🎉 全部完成！服务器专用清单已保存至: {OUTPUT_MANIFEST}")
    print("===================================================")

    eng.quit()

if __name__ == "__main__":
    run_batch()