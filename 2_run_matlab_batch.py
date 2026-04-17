import os
import pandas as pd

# ================= 配置区 =================
BASE_DIR = r"D:\MATLABsys\Dataset\Ablation_Test_Suite"
INPUT_MANIFEST = os.path.join(BASE_DIR, "test_manifest.csv")
OUTPUT_MANIFEST = os.path.join(BASE_DIR, "test_manifest_server_final.csv")


def build_csv():
    print("🚀 开始构建最终服务器 CSV 清单...")
    df = pd.read_csv(INPUT_MANIFEST)

    for index, row in df.iterrows():
        file_id = row['file_id']
        file_base = file_id.replace('.wav', '')

        for snr in ['snr0', 'snr5', 'snr10']:
            # 依据 MATLAB 脚本的严格命名规则，推导生成文件的绝对路径
            df.at[index, f'spectral_{snr}_path'] = os.path.join(BASE_DIR, 'processed_spectral',
                                                                f"{file_base}_{snr}_spectral.wav")
            df.at[index, f'wiener_{snr}_path'] = os.path.join(BASE_DIR, 'processed_wiener',
                                                              f"{file_base}_{snr}_wiener.wav")
            df.at[index, f'wavelet_{snr}_path'] = os.path.join(BASE_DIR, 'processed_wavelet',
                                                               f"{file_base}_{snr}_wavelet.wav")
            df.at[index, f'ai_{snr}_path'] = os.path.join(BASE_DIR, 'processed_ai', f"{file_base}_{snr}_ai.wav")

    df.to_csv(OUTPUT_MANIFEST, index=False, encoding='utf-8-sig')
    print(f"🎉 成功！最终清单已生成: {OUTPUT_MANIFEST}")
    print("💡 现在你可以把整个 Dataset 打包上传服务器，运行推理脚本了！")


if __name__ == "__main__":
    build_csv()