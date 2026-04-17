import os
import csv

# ================= 1. 路径配置 =================
# 你 MATLAB 处理完的音频文件夹
ENHANCED_DIR = r"D:\MATLABsys\Dataset\thchs30_noisy_mixed\train"

# 🚀 关键新增：指向 THCHS-30 真正的核心数据目录（请核对这个路径是否正确）
ORIGINAL_DATA_DIR = r"D:\MATLABsys\Dataset\data_thchs30\data_thchs30\data"

# 输出的 CSV 依然放在音频文件夹内
CSV_OUT = os.path.join(ENHANCED_DIR, "metadata.csv")


# ================= 2. 核心解析逻辑 =================
def create_metadata():
    if not os.path.exists(ENHANCED_DIR):
        print(f"❌ 错误: 找不到文件夹 {ENHANCED_DIR}")
        return
    if not os.path.exists(ORIGINAL_DATA_DIR):
        print(f"❌ 错误: 找不到真正的标签目录 {ORIGINAL_DATA_DIR}")
        return

    print("🔍 正在扫描音频并从原始 data 目录提取纯中文字幕...")

    with open(CSV_OUT, mode='w', newline='', encoding='utf-8') as f:
        writer = csv.writer(f)
        writer.writerow(["file_name", "text"])

        valid_count = 0
        missing_count = 0

        for file in os.listdir(ENHANCED_DIR):
            if file.endswith(".wav"):
                # 🚀 核心修改：去真正的 data 目录里找对应的 .trn 文件
                real_trn_path = os.path.join(ORIGINAL_DATA_DIR, file + ".trn")

                if os.path.exists(real_trn_path):
                    try:
                        with open(real_trn_path, 'r', encoding='utf-8') as trn_f:
                            lines = trn_f.readlines()
                            if lines:
                                # 提取第一行的中文，去掉空格和换行符
                                # 例: "绿 是 阳春" -> "绿是阳春"
                                text = lines[0].strip().replace(" ", "")

                                writer.writerow([file, text])
                                valid_count += 1
                    except Exception as e:
                        print(f"⚠️ 解析 {real_trn_path} 时出错: {e}")
                else:
                    missing_count += 1

    print("\n=========================================")
    print(f"🎉 修复版 metadata.csv 生成完毕！")
    print(f"✅ 成功提取了 {valid_count} 条【纯中文】数据。")
    if missing_count > 0:
        print(f"⚠️ 有 {missing_count} 个音频没找到对应的真实标签。")
    print("=========================================")


if __name__ == "__main__":
    create_metadata()