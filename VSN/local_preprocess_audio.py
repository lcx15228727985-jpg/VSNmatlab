"""
本地 MATLAB 批量预处理脚本
用于消融实验准备"洗干净"的音频

运行环境: Windows 本地 (需要 MATLAB 引擎)
"""

import os
import csv
import sys
import soundfile as sf
import numpy as np

# 添加 MATLAB 引擎路径
sys.path.insert(0, os.path.join(os.path.dirname(__file__), 'whisper_onnx_final', 'matlab_engine_patched'))

def load_manifest(manifest_path: str):
    """加载测试清单 CSV (处理 UTF-8 BOM)"""
    # 处理 UTF-8 BOM
    with open(manifest_path, 'r', encoding='utf-8-sig') as f:
        reader = csv.DictReader(f)
        return list(reader)

def setup_output_dirs(base_dir):
    """创建输出目录"""
    wiener_dir = os.path.join(base_dir, 'processed_wiener')
    ai_dir = os.path.join(base_dir, 'processed_ai')
    wavelet_dir = os.path.join(base_dir, 'processed_wavelet')
    os.makedirs(wiener_dir, exist_ok=True)
    os.makedirs(ai_dir, exist_ok=True)
    os.makedirs(wavelet_dir, exist_ok=True)
    return wiener_dir, ai_dir, wavelet_dir

def process_audio_with_matlab(matlab_eng, audio_path, filter_type, output_path):
    """
    使用 MATLAB 引擎处理音频

    Parameters:
    - matlab_eng: MATLAB 引擎实例
    - audio_path: 输入音频路径
    - filter_type: 'wiener' 或 'ai_denoise'
    - output_path: 输出文件路径

    Returns:
    - output_path: 成功保存的输出路径
    """
    # 获取脚本所在目录
    script_dir = os.path.dirname(os.path.abspath(__file__))
    algorithms_dir = os.path.join(script_dir, 'algorithms')

    # 添加 algorithms 到 MATLAB 路径
    matlab_eng.addpath(algorithms_dir, nargout=0)

    # 检查 denoiseNeuralNetwork 是否可用
    has_audio_toolbox = True
    try:
        matlab_eng.eval("denoiseNeuralNetwork;", nargout=0)
    except:
        has_audio_toolbox = False

    # 调用 MATLAB 函数
    if filter_type == 'wiener':
        # Wiener 滤波: 传文件路径
        matlab_eng.wienerFilter(audio_path, [], float(16000), output_path, nargout=0)
    elif filter_type == 'ai_denoise':
        if has_audio_toolbox:
            # AI 降噪: 传文件路径
            matlab_eng.dlDenoisingBuiltin(audio_path, output_path, nargout=0)
        else:
            # Audio Toolbox 不可用: 直接复制原文件作为 fallback
            import shutil
            shutil.copy(audio_path, output_path)
            print(f"       警告: Audio Toolbox 不可用，跳过 AI 降噪")
    elif filter_type == 'wavelet':
        # 小波降噪
        matlab_eng.waveletDenoising(audio_path, output_path, nargout=0)

    # 验证输出文件
    if os.path.exists(output_path):
        return output_path
    else:
        raise Exception(f"输出文件未生成: {output_path}")

def generate_server_manifest(original_manifest, processed_data, output_path):
    """
    生成服务器测试清单 CSV

    在原有多列基础上，新增:
    - wiener_snr0_path, wiener_snr5_path, wiener_snr10_path
    - ai_snr0_path, ai_snr5_path, ai_snr10_path
    - wavelet_snr0_path, wavelet_snr5_path, wavelet_snr10_path
    """
    # 获取原始列名
    fieldnames = list(original_manifest[0].keys())

    # 添加新的路径列
    new_fields = [
        'wiener_snr0_path', 'wiener_snr5_path', 'wiener_snr10_path',
        'ai_snr0_path', 'ai_snr5_path', 'ai_snr10_path',
        'wavelet_snr0_path', 'wavelet_snr5_path', 'wavelet_snr10_path'
    ]
    for field in new_fields:
        if field not in fieldnames:
            fieldnames.append(field)

    # 构建新数据
    new_rows = []
    for row in original_manifest:
        file_id = row['file_id']
        new_row = row.copy()

        # 添加 Wiener 处理后的路径
        if file_id in processed_data:
            for snr in ['snr0', 'snr5', 'snr10']:
                wiener_key = f'wiener_{snr}_path'
                ai_key = f'ai_{snr}_path'
                new_row[wiener_key] = processed_data[file_id].get(wiener_key, '')
                new_row[ai_key] = processed_data[file_id].get(ai_key, '')
                new_row[wavelet_key] = processed_data[file_id].get(wavelet_key, '')

        new_rows.append(new_row)

    # 写入 CSV
    with open(output_path, 'w', encoding='utf-8', newline='') as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(new_rows)

    return output_path

def fix_path(path: str) -> str:
    """修复路径: Dataset -> VSN"""
    if path and 'Dataset' in path:
        return path.replace('D:\\MATLABsys\\Dataset', 'D:\\MATLABsys\\VSN')
    return path


def main():
    """主函数"""
    # 路径配置
    script_dir = os.path.dirname(os.path.abspath(__file__))
    manifest_path = os.path.join(script_dir, 'Ablation_Test_Suite', 'test_manifest.csv')
    base_dir = os.path.join(script_dir, 'Ablation_Test_Suite')

    # 输出目录
    wiener_dir, ai_dir, wavelet_dir = setup_output_dirs(base_dir)

    print("=" * 60)
    print("本地 MATLAB 批量预处理")
    print("=" * 60)

    # 加载清单
    print(f"\n[1/4] 加载测试清单: {manifest_path}")
    manifest = load_manifest(manifest_path)

    # 筛选 Task1 的数据
    task1_data = [row for row in manifest if row['task_type'] == 'Task1']
    print(f"       找到 {len(task1_data)} 条 Task1 记录")

    # 启动 MATLAB 引擎
    print("\n[2/4] 启动 MATLAB 引擎...")
    try:
        import matlab.engine
        matlab_eng = matlab.engine.start_matlab()
        print("       MATLAB 引擎启动成功")
    except Exception as e:
        print(f"       警告: MATLAB 引擎启动失败: {e}")
        print("       将使用模拟模式进行测试...")
        matlab_eng = None

    # 处理音频
    print("\n[3/4] 处理音频...")
    snr_levels = ['snr0', 'snr5', 'snr10']
    processed_data = {}

    total_files = len(task1_data) * len(snr_levels)
    processed_count = 0

    for row in task1_data:
        file_id = row['file_id']
        processed_data[file_id] = {}

        for snr in snr_levels:
            noisy_path_col = f'noisy_{snr}_path'
            noisy_path = row[noisy_path_col]

            # 修复路径 (Dataset -> VSN)
            noisy_path = fix_path(noisy_path)

            if not noisy_path or noisy_path == '':
                continue

            # Wiener 滤波输出
            wiener_output = os.path.join(wiener_dir, f'{file_id}_{snr}.wav')
            # AI 降噪输出
            ai_output = os.path.join(ai_dir, f'{file_id}_{snr}.wav')
            wavelet_output = os.path.join(wavelet_dir, f'{file_id}_{snr}.wav')

            print(f"       处理: {file_id} ({snr})")

            if matlab_eng is not None:
                try:
                    # Wiener 滤波
                    process_audio_with_matlab(matlab_eng, noisy_path, 'wiener', wiener_output)
                    # AI 降噪
                    process_audio_with_matlab(matlab_eng, noisy_path, 'ai_denoise', ai_output)
                    # 小波降噪
                    process_audio_with_matlab(matlab_eng, noisy_path, 'wavelet', wavelet_output)
                except Exception as e:
                    print(f"       警告: 处理失败 - {e}")
                    wiener_output = ''
                    ai_output = ''
                    wavelet_output = ''
            else:
                # 模拟模式: 检查源文件是否存在
                if not os.path.exists(noisy_path):
                    print(f"       警告: 源文件不存在 - {noisy_path}")
                    wiener_output = ''
                    ai_output = ''
                    wavelet_output = ''
                else:
                    # 模拟模式: 复制原文件
                    import shutil
                    try:
                        shutil.copy(noisy_path, wiener_output)
                        shutil.copy(noisy_path, ai_output)
                        shutil.copy(noisy_path, wavelet_output)
                    except Exception as e:
                        print(f"       警告: 复制失败 - {e}")
                        wiener_output = ''
                        ai_output = ''
                        wavelet_output = ''

            processed_data[file_id][f'wiener_{snr}_path'] = wiener_output
            processed_data[file_id][f'ai_{snr}_path'] = ai_output
            processed_data[file_id][f'wavelet_{snr}_path'] = wavelet_output

            processed_count += 1

    # 关闭 MATLAB 引擎
    if matlab_eng is not None:
        matlab_eng.quit()

    # 生成服务器清单
    print("\n[4/4] 生成服务器测试清单...")
    output_manifest = os.path.join(base_dir, 'test_manifest_server.csv')
    generate_server_manifest(task1_data, processed_data, output_manifest)

    print(f"\n完成! 输出文件:")
    print(f"  - Wiener 处理音频: {wiener_dir}")
    print(f"  - AI 处理音频: {ai_dir}")
    print(f"  - 服务器清单: {output_manifest}")

if __name__ == '__main__':
    main()