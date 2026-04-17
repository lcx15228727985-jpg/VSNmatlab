% =========================================================
% MATLAB 批量降噪流水线 (针对 THCHS-30 数据集)
% =========================================================
clear; clc;

% 1. 配置输入输出路径
input_dir = 'D:\MATLABsys\Dataset\thchs30_noisy_mixed\train';
output_dir = 'D:\MATLABsys\Dataset\thchs30_matlab_enhanced\train';

% 如果输出文件夹不存在，则自动创建
if ~exist(output_dir, 'dir')
    mkdir(output_dir);
end

% 获取目录下所有的 .wav 文件
wav_files = dir(fullfile(input_dir, '*.wav'));
num_files = length(wav_files);
fprintf('🔍 找到 %d 个待处理的音频文件，准备开始...\n', num_files);

% 2. 开始批量循环处理
tic; % 开始计时
for i = 1:num_files
    % 获取当前文件名与完整路径
    file_name = wav_files(i).name;
    in_path = fullfile(input_dir, file_name);
    out_path = fullfile(output_dir, file_name);
    
    % 读取带噪音频
    [audio_in, fs] = audioread(in_path);
    
    % =======================================================
    % 🧠 核心区域：调用你的专利/专属降噪算法 (Ours)
    % =======================================================
    % ⚠️ 请将下面这行替换为你真正的降噪函数！
    % 例如：audio_out = my_super_wiener_filter(audio_in, fs);
    
    audio_out = your_custom_denoise_algorithm(audio_in, fs);
    
    % =======================================================
    
    % 峰值归一化 (极其重要：防止 MATLAB 输出音频时发生 Clipping 爆音)
    max_val = max(abs(audio_out));
    if max_val > 1.0
        audio_out = audio_out / max_val;
    end
    
    % 写入降噪后的音频到新文件夹
    audiowrite(out_path, audio_out, fs);
    
    % 🛠️ 同步复制对应的 .trn 文本标签文件 (确保数据不丢失)
    trn_in_path = [in_path, '.trn'];
    trn_out_path = [out_path, '.trn'];
    if exist(trn_in_path, 'file')
        copyfile(trn_in_path, trn_out_path);
    end
    
    % 打印进度条 (每处理 500 个打印一次)
    if mod(i, 500) == 0
        fprintf('⏳ 已处理 %d / %d 条音频...\n', i, num_files);
    end
end
toc; % 结束计时

fprintf('\n=========================================\n');
fprintf('🎉 所有音频降噪处理完毕！\n');
fprintf('📂 干净数据已存至: %s\n', output_dir);
fprintf('=========================================\n');


% =========================================================
% 占位函数：在这里贴入你具体的算法逻辑
% =========================================================
function audio_clean = your_custom_denoise_algorithm(audio_noisy, fs)
    % 💡 在这里贴上你论文里最引以为傲的算法代码！
    % 现在的代码只是原样返回，确保脚本能直接跑通。
    
    % [你的算法逻辑开始]
    % ...
    % ...
    % [你的算法逻辑结束]
    
    audio_clean = audio_noisy; 
end