% ==========================================
% MATLAB 原生批量降噪脚本 (绝对不会损坏音频)
% ==========================================
clear; clc;

% 1. 配置路径
base_dir = 'D:\MATLABsys\Dataset\Ablation_Test_Suite';
algo_dir = 'D:\MATLABsys\VSN\algorithms';
addpath(algo_dir);

% 2. 创建输出文件夹
dirs = {'processed_spectral', 'processed_wiener', 'processed_wavelet', 'processed_ai'};
for i = 1:length(dirs)
    if ~exist(fullfile(base_dir, dirs{i}), 'dir')
        mkdir(fullfile(base_dir, dirs{i}));
    end
end

% 3. 读取 CSV 文件
csv_path = fullfile(base_dir, 'test_manifest.csv');
opts = detectImportOptions(csv_path);
opts.VariableNamingRule = 'preserve';
T = readtable(csv_path, opts);

snrs = {'snr0', 'snr5', 'snr10'};
disp(['✅ 找到 ', num2str(height(T)), ' 条记录，开始 MATLAB 原生处理...']);

% 4. 核心循环
for i = 1:height(T)
    file_id = char(T.file_id(i));
    file_base = strrep(file_id, '.wav', '');
    fprintf('处理进度: %d/%d (%s)\n', i, height(T), file_id);
    
    for j = 1:length(snrs)
        snr = snrs{j};
        col_name = ['noisy_', snr, '_path'];
        noisy_path = char(T{i, col_name});
        
        if ~isfile(noisy_path)
            continue;
        end
        
        try
            % 纯原生读取
            [audio_in, fs] = audioread(noisy_path);
            if size(audio_in, 2) > 1
                audio_in = audio_in(:, 1); % 取单声道
            end
            if length(audio_in) < 1024
                continue; % 太短跳过
            end
            
            % --- 1. 谱减法 ---
            out_path = fullfile(base_dir, 'processed_spectral', sprintf('%s_%s_spectral.wav', file_base, snr));
            res = spectralSubtraction(audio_in, fs);
            res = max(min(real(res), 0.99), -0.99); % 强力防爆音截断
            audiowrite(out_path, res, fs);
            
            % --- 2. 维纳滤波 ---
            out_path = fullfile(base_dir, 'processed_wiener', sprintf('%s_%s_wiener.wav', file_base, snr));
            res = wienerFilter(audio_in, fs);
            res = max(min(real(res), 0.99), -0.99);
            audiowrite(out_path, res, fs);
            
            % --- 3. 小波降噪 ---
            out_path = fullfile(base_dir, 'processed_wavelet', sprintf('%s_%s_wavelet.wav', file_base, snr));
            res = waveletDenoising(audio_in);
            res = max(min(real(res), 0.99), -0.99);
            audiowrite(out_path, res, fs);
            
            % --- 4. AI 深度降噪 ---
            out_path = fullfile(base_dir, 'processed_ai', sprintf('%s_%s_ai.wav', file_base, snr));
            res = dlDenoisingBuiltin(audio_in, fs);
            res = max(min(real(res), 0.99), -0.99);
            audiowrite(out_path, res, fs);
            
        catch ME
            fprintf('⚠️ 警告: %s 处理失败 (%s)\n', noisy_path, ME.message);
        end
    end
end
disp('🎉 MATLAB 原生处理全部完成！快去听听音频吧！');