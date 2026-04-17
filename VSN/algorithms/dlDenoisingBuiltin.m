function dlResult = dlDenoisingBuiltin(noisyAudio, fs, outputFile)
%DLDENOISINGBUILTIN AI深度降噪或高阶时频掩蔽(TF-Masking)平替
%   在 MATLAB 2021a 环境下，尝试调用外部网络；若无模型，则使用软掩蔽算法

    % 确保输入为单声道实数列向量
    noisyAudio = real(noisyAudio(:));
    
    try
        % 尝试调用外部神经网络函数
        dlResult = denoiseNeuralNetwork(noisyAudio);
        fprintf('  [AI降噪] 成功调用外部 denoiseNeuralNetwork 函数。\n');
    catch
        % ========================================================
        % 修正：使用 stft 替代 spectrogram，与 istft 完美配对
        % ========================================================
        nfft = 512;
        hop = 256;
        overlap = nfft - hop;
        win = hamming(nfft, 'periodic');
        
        % 1. 短时傅里叶变换 (使用 stft 确保与 istft 维度兼容)
        % 返回完整的双边谱，行数为 nfft (512)
        S = stft(noisyAudio, fs, 'Window', win, 'OverlapLength', overlap, 'FFTLength', nfft);
        magS = abs(S);
        phaseS = angle(S);
        
        % 2. 噪声分布估计 (假设前 0.25 秒为纯背景噪声)
        noiseFrames = floor(0.25 * fs / hop);
        if noiseFrames < 1, noiseFrames = 1; end
        noiseProfile = mean(magS(:, 1:noiseFrames), 2);
        
        % 3. 生成软掩膜 (Soft Mask)
        mask = ones(size(magS));
        for i = 1:size(magS, 2)
            % 计算先验信噪比
            snr_inst = (magS(:, i).^2) ./ (noiseProfile.^2 + eps);
            % 非线性掩膜公式
            m = 1 - 1./(snr_inst + 1);
            % 设置底噪，防止音乐噪声
            mask(:, i) = max(m, 0.05); 
        end
        
        % 对掩膜进行二维平滑
        mask = smoothdata(mask, 2, 'gaussian', 3);
        mask = smoothdata(mask, 1, 'gaussian', 3);
        
        % 4. 将掩膜应用到含噪语谱图上
        enhancedMag = magS .* mask;
        
        % 5. 逆变换重建时域音频 (参数必须与 stft 完全一致)
        dlResult = istft(enhancedMag .* exp(1i*phaseS), fs, ...
            'Window', win, 'OverlapLength', overlap, 'FFTLength', nfft);
        
        % 6. 长度对齐
        if length(dlResult) > length(noisyAudio)
            dlResult = dlResult(1:length(noisyAudio));
        elseif length(dlResult) < length(noisyAudio)
            dlResult = [dlResult; zeros(length(noisyAudio)-length(dlResult), 1)];
        end
    end
    
    % 强制取实部并防止削波
    dlResult = real(dlResult);
    maxVal = max(abs(dlResult));
    if maxVal > 0.95
        dlResult = dlResult / maxVal * 0.95;
    end
    
    % 保存为音频文件
    if nargin >= 3 && ~isempty(outputFile)
        audiowrite(outputFile, dlResult, fs);
    end
end