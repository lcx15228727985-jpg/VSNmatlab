function segSNR = calculateSegSNR(clean, processed, fs)
%CALCULATESEGSNR 计算分段信噪比 (Segmental SNR)
%   segSNR = calculateSegSNR(clean, processed, fs)
%
%   输入:
%       clean    - 干净语音 (列向量)
%       processed - 处理后的语音 (列向量)
%       fs       - 采样率 (Hz)
%
%   输出:
%       segSNR   - 分段信噪比 (dB)
%
%   算法说明:
%       1. 将两信号对齐到相同长度
%       2. 帧长设为30ms，逐帧计算 SNR
%       3. 每帧 SNR 限制在 [-10, 35] dB 范围内
%       4. 忽略绝对静音帧，对有效帧求平均

    % 确保是列向量
    clean = clean(:);
    processed = processed(:);

    % 对齐长度
    minLen = min(length(clean), length(processed));
    clean = clean(1:minLen);
    processed = processed(1:minLen);

    % 帧长 30ms
    frameLen = round(0.030 * fs);  % 30ms 帧长
    hopLen = round(frameLen / 2);  % 50% 重叠

    % 计算总帧数
    numFrames = floor((minLen - frameLen) / hopLen) + 1;

    if numFrames <= 0
        segSNR = 0;
        return;
    end

    % 能量阈值：用于忽略静音帧 (假设静音帧能量 < 0.001)
    energyThreshold = 0.001;

    % 存储有效帧的 SNR
    validSnrs = [];

    for i = 1:numFrames
        startIdx = (i - 1) * hopLen + 1;
        endIdx = startIdx + frameLen - 1;

        if endIdx > minLen
            break;
        end

        % 提取帧
        cleanFrame = clean(startIdx:endIdx);
        procFrame = processed(startIdx:endIdx);

        % 计算能量
        cleanPower = sum(cleanFrame.^2) / frameLen;
        procPower = sum(procFrame.^2) / frameLen;

        % 噪声功率 (干净与处理后之差)
        noisePower = sum((cleanFrame - procFrame).^2) / frameLen;

        % 忽略绝对静音帧 (clean 能量极小)
        if cleanPower < energyThreshold
            continue;
        end

        % 计算帧 SNR (dB)
        if noisePower > 0
            frameSNR = 10 * log10(cleanPower / noisePower);
        else
            frameSNR = 35;  % 完美降噪
        end

        % 核心约束：限制在 [-10, 35] dB 范围内
        frameSNR = max(-10, min(35, frameSNR));

        % 存储
        validSnrs = [validSnrs, frameSNR];
    end

    % 计算平均 SegSNR
    if isempty(validSnrs)
        segSNR = 0;
    else
        segSNR = mean(validSnrs);
    end
end
