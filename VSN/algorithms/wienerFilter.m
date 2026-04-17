function [enhancedAudio, outputFile] = wienerFilter(audioData, noiseProfile, fs, outputFile)
%WIENERFILTER Wiener Filter based speech enhancement
%   [enhancedAudio, outputFile] = wienerFilter(audioData, noiseProfile, fs, outputFile)
%   实现基于先验信噪比估计的维纳滤波，使用判决导向法(Decision-Directed)平滑先验SNR
%
%   INPUT:
%       audioData   - 输入音频（文件路径或数值向量）
%       noiseProfile - 噪声样本或噪声PSD估计
%       fs          - 采样率（若输入为文件路径可省略）
%       outputFile  - 输出文件路径（可选）
%
%   算法原理:
%       H(w) = Pss / (Pss + Pnn) = SNR_prior / (SNR_prior + 1)
%       其中先验SNR使用判决导向法(Decision-Directed)估计:
%       SNR_prior(k) = alpha * |H(k)|^2 * SNR_post(k) + (1-alpha) * max(SNR_post(k)-1, 0)
%       后验SNR: SNR_post = Ps / Pn

    % Read input audio - 使用更稳健的类型检查
    isFileInput = ischar(audioData) || (isstring(audioData) && isscalar(audioData));

    if isFileInput
        [inputAudio, fs] = audioread(audioData);
    elseif isnumeric(audioData)
        inputAudio = audioData;
        if nargin < 3 || isempty(fs)
            fs = 16000;
        end
    else
        error('audioData必须是文件路径(字符串)或音频数据(数值向量)');
    end

    % Convert to mono if stereo
    if size(inputAudio, 2) > 1
        inputAudio = mean(inputAudio, 2);
    end

    % Parameters
    frameLength = 512;
    hopLength = 128;
    window = hamming(frameLength, 'periodic');

    % 维纳滤波关键参数
    alpha = 0.98;  % 判决导向平滑因子 (Decision-Directed smoothing factor)
    epsilon = 0.0001;  % 防止除零的小常数

    % Estimate noise PSD
    if isempty(noiseProfile)
        numNoiseFrames = 10;
        noiseSegment = inputAudio(1:numNoiseFrames * hopLength);
        noisePSD = computePSD(noiseSegment, frameLength, window);
    elseif ischar(noiseProfile)
        [noiseSample, ~] = audioread(noiseProfile);
        if size(noiseSample, 2) > 1
            noiseSample = mean(noiseSample, 2);
        end
        noisePSD = computePSD(noiseSample, frameLength, window);
    elseif length(noiseProfile) > frameLength
        noisePSD = computePSD(noiseProfile, frameLength, window);
    else
        noisePSD = noiseProfile;
    end

    % Nested function to compute PSD
    function psd = computePSD(signal, flen, win)
        sigFrames = buffer(signal, flen, flen - hopLength, 'nodelay');
        sigFrames = sigFrames(:, any(sigFrames));
        psdMat = zeros(flen, size(sigFrames, 2));
        for k = 1:size(sigFrames, 2)
            windowed = win .* sigFrames(:, k);
            psdMat(:, k) = abs(fft(windowed, flen)).^2;
        end
        psd = mean(psdMat, 2);
    end

    % Ensure noisePSD has the correct size
    expectedSize = frameLength / 2 + 1;
    if length(noisePSD) > expectedSize
        noisePSD = noisePSD(1:expectedSize);
    elseif length(noisePSD) < expectedSize
        noisePSD = [noisePSD; zeros(expectedSize - length(noisePSD), 1)];
    end

    % Frame the signal
    numFrames = floor((length(inputAudio) - frameLength) / hopLength) + 1;
    enhancedAudio = zeros(size(inputAudio));

    % 初始化先验SNR估计（使用前几帧的平均）
    priorSNR = zeros(expectedSize, 1);

    % Process each frame
    for i = 1:numFrames
        startIdx = (i - 1) * hopLength + 1;
        endIdx = startIdx + frameLength - 1;

        if endIdx > length(inputAudio)
            break;
        end

        frame = inputAudio(startIdx:endIdx);

        % Apply window
        windowedFrame = window .* frame;

        % FFT
        spectrum = fft(windowedFrame, frameLength);
        magnitude = abs(spectrum);
        phase = angle(spectrum);

        % Compute PSD (only first half)
        psd = magnitude(1:frameLength/2+1).^2;

        % === 维纳滤波核心：判决导向法估计先验SNR ===
        % 后验SNR: SNR_post = Ps / Pn
        postSNR = (psd + epsilon) ./ (noisePSD + epsilon);

        % 判决导向法更新先验SNR
        % SNR_prior(k) = alpha * priorSNR(k) + (1-alpha) * max(postSNR(k) - 1, 0)
        if i == 1
            % 初始帧使用后验SNR估计
            priorSNR = max(postSNR - 1, 0);
        else
            % 判决导向平滑
            priorSNR = alpha * priorSNR + (1 - alpha) * max(postSNR - 1, 0);
        end

        % 维纳滤波器增益
        % H(w) = SNR_prior / (SNR_prior + 1)
        wienerGain = priorSNR ./ (priorSNR + 1);

        % Apply gain
        enhancedSpectrum = spectrum(1:frameLength/2+1) .* wienerGain;

        % Reconstruct full spectrum (symmetric)
        enhancedSpectrumFull = [enhancedSpectrum; conj(enhancedSpectrum(end-1:-1:2))];

        % IFFT
        enhancedFrame = real(ifft(enhancedSpectrumFull, frameLength));

        % Overlap-add
        enhancedAudio(startIdx:endIdx) = enhancedAudio(startIdx:endIdx) + enhancedFrame .* window;
    end

    % Normalize
    enhancedAudio = enhancedAudio / max(abs(enhancedAudio)) * 0.9;

    % Save output if filename provided
    if nargin >= 4 && ~isempty(outputFile)
        audiowrite(outputFile, enhancedAudio, fs);
    end
end
