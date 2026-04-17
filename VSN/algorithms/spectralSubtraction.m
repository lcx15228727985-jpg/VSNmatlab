function [enhancedAudio, outputFile] = spectralSubtraction(inputFile, noiseProfile, outputFile, fs)
%SPECTRALSUBTRACTION Spectral Subtraction based speech enhancement
%   [enhancedAudio, outputFile] = spectralSubtraction(inputFile, noiseProfile, outputFile, fs)
%   实现基于STFT的幅度谱减，包含过减因子(Over-subtraction)和谱下限(Spectral floor)
%
%   INPUT:
%       inputFile   - 输入音频路径(字符串)或音频数据向量(数值)
%       noiseProfile - 噪声样本路径、噪声谱估计或空矩阵[]
%       outputFile  - 输出文件路径（可选）
%       fs          - 采样率（若输入为文件路径可省略）
%
%   算法参数:
%       alpha (over-subtraction factor): 过减因子，默认 2.0
%       beta (spectral floor): 谱下限，默认 0.002

    % Read input audio - 使用更稳健的类型检查
    isFileInput = ischar(inputFile) || (isstring(inputFile) && isscalar(inputFile));

    if isFileInput
        % 输入是文件路径
        [inputAudio, fs] = audioread(inputFile);
    elseif isnumeric(inputFile)
        % 输入是数值向量
        inputAudio = inputFile;
        if nargin < 4 || isempty(fs)
            fs = 16000;
        end
    else
        error('inputFile必须是文件路径(字符串)或音频数据(数值向量)');
    end

    % Convert to mono if stereo
    if size(inputAudio, 2) > 1
        inputAudio = mean(inputAudio, 2);
    end

    % Parameters
    frameLength = 512;      % Frame length (samples)
    hopLength = 128;       % Hop length (samples)
    window = hamming(frameLength, 'periodic');

    % 谱减法关键参数
    alpha = 2.0;   % Over-subtraction factor (过减因子)
    beta = 0.002;  % Spectral floor (谱下限，防止音乐噪声)

    % 估计噪声谱
    if isempty(noiseProfile)
        % 空矩阵：使用信号前10帧估计噪声谱
        numNoiseFrames = 10;
        noiseSegment = inputAudio(1:min(numNoiseFrames*hopLength, length(inputAudio)));
        noiseFrames = buffer(noiseSegment, frameLength, frameLength - hopLength, 'nodelay');
        noiseFrames = noiseFrames(:, any(noiseFrames));
        if ~isempty(noiseFrames)
            noiseSpectrum = abs(fft(window .* noiseFrames, frameLength, 1));
            noiseSpectrum = mean(noiseSpectrum, 2);
        else
            noiseSpectrum = zeros(frameLength/2 + 1, 1);
        end
    elseif ischar(noiseProfile)
        % 噪声文件路径
        [noiseSample, ~] = audioread(noiseProfile);
        if size(noiseSample, 2) > 1
            noiseSample = mean(noiseSample, 2);
        end
        noiseFrames = buffer(noiseSample, frameLength, frameLength - hopLength, 'nodelay');
        noiseFrames = noiseFrames(:, any(noiseFrames));
        noiseSpectrum = abs(fft(window .* noiseFrames, frameLength, 1));
        noiseSpectrum = mean(noiseSpectrum, 2);
    else
        % 直接使用提供的噪声谱
        noiseSpectrum = noiseProfile;
    end

    % Ensure noiseSpectrum has correct size
    if length(noiseSpectrum) < frameLength/2 + 1
        noiseSpectrum = [noiseSpectrum; zeros(frameLength/2 + 1 - length(noiseSpectrum), 1)];
    else
        noiseSpectrum = noiseSpectrum(1:frameLength/2 + 1);
    end

    % Frame the signal
    numFrames = floor((length(inputAudio) - frameLength) / hopLength) + 1;
    enhancedAudio = zeros(size(inputAudio));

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

        % === 谱减法核心：过减因子 + 谱下限 ===
        % |Y|^2 - alpha * |N|^2, 然后取 max(|Y| - alpha*|N|, beta*|N|)
        % 这里使用幅度谱减形式
        magnitudeHalf = magnitude(1:frameLength/2+1);

        % 过减：增强噪声抑制
        enhancedMagnitude = magnitudeHalf - alpha * noiseSpectrum;

        % 谱下限：防止音乐噪声 (musical noise)
        enhancedMagnitude = max(enhancedMagnitude, beta * noiseSpectrum);

        % Reconstruct full spectrum (symmetric)
        enhancedMagnitudeFull = [enhancedMagnitude; conj(enhancedMagnitude(end-1:-1:2))];

        % IFFT
        enhancedFrame = real(ifft(enhancedMagnitudeFull .* exp(1i * phase), frameLength));

        % Overlap-add
        enhancedAudio(startIdx:endIdx) = enhancedAudio(startIdx:endIdx) + enhancedFrame .* window;
    end

    % Normalize
    enhancedAudio = enhancedAudio / max(abs(enhancedAudio)) * 0.9;

    % Save output if filename provided
    if nargin >= 3 && ~isempty(outputFile)
        audiowrite(outputFile, enhancedAudio, fs);
    end
end
