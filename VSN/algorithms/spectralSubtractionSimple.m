function audioOut = spectralSubtractionSimple(audioData, fs)
%SPECTRALSUBTRACTIONSIMPLE 简化版谱减法 (Python API 专用)
%   直接返回降噪后的音频，不写入文件

    % 输入处理：如果是 matlab.double，转换为数值
    if isa(audioData, 'matlab.double')
        audioData = double(audioData);
    end

    % 转换为列向量
    audioData = audioData(:);

    % 固定参数
    frameLength = 512;
    hopLength = 128;
    window = hamming(frameLength, 'periodic');
    alpha = 2.0;   % 过减因子
    beta = 0.002;  % 谱下限

    % 估计噪声谱（使用前10帧）
    numNoiseFrames = 10;
    noiseSegment = audioData(1:min(numNoiseFrames*hopLength, length(audioData)));
    noiseFrames = buffer(noiseSegment, frameLength, frameLength - hopLength, 'nodelay');
    noiseFrames = noiseFrames(:, any(noiseFrames));
    if ~isempty(noiseFrames)
        noiseSpectrum = abs(fft(window .* noiseFrames, frameLength, 1));
        noiseSpectrum = mean(noiseSpectrum, 2);
    else
        noiseSpectrum = zeros(frameLength/2 + 1, 1);
    end

    % 确保噪声谱大小正确
    expectedSize = frameLength/2 + 1;
    if length(noiseSpectrum) < expectedSize
        noiseSpectrum = [noiseSpectrum; zeros(expectedSize - length(noiseSpectrum), 1)];
    else
        noiseSpectrum = noiseSpectrum(1:expectedSize);
    end

    % 分帧处理
    numFrames = floor((length(audioData) - frameLength) / hopLength) + 1;
    audioOut = zeros(size(audioData));

    for i = 1:numFrames
        startIdx = (i - 1) * hopLength + 1;
        endIdx = startIdx + frameLength - 1;

        if endIdx > length(audioData)
            break;
        end

        frame = audioData(startIdx:endIdx);
        windowedFrame = window .* frame;

        spectrum = fft(windowedFrame, frameLength);
        magnitude = abs(spectrum);
        phase = angle(spectrum);

        % 谱减
        magnitudeHalf = magnitude(1:frameLength/2+1);
        enhancedMagnitude = magnitudeHalf - alpha * noiseSpectrum;
        enhancedMagnitude = max(enhancedMagnitude, beta * noiseSpectrum);

        % 重建
        enhancedMagnitudeFull = [enhancedMagnitude; conj(enhancedMagnitude(end-1:-1:2))];
        enhancedFrame = real(ifft(enhancedMagnitudeFull .* exp(1i * phase), frameLength));

        % 重叠相加
        audioOut(startIdx:endIdx) = audioOut(startIdx:endIdx) + enhancedFrame .* window;
    end

    % 归一化
    audioOut = audioOut / max(abs(audioOut)) * 0.9;
end
