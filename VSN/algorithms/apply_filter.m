function audioOut = apply_filter(audioData, filterType, fs, onnxModelPath)
%APPLY_FILTER Unified Filter Gateway for Python调用
%   audioOut = apply_filter(audioData, filterType, fs, onnxModelPath)
%
%   输入参数:
%       audioData     - 输入音频数据 (列向量 double)
%       filterType    - 滤波器类型字符串:
%                       'none'      - 不进行滤波处理
%                       'wiener'    - Wiener滤波
%                       'wavelet'   - 小波降噪
%                       'dl_onnx'   - 深度学习ONNX降噪
%       fs            - 采样率 (默认 16000 Hz)
%       onnxModelPath - ONNX模型路径 (仅当 filterType='dl_onnx' 时需要)
%
%   输出参数:
%       audioOut      - 处理后的音频 (行向量)
%
%   示例:
%       audioOut = apply_filter(audio, 'wiener', 16000, '');
%       audioOut = apply_filter(audio, 'dl_onnx', 16000, './denoiser.onnx');

    % 默认参数处理
    if nargin < 2
        error('apply_filter: 需要至少2个输入参数 (audioData, filterType)');
    end

    if nargin < 3 || isempty(fs)
        fs = 16000;  % 默认采样率
    end

    % 确保输入为列向量
    audioData = audioData(:);

    % 根据 filterType 路由到不同算法
    switch lower(filterType)
        case 'none'
            % 无处理，直接返回原音频
            audioOut = audioData;

        case 'wiener'
            % Wiener 滤波
            % 由于 wienerFilter 需要噪声profile，我们使用简化版本：
            % 使用零向量作为初始噪声估计，函数内部会自适应估计
            noiseProfile = zeros(257, 1);  % 预分配噪声PSD
            outputFile = [];  % 不保存文件
            [enhancedAudio, ~] = wienerFilter(audioData, noiseProfile, fs, outputFile);
            audioOut = enhancedAudio;

        case 'wavelet'
            % 小波降噪
            % 注意: waveletDenoising 需要文件路径输入
            % 创建临时文件，处理后再删除
            tempInputFile = tempname;
            tempOutputFile = tempname;

            try
                % 保存输入音频到临时文件
                audiowrite(tempInputFile, audioData, fs);

                % 调用 waveletDenoising
                [enhancedAudio, ~] = waveletDenoising(tempInputFile, 'NoiseThreshold', 0.5);
                audioOut = enhancedAudio;

                % 清理临时文件
                if exist(tempInputFile, 'file')
                    delete(tempInputFile);
                end
            catch ME
                % 清理临时文件并重新抛出错误
                if exist(tempInputFile, 'file')
                    delete(tempInputFile);
                end
                rethrow(ME);
            end

        case 'dl_onnx'
            % 深度学习 ONNX 降噪
            if nargin < 4 || isempty(onnxModelPath)
                error('apply_filter: dl_onnx 模式需要提供 onnxModelPath 参数');
            end
            audioOut = dlDenoisingONNX(audioData, fs, onnxModelPath);

        otherwise
            error('apply_filter: 未知的 filterType "%s". 支持的类型: none, wiener, wavelet, dl_onnx', filterType);
    end

    % 确保输出为行向量 (与Python的flatten()对应)
    audioOut = audioOut(:)';

    % 防止数值异常
    audioOut(isnan(audioOut)) = 0;
    audioOut(isinf(audioOut)) = 0;

end