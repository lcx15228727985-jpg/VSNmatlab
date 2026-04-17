function audioOut = dlDenoisingONNX(audioIn, fs, onnxModelPath)
%DLDENOISINGONNX ONNX Model Inference for Speech Enhancement
%   audioOut = dlDenoisingONNX(audioIn, fs, onnxModelPath) performs
%   deep learning-based speech enhancement using an external ONNX model.
%
%   INPUT PARAMETERS:
%       audioIn       - Input audio signal (column vector or matrix)
%       fs            - Sampling rate in Hz (scalar)
%       onnxModelPath - Path to ONNX model file (string)
%
%   OUTPUT PARAMETERS:
%       audioOut      - Enhanced audio signal (column vector)
%
%   MATHEMATICAL LOGIC:
%       1. STFT: Extract magnitude spectrum |X(k,n)| and phase spectrum
%       2. Load ONNX network using importONNXNetwork
%       3. Forward pass: predict Time-Frequency Mask M = net(|X|)
%       4. Apply mask: |Y(k,n)| = M(k,n) * |X(k,n)|
%       5. Reconstruct complex spectrum: Y = |Y| * exp(j * phase)
%       6. ISTFT: Reconstruct time-domain audio signal
%
%   NOTES:
%       - Requires Deep Learning Toolbox with ONNX support
%       - If ONNX model fails to load, falls back to spectral subtraction
%       - Output sampling rate matches input fs
%
%   EXAMPLE:
%       [audio, fs] = audioread('noisy_speech.wav');
%       enhanced = dlDenoisingONNX(audio, fs, 'denoiser.onnx');

    % =================================================================
    % STEP 1: Force input to column vector
    % =================================================================
    audioIn = audioIn(:);

    % =================================================================
    % STEP 2: STFT - Extract Magnitude and Phase Spectra
    % =================================================================
    frameLength = 1024;    % FFT window length
    hopLength = 256;       % Hop size
    window = hamming(frameLength, 'periodic');

    % Compute STFT
    [S, ~, ~] = stft(audioIn, fs, ...
                     'Window', window, ...
                     'OverlapLength', frameLength - hopLength, ...
                     'FFTLength', frameLength, ...
                     'FrequencyRange', 'onesided');

    % Extract magnitude and phase
    magnitude = abs(S);
    phase = angle(S);
    [numFreqBins, numTimeFrames] = size(magnitude);

    % =================================================================
    % STEP 3: Load ONNX Network and Predict Mask
    % =================================================================
    try
        % Check if model file exists
        if ~isfile(onnxModelPath)
            error('ONNX model file not found: %s', onnxModelPath);
        end

        % Load ONNX network
        net = importONNXNetwork(onnxModelPath, 'OutputLayerType', 'regression');

        % Prepare input: [freqBins, timeFrames] -> network input format
        % Reshape to match expected input dimensions
        inputSize = net.Layers(1).InputSize(1:2);

        % Normalize input (z-score normalization)
        inputMean = mean(magnitude(:));
        inputStd = std(magnitude(:));
        magnitudeNorm = (magnitude - inputMean) / (inputStd + eps);

        % Reshape for network if needed
        if inputSize(1) == numFreqBins && inputSize(2) == numTimeFrames
            netInput = magnitudeNorm;
        elseif inputSize(1) == numTimeFrames && inputSize(2) == numFreqBins
            netInput = magnitudeNorm';
        else
            % Resize to match network input size
            netInput = imresize(magnitudeNorm, inputSize);
        end

        % Add batch and channel dimensions if needed
        if length(size(netInput)) == 2
            netInput = reshape(netInput, [size(netInput), 1]);
        end

        % Forward pass: predict mask
        mask = predict(net, netInput);

        % Extract mask and ensure correct dimensions
        if size(mask, 3) == 1 && size(mask, 4) == 1
            mask = mask(:, :, 1);
        end

        % Resize mask back to original spectrogram size
        mask = imresize(mask, [numFreqBins, numTimeFrames]);

        % Clip mask to valid range [0, 1]
        mask = max(0, min(1, mask));

    catch ME
        % Fallback: Spectral Subtraction if ONNX fails
        warning('ONNX model loading failed: %s. Using spectral subtraction fallback.', ME.message);

        % Estimate noise from first 5 frames
        noiseFrames = min(5, numTimeFrames);
        noiseSpectrum = mean(magnitude(:, 1:noiseFrames), 2);

        % Spectral subtraction with floor
        enhancedMag = magnitude - noiseSpectrum;
        enhancedMag = max(enhancedMag, 0.1 * magnitude);  % Spectral floor

        % Compute mask from enhanced magnitude
        mask = enhancedMag ./ (magnitude + eps);
        mask = max(0.1, min(1, mask));
    end

    % =================================================================
    % STEP 4: Apply Mask to Magnitude Spectrum
    % =================================================================
    enhancedMagnitude = magnitude .* mask;

    % =================================================================
    % STEP 5: Reconstruct Complex Spectrum
    % =================================================================
    S_enhanced = enhancedMagnitude .* exp(1i * phase);

    % =================================================================
    % STEP 6: ISTFT - Reconstruct Time-Domain Signal
    % =================================================================
    audioOut = istft(S_enhanced, fs, ...
                     'Window', window, ...
                     'OverlapLength', frameLength - hopLength, ...
                     'FFTLength', frameLength, ...
                     'FrequencyRange', 'onesided');

    % =================================================================
    % STEP 7: Post-processing
    % =================================================================
    % Trim/pad to match original length
    if length(audioOut) > length(audioIn)
        audioOut = audioOut(1:length(audioIn));
    elseif length(audioOut) < length(audioIn)
        audioOut = [audioOut; zeros(length(audioIn) - length(audioOut), 1)];
    end

    % Normalize to prevent clipping
    audioOut = audioOut(:);
    maxVal = max(abs(audioOut));
    if maxVal > 1.0
        audioOut = audioOut / maxVal * 0.95;
    end

end
