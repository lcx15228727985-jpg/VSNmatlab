function run_ablation_and_plot()
%RUNABLATIONANDPLOT 横向对比实验与可视化
%   执行4种降噪算法的横向对比，生成学术图表
%
%   依赖: Signal Processing Toolbox, Wavelet Toolbox, Audio Toolbox

    clc; clear; close all;

    %% ==================== 第一步：初始化与环境配置 ====================
    fprintf('=== 开始横向对比实验 ===\n');

    % 添加算法路径
    addpath('D:\MATLABsys\VSN\algorithms');

    % 确保输出目录存在
    outDir = 'D:\MATLABsys\VSN\paper_results\MATLAB_compare';
    if ~exist(outDir, 'dir')
        mkdir(outDir);
    end

    %% ==================== 第二步：加载测试音频 ====================
    fprintf('正在加载测试音频...\n');

    % 读取干净语音
    cleanFile = 'D:\MATLABsys\Dataset\data_thchs30\data_thchs30\test\D13_833.wav';
    [cleanAudio, fs] = audioread(cleanFile);

    % 转换为单声道
    if size(cleanAudio, 2) > 1
        cleanAudio = mean(cleanAudio, 2);
    end

    fprintf('  采样率: %d Hz\n', fs);
    fprintf('  音频长度: %.2f 秒\n', length(cleanAudio) / fs);

    % 生成高斯白噪声并注入
    targetSNR = 5;  % dB
    noise = randn(size(cleanAudio));  % 高斯白噪声

    % 计算噪声功率和目标信号功率
    signalPower = sum(cleanAudio.^2) / length(cleanAudio);
    noisePower = sum(noise.^2) / length(noise);

    % 根据目标SNR调整噪声功率
    % SNR_dB = 10 * log10(P_signal / P_noise)
    % P_noise = P_signal / (10^(SNR_dB/10))
    targetNoisePower = signalPower / (10^(targetSNR / 10));
    noise = noise * sqrt(targetNoisePower / noisePower);

    % 生成带噪语音
    noisyAudio = cleanAudio + noise;

    fprintf('  目标SNR: %d dB\n', targetSNR);
    fprintf('  实际SNR: %.2f dB\n', 10 * log10(signalPower / targetNoisePower));

    %% ==================== 第三步：执行四组算法推断 ====================
    fprintf('\n正在执行降噪算法...\n');

    % 1. 谱减法 (Spectral Subtraction)
    fprintf('  [1/4] 谱减法...\n');
    tempFile = fullfile(tempdir, 'temp_ss.wav');
    [ssResult, ~] = spectralSubtraction(noisyAudio, [], tempFile, fs);

    % 2. 维纳滤波 (Wiener Filter)
    fprintf('  [2/4] 维纳滤波...\n');
    tempFile = fullfile(tempdir, 'temp_wiener.wav');
    [wienerResult, ~] = wienerFilter(noisyAudio, [], fs, tempFile);

    % 3. 小波降噪 (Wavelet Denoising)
    fprintf('  [3/4] 小波降噪...\n');
    tempFile = fullfile(tempdir, 'temp_wavelet.wav');
    try
        [waveletResult, ~] = waveletDenoising(noisyAudio, [], fs, tempFile, true);
    catch
        [waveletResult, ~] = waveletDenoising(noisyAudio, [], fs, tempFile);
    end

    % 4. AI深度降噪 (DL Denoising)
    fprintf('  [4/4] AI深度降噪...\n');
    tempFile = fullfile(tempdir, 'temp_dl.wav');
    dlResult = dlDenoisingBuiltin(noisyAudio, fs, tempFile);

    fprintf('  降噪完成！\n');

    %% ==================== 第四步：计算评价指标 ====================
    fprintf('\n正在计算评价指标...\n');

    % 计算SNR提升量
    function snr = computeSNR(clean, enhanced)
        % SNR = 10 * log10(P_signal / P_noise)
        % 其中 P_noise = sum((enhanced - clean).^2) / length
        signalPower = sum(clean.^2) / length(clean);
        noisePower = sum((enhanced - clean).^2) / length(enhanced);
        snr = 10 * log10(signalPower / (noisePower + eps));
    end

    snrClean = computeSNR(cleanAudio, noisyAudio);
    snrSS = computeSNR(cleanAudio, ssResult);
    snrWiener = computeSNR(cleanAudio, wienerResult);
    snrWavelet = computeSNR(cleanAudio, waveletResult);
    snrDL = computeSNR(cleanAudio, dlResult);

    % 计算分段信噪比 (SegSNR)
    fprintf('  正在计算分段信噪比...\n');
    segSnrSS = calculateSegSNR(cleanAudio, ssResult, fs);
    segSnrWiener = calculateSegSNR(cleanAudio, wienerResult, fs);
    segSnrWavelet = calculateSegSNR(cleanAudio, waveletResult, fs);
    segSnrDL = calculateSegSNR(cleanAudio, dlResult, fs);

    fprintf('  含噪语音 SNR: %.2f dB\n', snrClean);
    fprintf('  谱减法 SNR:    %.2f dB (SegSNR: %.2f dB)\n', snrSS, segSnrSS);
    fprintf('  维纳滤波 SNR:  %.2f dB (SegSNR: %.2f dB)\n', snrWiener, segSnrWiener);
    fprintf('  小波降噪 SNR:  %.2f dB (SegSNR: %.2f dB)\n', snrWavelet, segSnrWavelet);
    fprintf('  AI降噪 SNR:    %.2f dB (SegSNR: %.2f dB)\n', snrDL, segSnrDL);

    % 存储结果用于绘图
    snrResults = [snrSS, snrWiener, snrWavelet, snrDL];
    segSnrResults = [segSnrSS, segSnrWiener, segSnrWavelet, segSnrDL];
    algorithms = {'Spectral Subtraction', 'Wiener Filter', 'Wavelet', 'Deep Learning'};
    audioData = {cleanAudio, noisyAudio, ssResult, wienerResult, waveletResult, dlResult};
    audioLabels = {'Clean', 'Noisy (5dB)', 'Spectral Subtraction', 'Wiener Filter', 'Wavelet', 'Deep Learning'};

    %% ==================== 第五步：绘制并保存图表 ====================
    fprintf('\n正在生成学术图表...\n');

    % --- 图1：时域波形横向对比 ---
    figure('Position', [100, 100, 800, 1200], 'Name', 'Waveform Comparison');

    for i = 1:6
        subplot(6, 1, i);
        plot(audioData{i});
        title(audioLabels{i}, 'FontSize', 12, 'FontWeight', 'bold');
        ylim([-1, 1]);
        xlabel('Sample Index');
        ylabel('Amplitude');
        grid on;
    end

    sgtitle('Time-Domain Waveform Comparison', 'FontSize', 14, 'FontWeight', 'bold');

    % 保存为高清图片
    figPath = fullfile(outDir, 'fig1_waveforms_comparison.png');
    exportgraphics(gcf, figPath, 'Resolution', 300);
    fprintf('  已保存: %s\n', figPath);
    close(gcf);

    % --- 图2：频域语谱图横向对比 ---
    figure('Position', [100, 100, 800, 1200], 'Name', 'Spectrogram Comparison');

    nfft = 512;
    hop = 128;
    window = hamming(512, 'periodic');

    for i = 1:6
        subplot(6, 1, i);
        spectrogram(audioData{i}, window, hop, nfft, fs, 'yaxis');
        title(audioLabels{i}, 'FontSize', 12, 'FontWeight', 'bold');
        colormap('jet');
        c = colorbar;
        ylabel(c, 'Magnitude (dB)');
    end

    sgtitle('Spectrogram Comparison (Frequency-Domain)', 'FontSize', 14, 'FontWeight', 'bold');

    % 保存
    figPath = fullfile(outDir, 'fig2_spectrograms_comparison.png');
    exportgraphics(gcf, figPath, 'Resolution', 300);
    fprintf('  已保存: %s\n', figPath);
    close(gcf);

    % --- 图3：客观指标分组柱状图 (Global SNR + SegSNR) ---
    figure('Position', [100, 100, 900, 500], 'Name', 'SNR Metrics');

    % 准备数据：4种算法 x 2种指标
    x = 1:4;
    width = 0.35;

    % 绘制分组柱状图
    bars1 = bar(x - width/2, snrResults, width, 'FaceColor', [0.2, 0.6, 0.8], 'EdgeColor', [0.1, 0.4, 0.6], 'LineWidth', 1.5);
    hold on;
    bars2 = bar(x + width/2, segSnrResults, width, 'FaceColor', [0.9, 0.6, 0.3], 'EdgeColor', [0.7, 0.4, 0.1], 'LineWidth', 1.5);
    hold off;

    % 设置坐标轴
    set(gca, 'XTick', x);
    set(gca, 'XTickLabel', algorithms);
    ylabel('SNR (dB)', 'FontSize', 12);
    xlabel('Denoising Algorithm', 'FontSize', 12);
    title('Objective Metrics: Global SNR vs Segmental SNR', 'FontSize', 14, 'FontWeight', 'bold');
    grid on;
    ylim([0, max(max(snrResults), max(segSnrResults)) * 1.3]);

    % 添加图例
    legend('Global SNR', 'Segmental SNR', 'Location', 'NorthEast');

    % 在柱子上添加数值标签
    hold on;
    for i = 1:length(snrResults)
        % Global SNR 数值
        text(i - width/2, snrResults(i) + 0.3, sprintf('%.2f', snrResults(i)), ...
            'HorizontalAlignment', 'center', 'FontSize', 9, 'FontWeight', 'bold');
        % SegSNR 数值
        text(i + width/2, segSnrResults(i) + 0.3, sprintf('%.2f', segSnrResults(i)), ...
            'HorizontalAlignment', 'center', 'FontSize', 9, 'FontWeight', 'bold');
    end
    hold off;

    % 保存
    figPath = fullfile(outDir, 'fig3_metrics_bar.png');
    exportgraphics(gcf, figPath, 'Resolution', 300);
    fprintf('  已保存: %s\n', figPath);
    close(gcf);

    %% ==================== 第六步：保存结果数据 ====================
    fprintf('\n正在保存结果数据...\n');

    % 保存为CSV (包含 Global SNR 和 SegSNR)
    resultsTable = table(algorithms', snrResults', segSnrResults', ...
        'VariableNames', {'Algorithm', 'Output_SNR_dB', 'Segmental_SNR_dB'});
    csvPath = fullfile(outDir, 'benchmark_results.csv');
    writetable(resultsTable, csvPath);
    fprintf('  已保存: %s\n', csvPath);

    fprintf('\n=== 横向对比实验完成 ===\n');
    fprintf('结果已保存至: %s\n', outDir);
end
