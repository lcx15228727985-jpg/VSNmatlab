function [transcript, summary] = callSemanticAnalysis(audioFilePath)
% callSemanticAnalysis - 调用后端NLP服务进行语音语义解析
%
% 输入参数:
%   audioFilePath - 字符串,音频文件的相对或绝对路径
%
% 输出参数:
%   transcript - 字符串,完整逐字稿
%   summary - 字符串,核心摘要
%
% 说明:
%   此函数通过system调用backend_nlp.py,实现MATLAB与Python的跨语言交互,
%   用于语音识别和摘要生成。
%   重构:解决MATLAB system()环境污染问题(DLL冲突)和工作目录未对齐问题

    % 初始化输出参数
    transcript = "";
    summary = "";

    % ========== 核心修复1:动态获取项目根目录 ==========
    % 使用mfilename('fullpath')自动推导项目根目录的绝对路径
    thisFile = mfilename('fullpath');
    rootDir = fileparts(thisFile);  % 获取当前脚本所在目录作为项目根目录

    % 路径处理:将反斜杠替换为正斜杠,避免转义错误
    safePath = strrep(audioFilePath, '\', '/');

    % ========== 核心修复2:防污染执行命令 ==========
    % 构造的命令包含三步:
    %   a) 临时清空可能导致冲突的MATLAB环境变量
    %   b) 使用cd /d切换到项目的绝对根目录
    %   c) 使用绝对路径调用Conda中的Python环境执行脚本
    %
    % 注意:请根据实际Python环境修改以下路径
    pythonExe = 'D:\Miniconda\envs\a2s\python.exe';  % Conda环境中的Python解释器绝对路径
    pythonScript = fullfile(rootDir, 'backend_nlp.py');

    % 构建防污染命令
    cmd = sprintf(...
        'set PATH="" && cd /d "%s" && "%s" "%s" --audio_path "%s"', ...
        rootDir, pythonExe, pythonScript, safePath);

    % ========== 核心修复3:强制暴露Python的死亡遗言 ==========
    [status, cmdout] = system(cmd);

    % 严格错误拦截:当status非0时,强制暴露Python的原始报错
    if status ~= 0
        disp('===== 跨语言调用发生致命崩溃 =====');
        disp(['执行的完整命令: ', cmd]);
        disp('===== Python 原始报错日志如下 =====');
        disp(cmdout);
        disp('===================================');
        transcript = "";
        summary = "";
        return;
    end

    % 强健的JSON解析:从混合输出中提取JSON文本块
    % 使用正则表达式查找第一个 '{' 到最后一个 '}' 之间的内容
    jsonPattern = '\{[^{}]*(?:\{[^{}]*\}[^{}]*)*\}';
    match = regexp(cmdout, jsonPattern, 'match', 'once');

    if isempty(match)
        disp('Error: Failed to extract JSON from command output');
        return;
    end

    % 解析JSON并提取字段
    try
        data = jsondecode(match);
        transcript = data.transcript;
        summary = data.summary;
    catch ME
        disp(['Error: JSON parsing failed - ', ME.message]);
        transcript = "";
        summary = "";
    end
end
