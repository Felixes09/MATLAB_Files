function feat = extract_features(x, fs)
% extract_features  提取振动信号片段的时域与频域特征
%   输入 x : 1 x N 的振动信号片段
%        fs: 采样频率(Hz)，本数据集为 12000
%   输出 feat: 1 x F 的特征向量(18 维)

x = x(:)';
mu = mean(x);
s  = std(x);
rmsv = sqrt(mean(x.^2));
pk = max(abs(x));
ab = mean(abs(x));

% ---- 时域特征(10 个) ----
f1  = mu;                              % 均值
f2  = s;                               % 标准差
f3  = rmsv;                            % 均方根值 RMS
f4  = pk;                              % 峰值
f5  = pk / (rmsv + eps);               % 峰值因子
f6  = mean((x-mu).^4) / (s^4 + eps);   % 峭度 kurtosis
f7  = mean((x-mu).^3) / (s^3 + eps);   % 偏度 skewness
f8  = rmsv / (ab + eps);               % 波形因子
f9  = pk / (ab + eps);                 % 脉冲因子
f10 = pk / (mean(sqrt(abs(x))).^2 + eps); % 裕度因子

% ---- 频域特征(8 个) ----
X = abs(fft(x));
N = numel(X);
half = floor(N/2);
X = X(1:half);
freq = (0:half-1) * (fs / N);
X = X ./ (sum(X) + eps);               % 幅度谱归一化

f11 = sum(freq .* X) / (sum(X) + eps); % 频谱重心
f12 = sqrt(sum(freq.^2 .* X) / (sum(X) + eps)); % 频谱均方根频率

% 6 段频带能量(0~6kHz，每 1kHz 一段)
fband = zeros(1, 6);
edges = 0:1000:6000;
for k = 1:6
    idx = freq >= edges(k) & freq < edges(k+1);
    fband(k) = sum(X(idx));
end

feat = [f1 f2 f3 f4 f5 f6 f7 f8 f9 f10 f11 f12 fband];
end
