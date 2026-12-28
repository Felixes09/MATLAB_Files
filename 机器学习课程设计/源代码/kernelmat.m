function K = kernelmat(X1, X2, kernel, gamma)
% kernelmat  计算核矩阵 K(i,j) = kernel(x1_i, x2_j)
%   kernel: 'linear' 或 'rbf'
if strcmp(kernel, 'linear')
    K = X1 * X2';
else % rbf
    D1 = sum(X1.^2, 2);
    D2 = sum(X2.^2, 2);
    K = exp(-gamma * (D1 + D2' - 2 * (X1 * X2')));
end
end
