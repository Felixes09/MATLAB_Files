function model = svm_mc_train(X, y, C, kernel, gamma)
% svm_mc_train  多分类 SVM(一对一 OvO 组合多个二分类 SVM)
classes = unique(y);
Kc = numel(classes);
pairs = nchoosek(1:Kc, 2);
model.classes = classes;
model.kernel = kernel;
model.gamma = gamma;
model.models = {};
model.pairLabels = {};
for p = 1:size(pairs, 1)
    a = classes(pairs(p, 1));
    b = classes(pairs(p, 2));
    idx = (y == a) | (y == b);
    yy = double(y(idx) == a) * 2 - 1;   % a 类为 +1，b 类为 -1
    model.models{p} = svm_train(X(idx, :), yy, C, kernel, gamma);
    model.pairLabels{p} = [a b];
end
end
