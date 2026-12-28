function acc = cv_eval_svm(X, y, C, kernel, gamma, kfold)
% cv_eval_svm  分层 k 折交叉验证评估多分类 SVM 的准确率
classes = unique(y);
folds = cell(1, kfold);
for c = 1:numel(classes)
    ci = find(y == classes(c));
    ci = ci(randperm(numel(ci)));
    edges = round(linspace(1, numel(ci) + 1, kfold + 1));
    for f = 1:kfold
        folds{f} = [folds{f}; ci(edges(f):edges(f+1)-1)];
    end
end
accs = zeros(1, kfold);
for f = 1:kfold
    te = folds{f};
    tr = setdiff((1:numel(y))', te);
    m = svm_mc_train(X(tr, :), y(tr), C, kernel, gamma);
    p = svm_mc_predict(m, X(te, :));
    accs(f) = mean(p == y(te));
end
acc = mean(accs);
end
