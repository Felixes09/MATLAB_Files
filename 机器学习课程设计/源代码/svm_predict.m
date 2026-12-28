function pred = svm_predict(model, X)
% svm_predict  用训练好的二分类 SVM 预测，返回 +1/-1
K = kernelmat(X, model.svX, model.kernel, model.gamma);
scores = K * (model.svalpha .* model.svy) + model.b;
pred = sign(scores);
pred(pred == 0) = 1;
end
