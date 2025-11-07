from sklearn.utils import resample
from sklearn.calibration import calibration_curve
import matplotlib.pyplot as plt
import numpy as np
from collections import defaultdict
from scipy.interpolate import interp1d
# from statsmodels.nonparametric.smoothers_lowess import lowess

# def bootstrap_resampling(model, X_test, y_test, n_iterations=1000):
#     # 存储所有的预测概率
#     all_prob_true = []
#     all_prob_pred = []

#     for i in range(n_iterations):
#         # 对数据进行bootstrap重采样
#         X_resample, y_resample = resample(X_test, y_test)
#         # 使用重采样的数据对模型进行校准
#         model.fit(X_resample, y_resample)
#         # 获取预测的概率
#         prob_pos = model.predict_proba(X_test)[:, 1]
#         prob_true, prob_pred = calibration_curve(y_test, prob_pos, n_bins=10)
#         # 存储预测的概率
#         all_prob_true.extend(prob_true)
#         all_prob_pred.extend(prob_pred)

#     # 使用Lowess方法进行平滑
#     smoothed = lowess(all_prob_pred, all_prob_true, frac=0.3)

#     # 绘制校准曲线
#     plt.plot([0, 1], [0, 1], linestyle='--', color='grey')
#     plt.plot(smoothed[:, 0], smoothed[:, 1], linestyle='-', color='grey')
#     plt.xlim([0, 1])
#     plt.ylim([0, 1])
#     plt.show()


def bootstrap_resampling_prob(y_true, y_pred, n_iterations=1000):
    # 存储所有的预测概率
    all_prob_true = []
    all_prob_pred = []

    for i in range(n_iterations):
        # 对数据进行bootstrap重采样
        y_resample_true, y_resample_pred = resample(y_true, y_pred)
        # 获取预测的概率
        prob_true, prob_pred = calibration_curve(y_resample_true, y_resample_pred, n_bins=10)
        # 存储预测的概率
        all_prob_true.extend(prob_true)
        all_prob_pred.extend(prob_pred)

    # 使用Lowess方法进行平滑
    smoothed = lowess(all_prob_pred, all_prob_true, frac=0.3)

    # 绘制校准曲线
    plt.plot([0, 1], [0, 1], linestyle='--', color='grey')
    plt.plot(smoothed[:, 0], smoothed[:, 1], linestyle='-', color='grey')
    plt.xlim([0, 1])
    plt.ylim([0, 1])
    plt.show()
# 使用方法：
# bootstrap_resampling(model, X_test, y_test)