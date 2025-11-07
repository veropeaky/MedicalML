import pandas as pd
import numpy as np
from sklearn.metrics import roc_auc_score, f1_score, make_scorer,confusion_matrix, roc_curve, auc, precision_recall_curve
import seaborn as sns
import matplotlib.pyplot as plt
from sklearn.calibration import calibration_curve
from sklearn.utils import resample
import scipy.stats as st
from collections import defaultdict


# -------------------------------------- ML指标/AUC置信区间/ROC曲线 --------------------------------------
def calculate_auc_confidence_interval(y_true, y_pred, n_bootstrap_samples=1000, confidence_level=95):
    """AUC值95%置信区间"""
    auc_values = []

    for _ in range(n_bootstrap_samples):
        bootstrap_indices = np.random.choice(len(y_true), len(y_true), replace=True)
        y_true_bootstrap = [y_true[i] for i in bootstrap_indices]
        y_pred_bootstrap = [y_pred[i] for i in bootstrap_indices]
        try:
            auc_bootstrap = roc_auc_score(y_true_bootstrap, y_pred_bootstrap)
            auc_values.append(auc_bootstrap)
        except ValueError:
            pass

    confidence_interval = np.percentile(auc_values, [2.5, 97.5])  # return一个二元array

    return confidence_interval


def calculate_scores(y_test, y_prob, mode, optimal_threshold=0.5):
    """
    AUC、F1、ACC、Sensitivity、Specificity
    """
    fpr, tpr, thresholds = roc_curve(y_test, y_prob)

    # 计算最佳阈值
    if mode=='train':
        optimal_idx = np.argmax(tpr - fpr)
        optimal_threshold = thresholds[optimal_idx]

    if mode=='test':
        optimal_threshold = optimal_threshold

    y_pred = (y_prob > optimal_threshold).astype(int)
    auc = roc_auc_score(y_test, y_prob)
    f1 = f1_score(y_test, y_pred)
    confusion = confusion_matrix(y_test, y_pred)
    tn, fp, fn, tp = confusion.ravel()
    accuracy = (tn + tp) / (tn + tp + fn + fp)
    specificity = tn / (tn + fp)
    sensitivity = tp / (tp + fn)
    ppv = tp / (tp + fp +1e-4) if (tp + fp) != 0 else 0
    npv = tn / (tn + fn +1e-4) if (tn + fn) != 0 else 0


    # best_threshold, best_f1 = find_best_threshold(y_test, y_prob)
    # print(f"Best Threshold: {best_threshold:.2f}")
    # print(f"Best F1 Score: {best_f1:.2f}")
    if mode=='train':
        return auc, f1, accuracy, sensitivity, specificity, ppv, npv, optimal_threshold
        # return auc, f1, accuracy, sensitivity, specificity, optimal_threshold
    else:
        return auc, f1, accuracy, sensitivity, specificity, ppv, npv
        # return auc, f1, accuracy, sensitivity, specificity

    # return auc, accuracy, sensitivity, specificity, ppv, npv


def plt_n_auc(prob_list, y_true, color, name_list, title, save_name):
    """
    绘制N合一AUC曲线
    """
    num = prob_list.shape[0]
    tpr = [None]*num
    fpr = [None]*num
    auc = [None]*num
    threshold = [None]*num
    for i in range(0, num):
        fpr[i], tpr[i], threshold[i] = roc_curve(y_true, prob_list[i, :])
        auc[i] = round(roc_auc_score(y_true, prob_list[i, :]), 4)

    # 绘制ROC曲线
    plt.figure(figsize=(6, 6), dpi=300)
    # plt.rc('legend', fontsize='medium')  # 设置图例字体大小为 16
    # plt.subplots_adjust(left=0.1, right=0.9, top=0.9, bottom=0.1)
    for i in range(0, num):
        plt.plot(fpr[i], tpr[i], color=color[i], label=f"{name_list[i]} (AUC = {auc[i]:.3f})")
    plt.plot([0, 1], [0, 1], color='lightslategray', linestyle='--')

    plt.xlim([0.0, 1.0])
    plt.ylim([0.0, 1.05])
    plt.xlabel('1-Specificity (FPR)')
    plt.ylabel('Sensitivity (TPR)')
    plt.title(f'ROC of {title}')
    plt.legend(loc=4)
    plt.savefig(fr'D:\CodeFile\Project\Radiomics\PancreatitisV2\Plot\{save_name}_roc.tif', format='tif', dpi=300)
    plt.show()


def plt_six_auc(y_true1, y_true2, t1_prob, t2_prob, ct1_prob, ct2_prob, tt_prob, ttc_prob,  title, save_name):
    """
    绘制X合一AUC曲线
    """
    t1_fpr, t1_tpr, _ = roc_curve(y_true1, t1_prob)
    t2_fpr, t2_tpr, _ = roc_curve(y_true1, t2_prob)
    ct1_fpr, ct1_tpr, _ = roc_curve(y_true1, ct1_prob)
    ct2_fpr, ct2_tpr, _ = roc_curve(y_true1, ct2_prob)
    tt_fpr, tt_tpr, _ = roc_curve(y_true2, tt_prob)
    ttc_fpr, ttc_tpr, _ = roc_curve(y_true2, ttc_prob)

    # 计算AUC值
    t1_auc = roc_auc_score(y_true1, t1_prob)
    t2_auc = roc_auc_score(y_true1, t2_prob)
    ct1_auc = roc_auc_score(y_true1, ct1_prob)
    ct2_auc = roc_auc_score(y_true1, ct2_prob)
    tt_auc = roc_auc_score(y_true2, tt_prob)
    ttc_auc = roc_auc_score(y_true2, ttc_prob)

    # 绘制ROC曲线
    plt.figure(figsize=(6, 6), dpi=300)
    # plt.rc('legend', fontsize='medium')  # 设置图例字体大小为 16
    # plt.subplots_adjust(left=0.1, right=0.9, top=0.9, bottom=0.1)

    plt.plot(t1_fpr, t1_tpr, color='royalblue', label=f'T1 (AUC = {t1_auc:.3f})')
    plt.plot(t2_fpr, t2_tpr, color='forestgreen', label=f'T2(ACU = {t2_auc:.3f})')
    plt.plot(tt_fpr, tt_tpr, color='yellow', label=f'T1+T2 (AUC = {tt_auc:.3f})')

    plt.plot(ct1_fpr, ct1_tpr, color='orange', label=f'T1+Clinical (AUC = {ct1_auc:.3f})')
    plt.plot(ct2_fpr, ct2_tpr, color='deeppink', label=f'T2+Clinical (AUC = {ct2_auc:.3f})')
    plt.plot(ttc_fpr, ttc_tpr, color='red', label=f'T1+T2+Clinical (AUC = {ttc_auc:.3f})')
    plt.plot([0, 1], [0, 1], color='lightslategray', linestyle='--')

    plt.xlim([0.0, 1.0])
    plt.ylim([0.0, 1.05])
    plt.xlabel('1-Specificity (FPR)')
    plt.ylabel('Sensitivity (TPR)')
    plt.title(f'ROC of {title}')
    plt.legend(loc=4)
    plt.savefig(f'D:\CodeFile\Project\pyradiomics-master\LypmhMetastasis\Figure\ROC\{save_name}_roc.tif', format='tif', dpi=300)
    plt.show()



def plt_three_auc(y_true, lr_prob, svm_prob, rf_prob, title, save_name):
    """
    绘制三合一AUC曲线
    """
    lr_fpr, lr_tpr, _ = roc_curve(y_true, lr_prob)
    svm_fpr, svm_tpr, _ = roc_curve(y_true, svm_prob)
    rf_fpr, rf_tpr, _ = roc_curve(y_true, rf_prob)

    # 计算AUC值
    lr_auc = roc_auc_score(y_true, lr_prob)
    svm_auc = roc_auc_score(y_true, svm_prob)
    rf_auc = roc_auc_score(y_true, rf_prob)

    # 绘制ROC曲线
    plt.figure(figsize=(6, 6), dpi=300)
    plt.plot(lr_fpr, lr_tpr, color='royalblue', label=f'LR (AUC = {lr_auc:.3f})')
    plt.plot(svm_fpr, svm_tpr, color='forestgreen', label=f'SVM (AUC = {svm_auc:.3f})')
    plt.plot(rf_fpr, rf_tpr, color='deeppink', label=f'RF (AUC = {rf_auc:.3f})')
    plt.plot([0, 1], [0, 1], color='lightslategray', linestyle='--')

    plt.xlim([0.0, 1.0])
    plt.ylim([0.0, 1.05])
    plt.xlabel('1-Specificity (FPR)')
    plt.ylabel('Sensitivity (TPR)')
    plt.title(f'ROC Curve of {title}')
    # plt.savefig(f'../pancreatic/figure/{save_name}_roc.tif', format='tif', dpi=300)
    plt.legend()
    plt.show()

def plot_auc(y_true, y_prob, title):
    """单张AUC绘图"""
    fpr, tpr, thresholds = roc_curve(y_true, y_prob)
    roc_auc = auc(fpr, tpr)

    plt.figure(figsize=(8, 6))
    plt.plot(fpr, tpr, color='darkorange', lw=2, label=f'AUC = {roc_auc:.2f}')
    plt.plot([0, 1], [0, 1], color='navy', lw=2, linestyle='--')
    plt.xlim([0.0, 1.0])
    plt.ylim([0.0, 1.05])
    plt.xlabel('False Positive Rate')
    plt.ylabel('True Positive Rate')
    plt.title(title)
    plt.legend(loc='lower right')
    plt.show()



# -------------------------------------- 校准曲线/DCA --------------------------------------

def plot_calibration_curve_histogram(model_probs_list, model_names, y_true, title):
    """
    校准曲线 DCA
    """
    plt.figure(figsize=(8, 6), dpi=300)
    sns.set(style="whitegrid")

    for idx, model_probs in enumerate(model_probs_list):
      # 绘制校准曲线
      prob_true, prob_pred = calibration_curve(y_true, model_probs, n_bins=5, strategy='uniform')
      plt.plot(prob_pred, prob_true, marker='o', label=f'{model_names[idx]}')

    # for idx, model_probs in enumerate(model_probs_list):
    #     # 绘制直方图
    #     ax2 = plt.gca().twinx()
    #     prob_pos = model_probs
    #     ax2.hist(prob_pos, range=(0, 1), bins=10, label=f'{model_names[idx]}', histtype="step", lw=2, alpha=0.7, color=sns.color_palette()[idx])

    plt.plot([0, 1], [0, 1], linestyle='--', color='gray', label='Perfectly Calibrated')

    plt.xlabel('Mean Predicted Probability')
    plt.ylabel('Fraction of Positives')
    plt.title(f'Calibration Curve of {title}')
    plt.legend(loc='lower right')
    plt.show()



def decision_curve_analysis(y_prob, y_test, p_min, p_max, epsilon):
    """
    Calculate the Net Benefit for a binary classifier
    :param clf: Binary classifier (scikit-learn)
    :param X_test: Independent features (Test set)
    :param y_test: Target vector (Test set)
    :param p_min: Lower limit for the threshold probability
    :param p_max: Upper limit for the threshold probability
    :param epsilon: Increase in the threshold probability for calculating the net benefit
    :return: Values for the threshold probabilities and their corresponding net benefit
    """

    p_serie = []
    net_benefit_serie = []
    for p in np.arange(p_min, p_max, epsilon):
      y_pred = y_prob > p
      tn, fp, fn, tp = confusion_matrix(y_test, y_pred).ravel()
      n = tn + fp + fn + tp
      net_benefit = (tp / n) - (fp / n) * (p / (1 - p))
      # p_serie.append(p * 100)
      p_serie.append(p)
      net_benefit_serie.append(net_benefit)

    return p_serie, net_benefit_serie


# Net Benefit Prioritise All Referrals
def calculate_net_benefit_all(tp_test, tn_test, p_min, p_max, epsilon):
    """
    Calculate the Net Benefit for the 'Treat-All' clinical alternative
    :param tp_test: Number of True Positives in the Test set
    :param tn_test: Number of True Negative in the Test set
    :param p_min: Lower limit for the threshold probability
    :param p_max: Upper limit for the threshold probability
    :param epsilon: Increase in the threshold probability for calculating the net benefit
    :return: Values for the threshold probabilities and their corresponding net benefit
    """

    p_serie = []
    net_benefit_serie = []
    total = tp_test + tn_test
    for p in np.arange(p_min, p_max, epsilon):
      net_benefit = (tp_test / total) - (tn_test / total) * (p / (1 - p))
      # p_serie.append(p * 100)
      p_serie.append(p)
      net_benefit_serie.append(net_benefit)

    return p_serie, net_benefit_serie


def plot_decision_curves(y_prob, labels, y_test, color, module_name, p_min, p_max, epsilon, net_benefit_lower, net_benefit_upper, save_name):
    """
    DCA: Plotting the Net Benefit for a List of Classifiers (scikit-learn)
    :param y_prob: List of classifiers' probabilistic outputs
    :param labels: List of model names (for including in the graph legend)
    :param y_test: Target vector (Test set)
    :param p_min: Lower limit for the threshold probability
    :param p_max: Upper limit for the threshold probability
    :param epsilon: Increase in the threshold probability for calculating the net benefit
    :param net_benefit_lower: Lower limit for the Net Benefit (y axis)
    :param net_benefit_upper: Upper limit for the Net Benefit (y axis)
    :return: Decision Curve Analysis Plot
    """
    # Calculating True Positives and True Negatives (Test Set)
    tp_test = np.sum(y_test)
    tn_test = y_test.shape[0] - tp_test

    # Defining Figure Size
    plt.figure(figsize=(8, 6), dpi=300)

    # Plotting each Classifier
    for i in range(0, y_prob.shape[0]):
        p, net_benefit = decision_curve_analysis(y_prob[i], y_test, p_min, p_max, epsilon)
        plt.plot(p, net_benefit, color=color[i], label=labels[i])
    # p, net_benefit = decision_curve_analysis(y_prob[0], y_test, p_min, p_max, epsilon)
    # plt.plot(p, net_benefit, color='royalblue', label=labels[0])
    # p, net_benefit = decision_curve_analysis(y_prob[1], y_test, p_min, p_max, epsilon)
    # plt.plot(p, net_benefit, color='forestgreen', label=labels[1])
    # p, net_benefit = decision_curve_analysis(y_prob[2], y_test1, p_min, p_max, epsilon)
    # plt.plot(p, net_benefit, color='yellow', label=labels[2])
    # p, net_benefit = decision_curve_analysis(y_prob[3], y_test, p_min, p_max, epsilon)
    # plt.plot(p, net_benefit,  color='orange', label=labels[3])
    # p, net_benefit = decision_curve_analysis(y_prob[4], y_test, p_min, p_max, epsilon)
    # plt.plot(p, net_benefit, color='deeppink', label=labels[4])
    # p, net_benefit = decision_curve_analysis(y_prob[5], y_test1, p_min, p_max, epsilon)
    # plt.plot(p, net_benefit, color='red', label=labels[5])

    # Plotting Prioritise None
    plt.hlines(y=0, xmin=p_min, xmax=p_max, label='Treat None', linestyles='dotted', color='red')

    # Plotting Prioritise All
    p_all, net_benefit_all = calculate_net_benefit_all(tp_test, tn_test, p_min, p_max, epsilon)
    plt.plot(p_all, net_benefit_all, label='Treat All', linestyle='dashed', color='black')
    # p_all, net_benefit_all = calculate_net_benefit_all(tp_test1, tn_test1, p_min, p_max, epsilon)
    # plt.plot(p_all, net_benefit_all, label='Treat All', linestyle='dashed', color='black')

    # Figure Configuration
    plt.xlabel('Threshold Probability', )
    plt.ylabel('Net Benefit')
    plt.title(f'DCA of {module_name}')
    plt.ylim([net_benefit_lower, net_benefit_upper])
    plt.tick_params(axis='x', labelsize=15)
    plt.tick_params(axis='y', labelsize=15)
    axes = plt.gca()
    axes.xaxis.label.set_size(15)
    axes.yaxis.label.set_size(15)
    plt.legend(loc=1)  # 图例位置，保证在左下角
    plt.savefig(fr'D:\CodeFile\Project\Radiomics\PancreatitisV2\Plot\{save_name}_dca.tif', format='tif',
                dpi=300)

    return plt.show()


# -------------------------------------- 两模型AUC差异显著性检验 delong test --------------------------------------
class DelongTest():
    def __init__(self, preds1, preds2, label, threshold=0.05):
      '''
      preds1:the output of model1
      preds2:the output of model2
      label :the actual label
      '''
      self._preds1 = preds1
      self._preds2 = preds2
      self._label = label
      self.threshold = threshold
      self._show_result()

    def _auc(self, X, Y) -> float:
      return 1 / (len(X) * len(Y)) * sum([self._kernel(x, y) for x in X for y in Y])

    def _kernel(self, X, Y) -> float:
      '''
      Mann-Whitney statistic
      '''
      return .5 if Y == X else int(Y < X)

    def _structural_components(self, X, Y) -> list:
      V10 = [1 / len(Y) * sum([self._kernel(x, y) for y in Y]) for x in X]
      V01 = [1 / len(X) * sum([self._kernel(x, y) for x in X]) for y in Y]
      return V10, V01

    def _get_S_entry(self, V_A, V_B, auc_A, auc_B) -> float:
      return 1 / (len(V_A) - 1) * sum([(a - auc_A) * (b - auc_B) for a, b in zip(V_A, V_B)])

    def _z_score(self, var_A, var_B, covar_AB, auc_A, auc_B):
      return (auc_A - auc_B) / ((var_A + var_B - 2 * covar_AB) ** (.5) + 1e-8)

    def _group_preds_by_label(self, preds, actual) -> list:
      X = [p for (p, a) in zip(preds, actual) if a]
      Y = [p for (p, a) in zip(preds, actual) if not a]
      return X, Y

    def _compute_z_p(self):
      X_A, Y_A = self._group_preds_by_label(self._preds1, self._label)
      X_B, Y_B = self._group_preds_by_label(self._preds2, self._label)

      V_A10, V_A01 = self._structural_components(X_A, Y_A)
      V_B10, V_B01 = self._structural_components(X_B, Y_B)

      auc_A = self._auc(X_A, Y_A)
      auc_B = self._auc(X_B, Y_B)

      # Compute entries of covariance matrix S (covar_AB = covar_BA)
      var_A = (self._get_S_entry(V_A10, V_A10, auc_A, auc_A) * 1 / len(V_A10) + self._get_S_entry(V_A01, V_A01, auc_A,
                                                                                                  auc_A) * 1 / len(V_A01))
      var_B = (self._get_S_entry(V_B10, V_B10, auc_B, auc_B) * 1 / len(V_B10) + self._get_S_entry(V_B01, V_B01, auc_B,
                                                                                                  auc_B) * 1 / len(V_B01))
      covar_AB = (self._get_S_entry(V_A10, V_B10, auc_A, auc_B) * 1 / len(V_A10) + self._get_S_entry(V_A01, V_B01, auc_A,
                                                                                                     auc_B) * 1 / len(
        V_A01))

      # Two tailed test
      z = self._z_score(var_A, var_B, covar_AB, auc_A, auc_B)
      p = st.norm.sf(abs(z)) * 2

      return z, p

    def _show_result(self):
      z, p = self._compute_z_p()
      print(f"z score = {z:.5f};\np value = {p:.5f};")
      if p < self.threshold:
        print("There is a significant difference")
      else:
        print("There is NO significant difference")

# Model A (random) vs. "good" model B
# preds_A = np.array([.5, .5, .5, .5, .5, .5, .5, .5, .5, .5])
# preds_B = np.array([.2, .5, .1, .4, .9, .8, .7, .5, .9, .8])
# actual = np.array([0, 0, 0, 0, 1, 0, 1, 1, 1, 1])
# DelongTest(preds_A, preds_B, actual)


