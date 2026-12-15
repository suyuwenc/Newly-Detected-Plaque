import os
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from sklearn.model_selection import StratifiedKFold
from sklearn.metrics import roc_auc_score, roc_curve
from xgboost import XGBClassifier

from feature_selection import mix_pLAD, fea_pro


cohort_path = 'data/cohort.xlsx'
fai_path = 'data/pLAD_fai_extracted.xlsx'
vessel_path = 'data/pLAD_vessel_extracted.xlsx'

label = ['Plaque formation']
Q = ['QRISK3 score']
clinical = ['Age', 'Sex', 'Hypertension', 'Hyperlipidaemia', 'Diabetes mellitus',
            'Current smoker / previous smoker within the last year', 'Family history of CAD',
            'Statins', 'Antiplatelets', 'Beta blockers', 'Nitrates', 'Calcium channel blockers',
            'ACE inhibitors/ Angiotensin receptor blockers']
common = ['case_num', 'Cohort', 'Follow-up years', 'Tube voltages']


def model_features(df_train, radiomics):
    X = df_train[radiomics]
    y = df_train['Plaque formation']
    fea_best = fea_pro(X, y)

    # Follow-up years is the observed interval between examinations.
    return {
        'QRISK3': Q,
        'Clinical': clinical + ['Follow-up years'],
        'FRS-only': fea_best.to_list(),
        'Clin-FRS': clinical + fea_best.to_list() + ['Follow-up years']
    }


def grid_search(df_train, radiomics):
    param_grid = [
        dict(n_estimators=trees, learning_rate=0.05, max_depth=depth,
             subsample=sample, colsample_bytree=sample, objective='binary:logistic',
             tree_method='hist', random_state=5, n_jobs=1)
        for depth in [2, 3, 5]
        for trees in [100, 200]
        for sample in [1.0, 0.8]
    ]
    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=5)
    scores = {}

    for train_idx, valid_idx in cv.split(df_train, df_train['Plaque formation']):
        fold_train, fold_valid = df_train.iloc[train_idx], df_train.iloc[valid_idx]
        y_train = fold_train['Plaque formation']
        y_valid = fold_valid['Plaque formation']

        # Repeat feature selection in the training part of each fold.
        models = model_features(fold_train, radiomics)
        for name, features in models.items():
            X_train, X_valid = fold_train[features], fold_valid[features]
            fold_scores = []
            for params in param_grid:
                model = XGBClassifier(**params)
                model.fit(X_train, y_train)
                y_prob = model.predict_proba(X_valid)[:, 1]
                fold_scores.append(roc_auc_score(y_valid, y_prob))
            scores.setdefault(name, []).append(fold_scores)

    best_params = {}
    for name, fold_scores in scores.items():
        mean_auc = np.mean(fold_scores, axis=0)
        best_params[name] = param_grid[np.argmax(mean_auc)]
    return best_params


def train_model(df_train, features, params):
    X_train = df_train[features]
    y_train = df_train['Plaque formation']

    model = XGBClassifier(**params)
    model.fit(X_train, y_train)
    return model


def evaluate_model(model, df_test, features):
    X_test = df_test[features]
    y_test = df_test['Plaque formation']

    y_prob = model.predict_proba(X_test)[:, 1]
    auc, fpr, tpr = evl(y_test, y_prob)
    return auc, fpr, tpr


def evl(label, prob, n_bootstraps=1000, ci=0.95, random_seed=42):
    label = np.asarray(label)
    prob = np.asarray(prob)
    auc = roc_auc_score(label, prob)
    fpr, tpr, _ = roc_curve(label, prob)

    # Percentile bootstrap for the AUC of each fitted model
    rng = np.random.RandomState(random_seed)
    auc_list = []
    for _ in range(n_bootstraps):
        idx = rng.choice(len(label), size=len(label), replace=True)
        y_true_bs = label[idx]
        if len(np.unique(y_true_bs)) == 2:
            auc_list.append(roc_auc_score(y_true_bs, prob[idx]))

    auc_low, auc_high = np.percentile(auc_list, [(1 - ci) / 2 * 100, (1 + ci) / 2 * 100])
    return f'{auc:.3f} ({auc_low:.3f}, {auc_high:.3f})', fpr, tpr


def plot_roc(curves, save_path):
    # Plot one ROC curve per model in each test set.
    color_qrisk = '#9A2421'
    color_clinical = '#46A181'
    color_radiomic = '#174986'
    color_clinical_radiomic = '#F3B328'
    colors = {'QRISK3': color_qrisk, 'Clinical': color_clinical,
              'FRS-only': color_radiomic, 'Clin-FRS': color_clinical_radiomic}
    titles = {'internal': 'Internal test set', 'external_1': 'External test set I',
              'external_2': 'External test set II'}

    plt.rcParams.update({'font.family': 'Times New Roman', 'font.weight': 'bold',
                         'axes.labelweight': 'bold', 'axes.titleweight': 'bold'})
    fig, axes = plt.subplots(1, 3, figsize=(16, 5.4))
    fig.subplots_adjust(left=0.064, right=0.993, bottom=0.14, top=0.89, wspace=0.33)

    for ax, panel, cohort in zip(axes, 'ABC', titles):
        lines = {}
        for name in colors:
            auc, fpr, tpr = curves[cohort][name]
            lines[name], = ax.plot(fpr, tpr, color=colors[name], lw=1,
                                   label=f'{name}: {auc}')

        ax.plot([0, 1], [0, 1], 'k--', lw=1)
        ax.set(xlim=(-0.035, 1.035), ylim=(-0.035, 1.035))
        ax.xaxis.set_major_formatter('{x:.2f}')
        ax.yaxis.set_major_formatter('{x:.2f}')
        ax.set_xticks(np.linspace(0, 1, 6))
        ax.set_yticks(np.linspace(0, 1, 6))
        ax.set_xlabel('1 – Specificity', fontsize=13, labelpad=22)
        ax.set_ylabel('Sensitivity', fontsize=13, labelpad=32)
        ax.set_title(titles[cohort], fontsize=13, pad=26)
        ax.text(-0.22, 1.07, panel, fontsize=18, transform=ax.transAxes)
        ax.tick_params(labelsize=9.5)
        ax.grid(False)

        order = ['Clin-FRS', 'Clinical', 'FRS-only', 'QRISK3']
        ax.legend(handles=[lines[name] for name in order], title='AUC (95% CI)',
                  loc='lower right', frameon=False,
                  fontsize=9.5, title_fontsize=9.5,
                  handlelength=1.6, handletextpad=0.5, labelspacing=0.38)

    fig.savefig(save_path, dpi=500, pil_kwargs={'compression': 'tiff_lzw'})
    plt.close(fig)


if __name__ == '__main__':
    # Step 1. Load the cohort and match the feature tables by case number.
    df = pd.read_excel(cohort_path, usecols=label + Q + common + clinical,
                       dtype={'case_num': str}, keep_default_na=False)
    df_pLAD_fai = pd.read_excel(fai_path, dtype={'case_num': str}, keep_default_na=False)
    df_pLAD_vesse = pd.read_excel(vessel_path, dtype={'case_num': str}, keep_default_na=False)

    df_mix_pLAD = pd.merge(df_pLAD_fai, df_pLAD_vesse, on='case_num', validate='one_to_one')
    radiomics = df_mix_pLAD.filter(regex='^(fai|vessel)_pLAD_').columns
    df = mix_pLAD(df, df_mix_pLAD[['case_num'] + radiomics.to_list()])

    # Step 2. Use the Cohort column to separate the training and test sets.
    df_train = df[df['Cohort'] == 1]
    df_internal = df[df['Cohort'] == 2]
    df_External_1 = df[df['Cohort'] == 3]
    df_External_2 = df[df['Cohort'] == 4]
    df_test = {'internal': df_internal, 'external_1': df_External_1, 'external_2': df_External_2}

    # Step 3. Tune the models and select features using the training set.
    best_params = grid_search(df_train, radiomics)
    feature_sets = model_features(df_train, radiomics)
    fea_best = feature_sets['FRS-only']
    print(f'Selected features ({len(fea_best)})', fea_best)

    # Step 4. Train each model on the full training set.
    trained_models = {}
    for name in feature_sets:
        features = feature_sets[name]
        params = best_params[name]
        model = train_model(df_train, features, params)
        trained_models[name] = model

    # Step 5. Calculate the AUC, confidence interval and ROC curve for each test set.
    curves = {}
    for cohort in df_test:
        test_data = df_test[cohort]
        curves[cohort] = {}

        for name in trained_models:
            model = trained_models[name]
            features = feature_sets[name]
            auc, fpr, tpr = evaluate_model(model, test_data, features)
            curves[cohort][name] = (auc, fpr, tpr)
            print(cohort, name, 'AUC (95% CI)', auc)

    # Step 6. Save the ROC curves for the three test sets.
    os.makedirs('result', exist_ok=True)
    plot_roc(curves, 'result/roc_curves.tiff')
