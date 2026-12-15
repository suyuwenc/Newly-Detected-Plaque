import numpy as np
from scipy.stats import mannwhitneyu
from sklearn.model_selection import StratifiedKFold
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score


def mix_pLAD(df, df_pLAD):
    df = df.set_index('case_num', verify_integrity=True)
    df_pLAD = df_pLAD.set_index('case_num', verify_integrity=True)
    df_mix = df.join(df_pLAD.loc[df.index])

    # Adjust non-shape features to 120 kVp.
    pLAD_columns = [col for col in df_pLAD.columns if '_shape_' not in col]
    mask_100 = df_mix['Tube voltages'] == 100
    mask_140 = df_mix['Tube voltages'] == 140
    df_mix.loc[mask_100, pLAD_columns] = df_mix.loc[mask_100, pLAD_columns] / 1.11485
    df_mix.loc[mask_140, pLAD_columns] = df_mix.loc[mask_140, pLAD_columns] * 1.12239
    return df_mix


def correlation_filter(df, threshold=0.9):
    # Spearman correlation, with average ranks for ties
    corr_matrix = np.abs(np.corrcoef(df.rank().T))
    upper = np.triu(np.atleast_2d(corr_matrix), k=1)
    to_drop = df.columns[(upper > threshold).any(axis=0)]
    return df.drop(to_drop, axis=1)


def feature_filter(X, y):
    # Low variance within each feature class
    feature_type = np.select(
        [X.columns.str.contains('_firstorder_'), X.columns.str.contains('_shape_')],
        ['firstorder', 'shape'], default='texture')
    variance = X.var(ddof=0)
    threshold = 0.01 * variance.groupby(feature_type).transform('median')
    X_var_df = X.loc[:, variance > threshold]
    X_uncorr_df = correlation_filter(X_var_df)

    # Mann-Whitney U test
    p = mannwhitneyu(X_uncorr_df[y == 1], X_uncorr_df[y == 0],
                     alternative='two-sided', method='asymptotic', axis=0).pvalue
    return X_uncorr_df.loc[:, p < 0.05]


def fea_pro(input_X, input_y, k=20):
    # Cross-validated LASSO logistic regression
    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=5)
    Cs = np.logspace(-4, 4, 25)
    scores = []
    model = LogisticRegression(penalty='l1', solver='liblinear', max_iter=5000, random_state=5)

    for train_idx, valid_idx in cv.split(input_X, input_y):
        y_train, y_valid = input_y.iloc[train_idx], input_y.iloc[valid_idx]
        X_train = feature_filter(input_X.iloc[train_idx], y_train)
        X_valid = input_X.iloc[valid_idx][X_train.columns]

        scaler = StandardScaler()
        X_train = scaler.fit_transform(X_train)
        X_valid = scaler.transform(X_valid)

        fold_scores = []
        for C in Cs:
            model.set_params(C=C).fit(X_train, y_train)
            y_prob = model.predict_proba(X_valid)[:, 1]
            fold_scores.append(roc_auc_score(y_valid, y_prob))
        scores.append(fold_scores)

    # Refit on these training rows only. Require at least k nonzero terms.
    X_selected = feature_filter(input_X, input_y)
    X_train = StandardScaler().fit_transform(X_selected)
    mean_auc = dict(zip(Cs, np.mean(scores, axis=0)))
    coef = {}
    for C in Cs:
        model.set_params(C=C).fit(X_train, input_y)
        if np.count_nonzero(model.coef_) >= k:
            coef[C] = np.abs(model.coef_[0])

    # Choose C by validation AUC, then take the k largest absolute coefficients.
    print(f'LASSO fits with at least {k} nonzero features: {len(coef)}/{len(Cs)}')
    best_C = max(coef, key=mean_auc.get)
    keep = np.argsort(-coef[best_C], kind='stable')[:k]
    return X_selected.columns[keep]
