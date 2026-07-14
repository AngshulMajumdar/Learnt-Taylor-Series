"""
Loaders for the seven UCI datasets used in the paper: Adult, Bank Marketing,
Skin Segmentation, SGEMM GPU Kernel Performance, Census-Income (KDD),
Appliances Energy Prediction, and Online Video Characteristics and
Transcoding Time.

All expect raw files under DATA_ROOT (default: <repo>/data/raw/<dataset>/),
laid out exactly as they come out of the official UCI zip/tarball archives
(see data/README.md for exact download links and expected file layout).

Every dataset is stratified-subsampled to N_MAX=8000 for tractable SVM/GP/
KMeans fitting, and split with a fixed random seed for reproducibility.
"""
import os
import numpy as np
import pandas as pd
from sklearn.preprocessing import StandardScaler
from sklearn.decomposition import PCA
from sklearn.model_selection import train_test_split

RNG = 42
N_MAX = 8000
DATA_ROOT = os.environ.get('TAYLOR_DATA_ROOT',
                            os.path.join(os.path.dirname(__file__), '..', '..', 'data', 'raw'))


def _p(*parts):
    return os.path.join(DATA_ROOT, *parts)


def _subsample(X, y, n_max=N_MAX):
    if len(y) <= n_max:
        return X, y
    X_sub, _, y_sub, _ = train_test_split(
        X, y, train_size=n_max, random_state=RNG, stratify=y
    )
    return X_sub, y_sub


def _bucket_rare(series, top_k=10, other_label='__other__'):
    top = series.value_counts().nlargest(top_k).index
    return series.where(series.isin(top), other_label)


def _generic_onehot_scale_pca(df, target_col, pca_dim=None, drop_cols=None,
                               numeric_override=None):
    """Infer numeric vs categorical columns, bucket high-cardinality
    categoricals, one-hot + scale + (optionally) PCA to pca_dim."""
    drop_cols = drop_cols or []
    cols = [c for c in df.columns if c != target_col and c not in drop_cols]
    num_cols, cat_cols = [], []
    for c in cols:
        if numeric_override and c in numeric_override:
            num_cols.append(c); continue
        coerced = pd.to_numeric(df[c], errors='coerce')
        (num_cols if coerced.notna().mean() > 0.99 else cat_cols).append(c)

    X_num = df[num_cols].apply(pd.to_numeric, errors='coerce').fillna(0.0).values
    X_num = StandardScaler().fit_transform(X_num)

    if cat_cols:
        cat_df = df[cat_cols].astype(str).replace('?', 'missing')
        for c in cat_cols:
            if cat_df[c].nunique() > 12:
                cat_df[c] = _bucket_rare(cat_df[c], top_k=10)
        X_cat = pd.get_dummies(cat_df, drop_first=True).values.astype(float)
        X = np.hstack([X_num, X_cat])
    else:
        X = X_num

    if pca_dim is not None and X.shape[1] > pca_dim:
        X = PCA(n_components=pca_dim, random_state=RNG).fit_transform(X)
    return X


# ---------------------------------------------------------------------
# Adult / Census Income
# ---------------------------------------------------------------------
def load_adult():
    cols = ['age', 'workclass', 'fnlwgt', 'education', 'education_num',
            'marital_status', 'occupation', 'relationship', 'race', 'sex',
            'capital_gain', 'capital_loss', 'hours_per_week',
            'native_country', 'income']
    df1 = pd.read_csv(_p('adult', 'adult.data'), names=cols,
                       sep=r',\s*', engine='python', na_values='?')
    df2 = pd.read_csv(_p('adult', 'adult.test'), names=cols,
                       sep=r',\s*', engine='python', na_values='?', skiprows=1)
    df2['income'] = df2['income'].str.rstrip('.')
    df = pd.concat([df1, df2], ignore_index=True).dropna()

    df['native_country'] = np.where(df['native_country'] == 'United-States', 'US', 'Other')
    cat_cols = ['workclass', 'marital_status', 'occupation', 'relationship',
                'race', 'sex', 'native_country']
    num_cols = ['age', 'education_num', 'capital_gain', 'capital_loss', 'hours_per_week']
    X = _generic_onehot_scale_pca(df, target_col='income', pca_dim=15,
                                   drop_cols=[c for c in df.columns
                                              if c not in cat_cols + num_cols + ['income']])
    y = (df['income'] == '>50K').astype(int).values
    return _subsample(X, y)


# ---------------------------------------------------------------------
# Bank Marketing (bank-additional-full)
# ---------------------------------------------------------------------
def load_bank_marketing():
    path = _p('bank_marketing', 'bank-additional', 'bank-additional-full.csv')
    df = pd.read_csv(path, sep=';')
    df.columns = [c.replace('.', '_') for c in df.columns]
    # 'duration' is only known after the call completes: standard leakage
    # feature for this dataset, dropped for a realistic predictive task.
    cat_cols = ['job', 'marital', 'education', 'default', 'housing', 'loan',
                'contact', 'month', 'day_of_week', 'poutcome']
    num_cols = ['age', 'campaign', 'pdays', 'previous', 'emp_var_rate',
                'cons_price_idx', 'cons_conf_idx', 'euribor3m', 'nr_employed']
    X = _generic_onehot_scale_pca(df, target_col='y', pca_dim=15,
                                   drop_cols=[c for c in df.columns
                                              if c not in cat_cols + num_cols + ['y']])
    y = (df['y'] == 'yes').astype(int).values
    return _subsample(X, y)


# ---------------------------------------------------------------------
# Skin Segmentation
# ---------------------------------------------------------------------
def load_skin_segmentation():
    df = pd.read_csv(_p('skin_segmentation', 'Skin_NonSkin.txt'),
                      sep='\t', names=['B', 'G', 'R', 'label'])
    X = StandardScaler().fit_transform(df[['B', 'G', 'R']].values.astype(float))
    y = (df['label'] == 1).astype(int).values  # 1=skin, 2=non-skin
    return _subsample(X, y)


# ---------------------------------------------------------------------
# SGEMM GPU Kernel Performance (binarized at median runtime)
# ---------------------------------------------------------------------
def load_sgemm():
    df = pd.read_csv(_p('sgemm_gpu', 'sgemm_product.csv'))
    run_cols = [c for c in df.columns if c.startswith('Run')]
    mean_runtime = df[run_cols].mean(axis=1)
    y = (mean_runtime > mean_runtime.median()).astype(int).values
    feat_cols = [c for c in df.columns if c not in run_cols]
    X = StandardScaler().fit_transform(df[feat_cols].values.astype(float))
    return _subsample(X, y)


# ---------------------------------------------------------------------
# Census-Income (KDD)
# ---------------------------------------------------------------------
def load_census_income_kdd():
    names = [f'c{i}' for i in range(41)] + ['income']
    df1 = pd.read_csv(_p('census_income_kdd', 'census-income.data'),
                       names=names, sep=r',\s*', engine='python')
    df2 = pd.read_csv(_p('census_income_kdd', 'census-income.test'),
                       names=names, sep=r',\s*', engine='python')
    df = pd.concat([df1, df2], ignore_index=True)
    y = (df['income'].str.strip().str.rstrip('.') == '50000+').astype(int).values
    X = _generic_onehot_scale_pca(df, target_col='income', pca_dim=20)
    return _subsample(X, y)


# ---------------------------------------------------------------------
# Appliances Energy Prediction (binarized at median usage)
# ---------------------------------------------------------------------
def load_appliances_energy():
    df = pd.read_csv(_p('appliances_energy', 'energydata_complete.csv'))
    df.columns = [c.strip() for c in df.columns]
    appliances = pd.to_numeric(df['Appliances'], errors='coerce')
    y = (appliances > appliances.median()).astype(int).values
    X = _generic_onehot_scale_pca(df, target_col='Appliances', pca_dim=None,
                                   drop_cols=['date'])
    return _subsample(X, y)


# ---------------------------------------------------------------------
# Online Video Characteristics and Transcoding Time (binarized at median)
# ---------------------------------------------------------------------
def load_video_transcoding():
    df = pd.read_csv(_p('video_transcoding', 'transcoding_mesurment.tsv'), sep='\t')
    df.columns = [c.strip('"') for c in df.columns]
    utime = pd.to_numeric(df['utime'], errors='coerce')
    y = (utime > utime.median()).astype(int).values
    X = _generic_onehot_scale_pca(df, target_col='utime', pca_dim=None, drop_cols=['id'])
    return _subsample(X, y)


def get_uci_datasets():
    return {
        'adult': load_adult(),
        'bank_marketing': load_bank_marketing(),
        'skin_segmentation': load_skin_segmentation(),
        'sgemm_gpu': load_sgemm(),
        'census_income_kdd': load_census_income_kdd(),
        'appliances_energy': load_appliances_energy(),
        'video_transcoding': load_video_transcoding(),
    }


if __name__ == '__main__':
    for name, (X, y) in get_uci_datasets().items():
        vals, counts = np.unique(y, return_counts=True)
        print(f"{name:20s} n={X.shape[0]:6d} d={X.shape[1]:3d} "
              f"classes={dict(zip(vals.tolist(), counts.tolist()))}")
