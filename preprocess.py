import pandas as pd
import numpy as np
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.model_selection import StratifiedKFold, train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import FunctionTransformer, OneHotEncoder, StandardScaler

TARGET = 'hospdead'
SEED = 42
TEST_SIZE = 0.2
N_FOLDS = 5

LOG_COLS = [
    'bili', # right skew
    'wblc', # right skew
    'crea', # right skew
    'glucose', # right skew
    'bun', # right skew
]

NUM_COLS = [
    'age',
    'edu',
    'scoma', # score 0-100, mostly 0
    'avtisst',
    'sps',
    'aps',
    'hday', # mostly 1
    'meanbp',
    'hrt',
    'resp',
    'temp',
    'pafi',
    'alb',
    'sod',
    'ph',
    'urine',
    'adlp', # score from 0-7
    'adls', # score from 0-7
    'num.co', # count from 0-9
    'diabetes', # binary annotation
    'dementia', # binary annotation
]

CAT_COLS = [
    'sex', # 2 categories
    'dzgroup', # 8 categories
    'income', # 4 categories
    'race', # 5 categories
    'ca', # 3 categories
]


def split_data(df):
    # stratify by target, so train and test keep the same death rate
    train_df, test_df = train_test_split(
        df, test_size=TEST_SIZE, stratify=df[TARGET], random_state=SEED)
    return train_df, test_df


def get_fold():
    return StratifiedKFold(n_splits=N_FOLDS, shuffle=True, random_state=SEED)


def clean_raw(df):
    df = df.copy()
    # unreasonable values, treat as missing (nan)
    df.loc[df['alb'] > 10, 'alb'] = np.nan # alb over 10
    df.loc[df['wblc'] == 0, 'wblc'] = np.nan # white blood cell should over 0
    df.loc[df['glucose'] == 0, 'glucose'] = np.nan # glucose should over 0
    return df


def build_preprocessor():
    log_pipe = Pipeline([
        ('log', FunctionTransformer(np.log1p, feature_names_out='one-to-one')),
        ('impute', SimpleImputer(strategy='median', add_indicator=True)),
        ('scale', StandardScaler()),
    ])

    num_pipe = Pipeline([
        ('impute', SimpleImputer(strategy='median', add_indicator=True)),
        ('scale', StandardScaler()),
    ])

    cat_pipe = Pipeline([
        ('impute', SimpleImputer(strategy='constant', fill_value='missing')),
        ('onehot', OneHotEncoder(drop='if_binary', min_frequency=100,
                                 handle_unknown='infrequent_if_exist', sparse_output=False)),
    ])

    columns = ColumnTransformer([
        ('log', log_pipe, LOG_COLS),
        ('num', num_pipe, NUM_COLS),
        ('cat', cat_pipe, CAT_COLS),
    ], remainder='drop')

    return Pipeline([
        ('clean', FunctionTransformer(clean_raw)),
        ('columns', columns),
    ])


# The main serves as example usage of preprocess
if __name__ == "__main__":

    df = pd.read_csv('support2.csv')
    print(f"raw data: {df.shape}")

    # split data
    print("=====================")
    train_df, test_df = split_data(df)
    print(f"train: {train_df.shape}, death rate {train_df[TARGET].mean():.3f}")
    print(f"test: {test_df.shape}, death rate {test_df[TARGET].mean():.3f}")

    X_train = train_df.drop(columns=[TARGET])
    y_train = train_df[TARGET]
    X_test = test_df.drop(columns=[TARGET])

    # preprocess data
    print("=====================")
    prep = build_preprocessor()
    X_train_preprocessed = prep.fit_transform(X_train)
    X_test_preprocessed = prep.transform(X_test)
    print(f"train after preprocess: {X_train_preprocessed.shape}, nan count {np.isnan(X_train_preprocessed).sum()}")
    print(f"test after preprocess: {X_test_preprocessed.shape}, nan count {np.isnan(X_test_preprocessed).sum()}")

    feature_names = prep.named_steps['columns'].get_feature_names_out()
    print(f"first 10 features: {list(feature_names[:10])}")

    # get universol fold
    print("=====================")
    fold = get_fold()
    for i, (train_idx, val_idx) in enumerate(fold.split(X_train, y_train)):
        print(f"fold {i}: train {len(train_idx)}, val {len(val_idx)}, val death rate {y_train.iloc[val_idx].mean():.3f}")
