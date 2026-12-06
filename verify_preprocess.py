import pandas as pd

from preprocess import (
    TARGET,
    LOG_COLS,
    NUM_COLS,
    CAT_COLS,

    split_data,
    get_fold,
)

FEATURES = LOG_COLS + NUM_COLS + CAT_COLS

if __name__ == '__main__':
    df = pd.read_csv('support2.csv')
    train, test = split_data(df)

    X_train = train.drop(columns=[TARGET])
    y_train = train[TARGET]

    # Feature leakage
    print('Feature leakage ================')
    print('Is target included in features? ', TARGET in FEATURES)

    # Train/test leakage
    print('Train/test leakage ==============')
    overlap = set(train.index).intersection(test.index)
    print('How many overlapping samples? ', len(overlap))

    # Cross-validation leakage
    print('Cross-validation leakage ============')
    for i, (fit_idx, val_idx) in enumerate(get_fold().split(X_train, y_train)):
        print(f'In fold {i + 1}:')

        overlap = set(fit_idx).intersection(val_idx)
        print('How many overlapping samples? ', len(overlap))