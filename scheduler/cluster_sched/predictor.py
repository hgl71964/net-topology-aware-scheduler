import os
import random
import pickle
import pandas as pd
import numpy as np
import warnings
from datetime import datetime, timedelta
import matplotlib.dates as mdates

from time import time

from sklearn.metrics import mean_squared_error, mean_absolute_error
from sklearn.model_selection import train_test_split, GridSearchCV, RandomizedSearchCV
from sklearn.preprocessing import OneHotEncoder, LabelEncoder
from sklearn.ensemble import BaggingRegressor
import joblib

import matplotlib.pyplot as plt

import argparse


def parse_args():
    parser = argparse.ArgumentParser()

    parser.add_argument('--seed', type=int, default=0)
    parser.add_argument('-n', type=int, default=200)
    parser.add_argument('-q', type=float, default=None)
    parser.add_argument('-f', type=str, default=None, help='data dir')
    parser.add_argument(
        '--load_dir',
        type=str,
        default='lgb_cache',
    )
    parser.add_argument('-c', action='store_true', help='cache')
    parser.add_argument('--plot', action='store_true')
    parser.add_argument('--downsample', type=int, default=1000)
    parser.add_argument('--train_size', type=float, default=0.8)
    parser.add_argument('--interval', type=int, default=None)
    #parser.add_argument('-f',
    #                    metavar='N',
    #                    type=str,
    #                    nargs='*',
    #                    default=['cluster_data/test.csv',
    #                    ],
    #                    help='')
    args = parser.parse_args()
    return args


def select_col_by(df, col_name, col_value):
    return df[df[col_name] == col_value]


def filter_cols(df):
    to_drop = [
        'trial_id',
        'library',
        'trial_stay_status',
        'arnold_ray',
        'status',
        'time',
        #'bytedrive_volumes',
    ]
    for drop in to_drop:
        if isinstance(df, pd.DataFrame):
            if drop in df.columns:
                df = df.drop(drop, axis=1)
        elif isinstance(df, pd.Series):
            if drop in df.index:
                df = df.drop(drop)
    return df


def filter_priority(df):
    return df[df['priority'] == 100]


def categoricalize(df):
    #cat_col = df.select_dtypes(include=['object']).columns
    cat_col = [
        'bytedrive_volumes', 'bytedrive_volume_count', 'trial_owner',
        'task_owner', 'is_distributed', 'rt_framework', 'job_psm'
    ]

    print(f'categoricalize: {cat_col}')
    for col in cat_col:
        df[col] = df[col].astype('category')
    return df


def transform_priority(df):

    def f(val):
        try:
            v = int(val)
        except:
            v = -1
        return v

    df['priority'] = df['priority'].apply(f)
    return df


def transform_and_filter_target(df, q, interval):
    print(f'quantile {q}; interval: {interval}')
    assert interval is not None

    def f(val):
        try:
            # convert to mins
            v = float(val) // 60

            # interval every x mins
            #v = v // 20
            #v = v // 10
            v = v // interval

            #v = min(v, 11) # cap at 11
        except:
            v = -1
        return v

    df['target'] = df['duration_second'].apply(f)
    df = df[df['target'] >= 0]

    #
    # exclude very long jobs;
    #
    # 82% -> 118
    # 86% -> 177
    # 90% -> 241
    # 92% -> 302
    # 95% -> 455
    # 96% -> 533
    # 97% -> 672
    if q is not None:
        df = df[df['target'] < df['target'].quantile(q)]
    return df


def load_model(dir_name, n):
    models = [joblib.load(f'{dir_name}/lgbm_model_{i}.pkl') for i in range(n)]
    return models


def read_data(folder_path):
    if not os.path.exists(folder_path):
        raise FileNotFoundError(
            f"The folder path {folder_path} does not exist.")
    if not os.path.isdir(folder_path):
        raise NotADirectoryError(f"{folder_path} is not a directory.")

    file_list = []
    for root, dirs, files in os.walk(folder_path):
        for file in files:
            file_list.append(os.path.join(root, file))

    data = []
    for file in file_list:
        df = pd.read_csv(file)
        data.append(df)
    data = pd.concat(data, axis=0)
    return data


def encode_label(df, load_path=None):
    # to_encode = ['bytedrive_volumes']
    # if load_path is not None:
    #     with open(load_path, 'rb') as f:
    #         encoder = pickle.load(f)
    #     transformed = encoder.transform(df[to_encode]).toarray()
    # else:
    #     encoder = OneHotEncoder()
    #     transformed = encoder.fit_transform(df[to_encode]).toarray()
    #     with open('lgb_cache/onehot_encoder.pkl', 'wb') as f:
    #         pickle.dump(encoder, f)
    # return transformed

    label_encoder = LabelEncoder()
    to_encode = [
        'bytedrive_volumes', 'bytedrive_volume_count', 'trial_owner',
        'task_owner', 'is_distributed', 'rt_framework', 'job_psm'
    ]
    for col in to_encode:
        df[col] = label_encoder.fit_transform(df[col])
    return df


class Predictor:
    confident_bound = {90: 1.645, 95: 1.960, 98: 2.326, 99: 2.576, 99.9: 3.291}

    def __init__(self, f):
        self.models = None
        if f is not None:
            self.models = load_model(f, 10)

    def predict(self, X, conf=None):
        y_pred_bagging = [model.predict(X) for model in self.models]
        y_pred_mean = np.mean(y_pred_bagging, axis=0)
        if conf is not None:
            y_pred_std = np.std(y_pred_bagging, axis=0)
            return y_pred_mean + Predictor.confident_bound[conf] * y_pred_std
        return y_pred_mean


def main():
    import lightgbm as lgb
    from lightgbm import train as lgb_train
    args = parse_args()
    random.seed(args.seed)
    np.random.seed(args.seed)
    warnings.filterwarnings("ignore", category=FutureWarning)

    data = read_data(args.f)

    # select + filter
    data = select_col_by(data, 'status', 'finished')
    data = transform_priority(data)
    # data = filter_priority(data)
    data = transform_and_filter_target(data, args.q, args.interval)
    data = encode_label(data)
    data = categoricalize(data)
    data['time'] = pd.to_datetime(data['time'])
    data = data.sort_values(by='time')
    data.reset_index(drop=True, inplace=True)
    print(f'features {data.columns}')

    # prepare
    X = filter_cols(data)
    X = X.drop('duration_second', axis=1).drop('target', axis=1)
    y = data['target']
    print(data['target'].describe())

    split_index = int(args.train_size * len(data))
    X_train = X.iloc[:split_index]
    X_test = X.iloc[split_index:]
    y_train = y.iloc[:split_index]
    y_test = y.iloc[split_index:]

    #X_train, X_test, y_train, y_test = train_test_split(
    #    X,
    #    y,
    #    test_size=0.2,
    #    random_state=42,
    #)

    # lgb_train = lgb.Dataset(X_train, y_train)
    # lgb_val = lgb.Dataset(X_test, y_test, reference=lgb_train)

    #params = {
    #    'objective': 'regression',
    #    'metric': {'l2', 'l1'},
    #    'num_leaves': 31,
    #    'learning_rate': 0.05,
    #}
    params = {
        'objective': 'regression',
        'metric': 'rmse',

        # disable warning info
        'verbose': -1,
    }
    param_grid = {
        'n_estimators': [100, 500, 1000, 2000],
        'learning_rate': [0.01, 0.05, 0.1, 0.2],
        'max_depth': [-1, 3, 5, 7, 10, 16, 31],
        'num_leaves': [31, 63, 100, 127, 200],
        'reg_alpha': [0, 0.2, 0.5, 1],
        'reg_lambda': [0, 0.2, 0.5, 1],
        'min_child_samples': [10, 20, 50],
        'subsample': [0.8, 0.9, 1.0],
        'colsample_bytree': [0.8, 0.9, 1.0],
    }

    if args.c:
        models = load_model(f'{args.load_dir}', 10)
    else:
        t1 = time()
        gbm = lgb.LGBMRegressor(**params)
        # cv = GridSearchCV(estimator=gbm,
        #                            param_grid=param_grid,
        #                            cv=3,
        #                            scoring='neg_mean_squared_error')

        #NOTE: https://scikit-learn.org/1.5/modules/generated/sklearn.model_selection.RandomizedSearchCV.html
        cv = RandomizedSearchCV(
            estimator=gbm,
            param_distributions=param_grid,
            n_iter=args.n,  # 50 -> 2h
            scoring=
            'neg_root_mean_squared_error',  # Use RMSE as the scoring metric
            cv=5,  # 5-fold cross-validation
            verbose=2,
            random_state=42,
            #n_jobs=-1  # Use all available cores
        )
        cv.fit(X_train, y_train)
        t2 = time()
        print(f'best params {cv.best_params_}; time {(t2-t1)//60}mins')
        best_params = cv.best_params_

        ## retrain single model
        #model = lgb.train(
        #    best_params,
        #    lgb_train,
        #    num_boost_round=2000,
        #    valid_sets=[lgb_train, lgb_val],
        #    callbacks=[
        #        lgb.early_stopping(stopping_rounds=50),
        #])
        #models = [model]

        # 0.86
        # best_params = {
        #     'n_estimators':2000,
        #     'learning_rate': 0.1,
        #     'max_depth': -1,
        #     'num_leaves': 200,
        #     'reg_alpha': 0,
        #     'reg_lambda': 1,
        #     'min_child_samples': 20,
        #     'subsample': 0.8,
        #     'colsample_bytree': 1.0,
        # }

        # 0.82 4-months
        #best_params = {
        #    'n_estimators': 2000,
        #    'learning_rate': 0.1,
        #    'max_depth': 31,
        #    'num_leaves': 200,
        #    'reg_alpha': 0.5,
        #    'reg_lambda': 0.5,
        #    'min_child_samples': 10,
        #    'subsample': 0.8,
        #    'colsample_bytree': 0.9,
        #}
        t1 = time()

        ## bagging
        base_model = lgb.LGBMRegressor(**{
            **best_params,
            **params
        },
                                       #early_stopping_rounds=30,
                                       )
        model = BaggingRegressor(
            estimator=base_model,
            n_estimators=10,
            random_state=42,
        )
        model.fit(
            X_train,
            y_train,
            #eval_set=[(X_test, y_test)],  # Use X_test and y_test for early stopping
            #eval_metric='rmse',  # Specify the evaluation metric (e.g., RMSE for regression)
        )
        models = [m for m in model.estimators_]
        t2 = time()
        print(f'retrain time {(t2-t1)//60}mins')

    # test
    # y_pred = model.predict(X_test, num_iteration=model.best_iteration)
    # rmse = np.sqrt(mean_squared_error(y_test, y_pred))
    # print(f'Root Mean Squared Error on Test Set after tuning: {rmse:.4f}')

    # single pred: X_test.iloc[0].to_frame().T
    t1 = time()
    X_test = X_test[::args.downsample]
    y_test = y_test[::args.downsample]

    y_pred_bagging = [model.predict(X_test) for model in models]
    y_pred_mean = np.mean(y_pred_bagging, axis=0)
    y_pred_std = np.std(y_pred_bagging, axis=0)
    rmse = np.sqrt(mean_squared_error(y_test, y_pred_mean))

    # Compute RRMSE
    mean_y_test = np.mean(y_test)
    rrmse = (rmse /
             mean_y_test) * 100  # Multiply by 100 to express as a percentage
    t2 = time()

    print(f"RMSE: {rmse:.4f}")
    print(f"RRMSE: {rrmse:.2f}%")
    print(f'time {(t2-t1):.2f}s')
    #y_upper = y_pred_mean + 1.96 * y_pred_std
    #propotion = np.mean(y_upper > y_test)

    # cache
    if not args.c:
        if not os.path.exists(f'{args.load_dir}'):
            os.makedirs(f'{args.load_dir}')
        for i, estimator in enumerate(model.estimators_):
            joblib.dump(estimator, f'{args.load_dir}/lgbm_model_{i}.pkl')
            #pickle.dump(model, file)
        print(f'model saved tof {args.load_dir}')

    if args.plot:

        confidence_interval = 3.291 * y_pred_std
        y_pred_upper = y_pred_mean + confidence_interval
        y_pred_lower = y_pred_mean - confidence_interval

        # Plotting
        time_series = data.iloc[split_index:]['time']
        time_series = time_series[::args.downsample]

        plt.figure(figsize=(5, 3))

        # Fill between for uncertainty
        #plt.fill_between(time_series, y_pred_upper, y_pred_lower, color='gray', alpha=0.2, label='Uncertainty')
        plt.fill_between(time_series,
                         y_pred_upper,
                         y_pred_mean,
                         color='gray',
                         alpha=0.6,
                         label='Uncertainty')

        # Plot predicted and actual values
        plt.plot(time_series,
                 y_pred_mean,
                 label='Predicted',
                 color='blue',
                 linewidth=2)
        plt.plot(time_series,
                 y_test,
                 label='Actual',
                 color='red',
                 linestyle='--',
                 linewidth=2)

        # Formatting the plot
        # plt.xlabel('Time', fontsize=14, fontname='Times New Roman')
        # plt.ylabel('Value', fontsize=14, fontname='Times New Roman')
        #plt.title('Predicted vs Actual Values with Uncertainty', fontsize=16, fontname='Times New Roman')

        # Format x-axis to show dates properly
        plt.gca().xaxis.set_major_locator(mdates.AutoDateLocator())
        #plt.gca().xaxis.set_major_formatter(mdates.DateFormatter('%Y-%m-%d'))
        plt.gca().xaxis.set_major_formatter(mdates.DateFormatter('%m-%d'))
        plt.xticks(rotation=45, fontsize=16, fontname='Times New Roman')
        plt.yticks(fontsize=16, fontname='Times New Roman')

        # Add grid lines
        plt.grid(True, linestyle='--', alpha=0.6)

        # Add legend
        #plt.legend(fontsize=16, frameon=False)
        plt.legend(fontsize=12,
                   frameon=False,
                   bbox_to_anchor=(0.5, 1.3),
                   loc='upper center',
                   ncol=3)

        # Adjust layout to prevent overlap
        plt.tight_layout()

        # Adding title and labels
        # plt.title('Prediction vs Actual Values')
        # plt.xlabel('Index')
        # plt.ylabel('Value')

        plt.savefig('/Users/bytedance/Desktop/materials/pred-gbm.pdf', dpi=300, bbox_inches='tight')
        plt.show()


if __name__ == "__main__":
    main()
