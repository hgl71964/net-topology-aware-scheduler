import os
import random
import pickle
import pandas as pd
import numpy as np
import warnings
from datetime import datetime, timedelta
import matplotlib.pyplot as plt
import matplotlib.dates as mdates

from time import time

from sklearn.metrics import mean_squared_error, mean_absolute_error
from sklearn.model_selection import train_test_split, GridSearchCV, RandomizedSearchCV
from sklearn.preprocessing import OneHotEncoder, StandardScaler, LabelEncoder
from sklearn.compose import ColumnTransformer

import argparse

import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader, TensorDataset


class DurationPredictionModel(nn.Module):

    def __init__(self, input_size):
        super(DurationPredictionModel, self).__init__()
        self.fc1 = nn.Linear(input_size, 256)
        self.fc2 = nn.Linear(256, 128)
        self.fc3 = nn.Linear(128, 64)
        self.fc4 = nn.Linear(64, 1)
        self.relu = nn.ReLU()

    def forward(self, x):
        x = self.relu(self.fc1(x))
        x = self.relu(self.fc2(x))
        x = self.relu(self.fc3(x))
        x = self.fc4(x)
        return x


def parse_args():
    parser = argparse.ArgumentParser()

    parser.add_argument('--seed', type=int, default=0)
    parser.add_argument('--epochs', type=int, default=128)
    parser.add_argument('--bsz', type=int, default=64)

    parser.add_argument('-f', type=str, default=None, help='data dir')
    parser.add_argument('-c', action='store_true', help='cache')
    parser.add_argument('-q', type=float, default=None)
    parser.add_argument('--interval', type=int, default=None)
    parser.add_argument('--plot', action='store_true')
    parser.add_argument('--train_size', type=float, default=0.8)
    parser.add_argument('--downsample', type=int, default=1000)
    #parser.add_argument('-p', type=float, default=0.92)
    #parser.add_argument('-f',
    #                    metavar='N',
    #                    type=str,
    #                    nargs='*',
    #                    default=['cluster_data/test.csv',
    #                    ],
    #                    help='')
    args = parser.parse_args()
    return args


def format_size(size_in_bytes):
    if size_in_bytes < 1024:
        return f"{size_in_bytes} B"
    elif size_in_bytes < 1024 * 1024:
        return f"{size_in_bytes / 1024:.2f} KB"
    elif size_in_bytes < 1024 * 1024 * 1024:
        return f"{size_in_bytes / (1024 * 1024):.2f} MB"
    else:
        return f"{size_in_bytes / (1024 * 1024 * 1024):.2f} GB"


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


def transform_time(df):
    # def f(val):
    #     return datetime.strptime(val, '%Y-%m-%d %H:%M:%S')
    # df['time'] = df['time'].apply(f)
    df['time'] = pd.to_datetime(df['time'])
    return df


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


def load_model(dir_name, n=50, input_size=None):
    model = DurationPredictionModel(input_size)
    model.load_state_dict(torch.load('lgb_cache/model.pth'))
    model.eval()
    return model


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
        self.models = load_model(f)

    def predict(self, X, conf=None):
        y_pred_bagging = [model.predict(X) for model in self.models]
        y_pred_mean = np.mean(y_pred_bagging, axis=0)
        if conf is not None:
            y_pred_std = np.std(y_pred_bagging, axis=0)
            return y_pred_mean + Predictor.confident_bound[conf] * y_pred_std
        return y_pred_mean


def main():
    args = parse_args()
    random.seed(args.seed)
    np.random.seed(args.seed)
    warnings.filterwarnings("ignore", category=FutureWarning)

    data = read_data(args.f)

    # select + filter
    data = select_col_by(data, 'status', 'finished')
    data = transform_priority(data)
    data = transform_and_filter_target(data, args.q, args.interval)
    data = encode_label(data)
    data = categoricalize(data)
    data['time'] = pd.to_datetime(data['time'])
    data = data.sort_values(by='time')
    data.reset_index(drop=True, inplace=True)
    print(f'features {data.columns}')

    # Identify categorical and numerical columns
    categorical_cols = [
        'trial_owner',
        'task_owner',
        'is_distributed',
        'rt_framework',
        'job_psm',
        'priority',
        'bytedrive_volumes',
    ]
    numerical_cols = [
        'bytedrive_volume_count',
        'request_cpus',
        'request_gpus',
    ]

    # Preprocessing pipeline
    # 1. One-hot encode categorical columns
    # 2. Standardize numerical columns
    X = filter_cols(data)
    X = X.drop('duration_second', axis=1).drop('target', axis=1)
    preprocessor = ColumnTransformer(transformers=[
        ('num', StandardScaler(), numerical_cols),
        #('cat', OneHotEncoder(handle_unknown='ignore'), categorical_cols)
        ('cat', OneHotEncoder(), categorical_cols),
    ])
    X = preprocessor.fit_transform(X)

    # Calculate the size of the transformed dataframe in bytes
    size_in_bytes = X.data.nbytes
    print(f"Size of the transformed dataframe: {format_size(size_in_bytes)}")
    #print(f'features {data.columns}')

    # prepare
    #X = data.drop('duration_second', axis=1).drop('target', axis=1)
    y = data['target']
    print(data['target'].describe())

    #split_index = int(args.train_size * len(data))
    #X_train = X.iloc[:split_index]
    #X_test = X.iloc[split_index:]
    #y_train = y.iloc[:split_index]
    #y_test = y.iloc[split_index:]
    X_train, X_test, y_train, y_test = train_test_split(
        X,
        y,
        test_size=1-args.train_size,
        random_state=42,
    )


    X_train_tensor = torch.tensor(X_train.toarray(), dtype=torch.float32)
    X_test_tensor = torch.tensor(X_test.toarray(), dtype=torch.float32)
    y_train_tensor = torch.tensor(y_train.values,
                                  dtype=torch.float32).view(-1, 1)
    y_test_tensor = torch.tensor(y_test.values,
                                 dtype=torch.float32).view(-1, 1)

    # Create DataLoader for training and testing
    train_data = TensorDataset(X_train_tensor, y_train_tensor)
    test_data = TensorDataset(X_test_tensor, y_test_tensor)

    train_loader = DataLoader(train_data, batch_size=args.bsz, shuffle=True)
    #test_loader = DataLoader(test_data, batch_size=args.bsz, shuffle=False)
    val_loader = DataLoader(test_data, batch_size=args.bsz, shuffle=False)

    # Assuming X_train, X_val, y_train, y_val are preprocessed and split data
    # train_data = TensorDataset(torch.tensor(X_train.values, dtype=torch.float32), torch.tensor(y_train.values, dtype=torch.float32))
    # val_data = TensorDataset(torch.tensor(X_test.values, dtype=torch.float32), torch.tensor(y_test.values, dtype=torch.float32))

    # train_loader = DataLoader(train_data, batch_size=args.bsz, shuffle=True)
    # val_loader = DataLoader(val_data, batch_size=args.bsz, shuffle=False)

    if args.c:
        model = load_model('lgb_cache', n=None, input_size=5718)
        criterion = nn.MSELoss()
    else:
        t1 = time()
        input_size = X_train.shape[1]
        print(f'{input_size=}')
        model = DurationPredictionModel(input_size)

        # Define loss and optimizer
        criterion = nn.MSELoss()
        optimizer = optim.Adam(model.parameters(), lr=1e-4)

        # Training loop
        num_epochs = args.epochs
        for epoch in range(num_epochs):
            model.train()
            for inputs, targets in train_loader:
                optimizer.zero_grad()
                outputs = model(inputs)
                loss = criterion(outputs, targets.view(-1, 1))
                loss.backward()
                optimizer.step()

            # Validation
            model.eval()
            val_loss = 0
            with torch.no_grad():
                for inputs, targets in val_loader:
                    outputs = model(inputs)
                    val_loss += criterion(outputs, targets.view(-1, 1)).item()
            val_loss /= len(val_loader)
            rmse = np.sqrt(val_loss)  # Root Mean Squared Error
            print(
                f'Epoch {epoch+1}/{num_epochs}, Loss: {loss.item()}, Val Loss: {val_loss}; rmse: {rmse:.2f}'
            )

        t2 = time()
        print(f'retrain time {(t2-t1)//60}mins')

    model.eval()
    test_loss = 0
    with torch.no_grad():
        for inputs, targets in val_loader:
            outputs = model(inputs)
            test_loss += criterion(outputs, targets.view(-1, 1)).item()
    test_loss /= len(val_loader)
    rmse = np.sqrt(test_loss)  
    print(f'Test Loss: {test_loss}; rmse: {rmse:.2f}')

    # cache
    if not args.c:
        if not os.path.exists('lgb_cache'):
            os.makedirs('lgb_cache')
        torch.save(model.state_dict(), 'lgb_cache/model.pth')


    if args.plot:

        # Plotting
        split_index = int(args.train_size * len(data))
        time_series = data.iloc[split_index:]['time']
        time_series = time_series[::args.downsample]

        X = filter_cols(data)
        X = data.drop('duration_second', axis=1).drop('target', axis=1)
        preprocessor = ColumnTransformer(transformers=[
            ('num', StandardScaler(), numerical_cols),
            #('cat', OneHotEncoder(handle_unknown='ignore'), categorical_cols)
            ('cat', OneHotEncoder(), categorical_cols),
        ])
        X = preprocessor.fit_transform(X)
        X = X[split_index:][::args.downsample]

        Y = data['target'].iloc[split_index:][::args.downsample]
        X_tensor = torch.tensor(X.toarray(), dtype=torch.float32)
        y_tensor = torch.tensor(Y.values, dtype=torch.float32).view(-1, 1)
        dataset = TensorDataset(X_tensor, y_tensor)
        loader = DataLoader(dataset, batch_size=args.bsz, shuffle=False)

        model.eval()
        out = []
        with torch.no_grad():
            for inputs, targets in loader:
                outputs = model(inputs)
                out.append(outputs)

        out = torch.cat([tensor.flatten() for tensor in out])
        array = out.numpy()
        array = array.tolist()

        plt.figure(figsize=(5, 3))
        plt.plot(time_series,
                 array,
                 label='Predicted',
                 color='blue',
                 linewidth=2)
        plt.plot(time_series,
                 Y.tolist(),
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
        plt.gca().xaxis.set_major_formatter(mdates.DateFormatter('%m-%d'))
        plt.xticks(rotation=45, fontsize=16, fontname='Times New Roman')
        plt.yticks(fontsize=16, fontname='Times New Roman')

        # Add grid lines
        plt.grid(True, linestyle='--', alpha=0.6)

        # Add legend
        #plt.legend(fontsize=16, frameon=False)
        plt.legend(fontsize=14,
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

        plt.savefig('/Users/bytedance/Desktop/materials/pred-nn.pdf', dpi=300, bbox_inches='tight')
        plt.show()


if __name__ == "__main__":
    main()
