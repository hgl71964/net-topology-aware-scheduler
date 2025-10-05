import os
import random
import pickle
import pandas as pd
import numpy as np
import warnings
from datetime import datetime, timedelta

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
from torch.utils.data import DataLoader, Dataset
from torch_sparse import SparseTensor

# Custom Dataset class
class SparseTensorDataset(Dataset):
    def __init__(self, sparse_tensor, target_tensor):
        self.sparse_tensor = sparse_tensor
        self.target_tensor = target_tensor

    def __len__(self):
        return self.sparse_tensor.size(0)

    def __getitem__(self, idx):
        return self.sparse_tensor[idx], self.target_tensor[idx]

def collate_fn(batch):
    sparse_inputs = [item[0] for item in batch]
    targets = torch.stack([item[1] for item in batch])

    # Stack sparse tensors into a single sparse tensor
    indices_list = []
    values_list = []
    for i, sparse_input in enumerate(sparse_inputs):
        sparse_input = sparse_input.coalesce()  # Ensure the sparse tensor is coalesced
        indices = sparse_input.indices()
        indices = torch.cat([indices[0:1, :] + i, indices[1:2, :]], dim=0)  # Adjust row indices for batching
        indices_list.append(indices)
        values_list.append(sparse_input.values())

    indices = torch.cat(indices_list, dim=0).long()
    values = torch.cat(values_list, dim=0).reshape(32, -1)
    #shape = torch.Size([len(sparse_inputs), X_train.shape[1]])  # Shape: (batch_size, num_features)

    #sparse_batch = torch.sparse_coo_tensor(indices, values, shape)
    sparse_batch = torch.sparse_coo_tensor(indices, values)

    return sparse_batch, targets

class DurationPredictionModel(nn.Module):
    def __init__(self, input_size):
        super().__init__()
        self.fc1 = nn.Linear(input_size, 128)
        self.fc2 = nn.Linear(128, 64)
        self.fc3 = nn.Linear(64, 32)
        self.fc4 = nn.Linear(32, 1)
        self.relu = nn.ReLU()

    def forward(self, x):
        # Convert sparse tensor to dense for the first layer
        if x.is_sparse:
            x = x.to_dense()
        x = self.relu(self.fc1(x))
        x = self.relu(self.fc2(x))
        x = self.relu(self.fc3(x))
        x = self.fc4(x)
        return x

# class DurationPredictionModel(nn.Module):
#     def __init__(self, input_size):
#         super(DurationPredictionModel, self).__init__()
#         self.fc1 = nn.Linear(input_size, 128)
#         self.fc2 = nn.Linear(128, 64)
#         self.fc3 = nn.Linear(64, 32)
#         self.fc4 = nn.Linear(32, 1)
#         self.relu = nn.ReLU()
#
#     def forward(self, x):
#         x = self.relu(self.fc1(x))
#         x = self.relu(self.fc2(x))
#         x = self.relu(self.fc3(x))
#         x = self.fc4(x)
#         return x


def parse_args():
    parser = argparse.ArgumentParser()

    parser.add_argument('--seed', type=int, default=0)
    parser.add_argument('--epochs', type=int, default=512)
    parser.add_argument('--bsz', type=int, default=32)

    parser.add_argument('-f', type=str, default=None, help='data dir')
    parser.add_argument('-c', action='store_true', help='cache')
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


def transform_and_filter_target(df):

    def f(val):
        try:
            # convert to mins
            v = float(val) // 60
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
    df = df[df['target'] < df['target'].quantile(0.9)]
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
    data = filter_cols(data)
    data = transform_priority(data)
    data = transform_and_filter_target(data)

    data = encode_label(data)
    data = categoricalize(data)

    # Identify categorical and numerical columns
    categorical_cols = ['trial_owner', 'task_owner', 'is_distributed', 'rt_framework', 'job_psm', 'priority', 'bytedrive_volumes', ]
    numerical_cols = ['bytedrive_volume_count', 'request_cpus', 'request_gpus', ]

    # Preprocessing pipeline
    # 1. One-hot encode categorical columns
    # 2. Standardize numerical columns
    X = data.drop('duration_second', axis=1).drop('target', axis=1)
    preprocessor = ColumnTransformer(
        transformers=[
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

    X_train, X_test, y_train, y_test = train_test_split(
        X,
        y,
        test_size=0.2,
        random_state=42,
    )


    # Convert CSR matrix to PyTorch Sparse Tensors
    def csr_to_sparse_tensor(csr_matrix):
        coo = csr_matrix.tocoo()
        indices = torch.tensor(np.vstack((coo.row, coo.col)), dtype=torch.long)
        values = torch.tensor(coo.data, dtype=torch.float32)
        shape = torch.Size(coo.shape)
        return torch.sparse_coo_tensor(indices, values, shape)

    X_train_sparse = csr_to_sparse_tensor(X_train)
    X_test_sparse = csr_to_sparse_tensor(X_test)

    y_train_tensor = torch.tensor(y_train.values, dtype=torch.float32).view(-1, 1)
    y_test_tensor = torch.tensor(y_test.values, dtype=torch.float32).view(-1, 1)


    train_dataset = SparseTensorDataset(X_train_sparse, y_train_tensor)
    test_dataset = SparseTensorDataset(X_test_sparse, y_test_tensor)

    train_loader = DataLoader(train_dataset, batch_size=32, shuffle=True, collate_fn=collate_fn)
    val_loader = DataLoader(test_dataset, batch_size=32, shuffle=False, collate_fn=collate_fn)



    if args.c:
        model = load_model('lgb_cache')
    else:
        t1 = time()
        #input_size = X_train.shape[1]
        input_size = 7097
        model = DurationPredictionModel(input_size)

        # Define loss and optimizer
        criterion = nn.MSELoss()
        optimizer = optim.Adam(model.parameters(), lr=0.001)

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
            print(f'Epoch {epoch+1}/{num_epochs}, Loss: {loss.item()}, Val Loss: {val_loss}; rmse: {rmse:.2f}')

        t2 = time()
        print(f'retrain time {(t2-t1)//60}mins')

    model.eval()
    test_loss = 0
    with torch.no_grad():
        for inputs, targets in val_loader:
            outputs = model(inputs)
            test_loss += criterion(outputs, targets.view(-1, 1)).item()
    test_loss /= len(val_loader)
    print(f'Test Loss: {test_loss}')

    # cache
    if not args.c:
        if not os.path.exists('lgb_cache'):
            os.makedirs('lgb_cache')
        torch.save(model.state_dict(), 'lgb_cache/model.pth')


if __name__ == "__main__":
    main()

