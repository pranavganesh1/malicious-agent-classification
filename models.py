import torch
from torch import nn as nn
from torch.utils.data import Dataset


class TvCNN(nn.Module):
    def __init__(self):
        super(TvCNN, self).__init__()
        self.norm1 = nn.BatchNorm1d(24)
        self.norm2 = nn.BatchNorm1d(48)
        self.norm3 = nn.BatchNorm1d(72)
        self.act = nn.ReLU()
        self.pool = nn.MaxPool1d(2)
        self.dropout = nn.Dropout(0.3)
        self.f1 = nn.Conv1d(20, 24, 3)
        self.f2 = nn.Conv1d(24, 48, 3)
        self.f3 = nn.Conv1d(48, 72, 3)
        self.f4 = nn.Flatten()
        self.f5 = nn.Linear(72*60, 64)

    def forward(self, x):
        x = self.f1(x)
        x = self.norm1(x)
        x = self.act(x)
        x = self.pool(x)
        x = self.dropout(x)
        x = self.f2(x)
        x = self.norm2(x)
        x = self.act(x)
        x = self.pool(x)
        x = self.dropout(x)
        x = self.f3(x)
        x = self.norm3(x)
        x = self.act(x)
        x = self.pool(x)
        x = self.f4(x)
        x = self.f5(x)
        return x


class Fft(nn.Module):
    def __init__(self):
        super(Fft, self).__init__()
        self.flatten = nn.Flatten()
        self.f1 = nn.Linear(20*250, 256)
        self.relu = nn.ReLU()
        self.norm = nn.BatchNorm1d(256)
        self.dropout = nn.Dropout(0.3)
        self.f2 = nn.Linear(256, 128)
        self.f3 = nn.Linear(128, 64)

    def forward(self, x):
        x = self.flatten(x)
        x = self.f1(x)
        x = self.relu(x)
        x = self.norm(x)
        x = self.dropout(x)
        x = self.f2(x)
        x = self.relu(x)
        x = self.dropout(x)
        x = self.f3(x)
        return x


class CNN(nn.Module):
    def __init__(self):
        super(CNN, self).__init__()
        self.traj_cnn = TvCNN()
        self.vel_cnn = TvCNN()
        self.fft_cnn = Fft()

    def forward(self, trajectories, velocities, traj_fft):
        traj_features = self.traj_cnn(trajectories)
        vel_features = self.vel_cnn(velocities)
        fft_amp_features = self.fft_cnn(traj_fft)
        combined_features = torch.cat((traj_features, vel_features, fft_amp_features), dim=1)
        return combined_features


class TvLSTM(nn.Module):
    def __init__(self):
        super(TvLSTM, self).__init__()
        self.lstm = nn.LSTM(20, 256, 2, dropout=0.3, batch_first=True, bidirectional=True)
        self.linear = nn.Linear(512, 64)
        self.dropout = nn.Dropout(0.2)

    def forward(self, x):
        x = x.transpose(1, 2)
        lstm_out, (h_n, c_n) = self.lstm(x)
        x = torch.cat((h_n[-2], h_n[-1]), dim=1)
        x = self.dropout(x)
        x = self.linear(x)
        return x


class LSTM(nn.Module):
    def __init__(self):
        super(LSTM, self).__init__()
        self.traj_lstm = TvLSTM()
        self.vel_lstm = TvLSTM()
        self.fft_lstm = Fft()

    def forward(self, trajectories, velocities, traj_fft):
        traj_features = self.traj_lstm(trajectories)
        vel_features = self.vel_lstm(velocities)
        fft_amp_features = self.fft_lstm(traj_fft)
        traj_features = nn.functional.normalize(traj_features, p=2, dim=1)
        vel_features = nn.functional.normalize(vel_features, p=2, dim=1)
        fft_amp_features = nn.functional.normalize(fft_amp_features, p=2, dim=1)
        combined_features = torch.cat((traj_features, vel_features, fft_amp_features), dim=1)
        return combined_features


class MLP(nn.Module):
    def __init__(self):
        super(MLP, self).__init__()
        self.relu = nn.LeakyReLU(0.1)
        self.norm1 = nn.BatchNorm1d(128)
        self.norm2 = nn.BatchNorm1d(64)
        self.dropout = nn.Dropout(0.25)
        self.f1 = nn.Linear(192, 128)
        self.f2 = nn.Linear(128, 64)
        self.f3 = nn.Linear(64, 10)

    def forward(self, x):
        x = self.f1(x)
        x = self.relu(x)
        x = self.norm1(x)
        x = self.dropout(x)
        x = self.f2(x)
        x = self.relu(x)
        x = self.norm2(x)
        x = self.dropout(x)
        x = self.f3(x)
        return x


class HyNetCNN(nn.Module):
    def __init__(self):
        super(HyNetCNN, self).__init__()
        self.cnn = CNN()
        self.mlp = MLP()

    def forward(self, trajectories, velocities, traj_fft):
        combined_features = self.cnn(trajectories, velocities, traj_fft)
        output = self.mlp(combined_features)
        return output


class HyNetLSTM(nn.Module):
    def __init__(self):
        super(HyNetLSTM, self).__init__()
        self.lstm = LSTM()
        self.mlp = MLP()
    def forward(self, trajectories, velocities, traj_fft):
        combined_features = self.lstm(trajectories, velocities, traj_fft)
        output = self.mlp(combined_features)
        return output


class TrajDataset(Dataset):
    def __init__(self, dataframe):
        self.df = dataframe.reset_index(drop=True)

    def __len__(self):
        return len(self.df)

    def __getitem__(self, idx):
        row = self.df.iloc[idx]
        pos = torch.tensor(row['pos'], dtype=torch.float32)
        vel = torch.tensor(row['vel'], dtype=torch.float32)
        fft_amp = torch.tensor(row['fft_amp'], dtype=torch.float32)
        label = torch.tensor(row['label'], dtype=torch.float32)
        return pos, vel, fft_amp, label
