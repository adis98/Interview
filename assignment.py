import pandas as pd
import matplotlib.pyplot as plt
import torch.nn
from sklearn.preprocessing import OrdinalEncoder, StandardScaler
from SSSDS4Imputer import SSSDS4Imputer
from torch import from_numpy, optim, nn, randint, normal, sqrt, device, save
import os
from torch.utils.data import DataLoader, Dataset
import numpy as np
import random

class MyDataset(Dataset):
    def __init__(self, inputs):
        self.inputs = inputs

    def __len__(self):
        return len(self.inputs)

    def __getitem__(self, idx):
        return self.inputs[idx]


if __name__ == "__main__":
    np.random.seed(42)
    torch.manual_seed(42)

    win_sz = 32
    EPOCHS = 30
    BATCH_SZ = 1024
    T = 200
    betas = torch.linspace(0.0001, 0.02, T).reshape((-1, 1))
    alphas = 1 - betas
    alpha_bars = np.cumprod(alphas).reshape((-1, 1))
    """DATA LOADING"""
    df = pd.read_csv('QuarterlyTourismAustralia/tourism.csv')

    """DATA FILTERING"""
    df['date_time'] = pd.to_datetime(df['Quarter'])
    df['year'] = df['date_time'].dt.year
    df['month'] = df['date_time'].dt.month
    df['day'] = df['date_time'].dt.day
    df['hour'] = df['date_time'].dt.hour
    df.drop(columns=['date_time', 'day', 'hour', 'Quarter', 'Unnamed: 0'], inplace=True)
    df = df.sort_values(by=['year', 'month', 'State', 'Region', 'Purpose']).reset_index(drop=True)

    """PLOT THE NUMBER OF TRIPS"""
    # plt.plot(df['Trips'])
    # plt.show()

    df_processed = df.copy()
    """ENCODE METADATA"""
    metadata_columns = ['Region', 'State', 'Purpose', 'year', 'month']
    encoder = OrdinalEncoder()
    encoder.fit(df[metadata_columns].values)

    df_processed[metadata_columns] = encoder.transform(df[metadata_columns].values)
    scaler = StandardScaler()
    df_processed[df_processed.columns] = scaler.fit_transform(df_processed)

    df_train = df_processed.iloc[: int(.8 * len(df))]
    df_test = df_processed.iloc[int(.8 * len(df)):]
    df_train_t = from_numpy(df_train.values)
    df_train_tw = df_train_t.unfold(0, win_sz, 1).transpose(1, 2)
    dset_train = MyDataset(df_train_tw.float())

    dloader_train = DataLoader(dset_train, batch_size=BATCH_SZ, shuffle=True)
    uncond_indices = np.array([i for i in range(len(df_train.columns))
                               if df_train.columns[i] not in metadata_columns])

    """INITIALIZE MODEL"""
    in_dim = len(metadata_columns) + len(uncond_indices)
    out_dim = len(uncond_indices)
    device = device('cuda' if torch.cuda.is_available() else 'cpu')
    model = SSSDS4Imputer(in_channels=in_dim, res_channels=64, skip_channels=64,
                          out_channels=out_dim, num_res_layers=4, diffusion_step_embed_dim_in=32,
                          diffusion_step_embed_dim_mid=64, diffusion_step_embed_dim_out=64,
                          s4_lmax=100, s4_d_state=64, s4_dropout=0.0,
                          s4_bidirectional=True, s4_layernorm=True).to(device)

    optimizer = optim.Adam(model.parameters(), lr=1e-4)
    criterion = nn.MSELoss()

    for epoch in range(EPOCHS):
        total_loss = 0.0
        for batch in dloader_train:
            # TODO: Fill in the code for model training with conditioning
            train_x = batch
            train_x_uncond = train_x[:, :, uncond_indices]

            t_mat = torch.randint_like( train_x_uncond, low = 0, high = T-1)
            #alpha_t =
            alpha_t = torch.concat(alpha_t).unsqueeze(-1)




            noise = torch.normal(0,1, train_x_uncond.shape)
            x_t = sqrt(alpha_t)*train_x_uncond + sqrt(1-alpha_t)*noise

            ## concat noisy x_t to uncond
            noise_prediction = model(x_t, torch.tensor(t_mat))



            optimizer.zero_grad()
            loss = criterion()  # TODO
            loss.backward()
            total_loss += loss
            optimizer.step()
        print(f'epoch: {epoch}, loss: {total_loss}')

    # """SYNTHESIS test"""
    # test_window = df_train.values[:1024]
    # test_window[:, uncond_indices] = torch.normal(0, 1, size=(1024, len(uncond_indices)))
    # test_window_t = from_numpy(test_window.reshape((1, 1024, -1))).float().to(device)
    # with torch.no_grad():
    #     for step in range(T - 1, -1, -1):
    #         print(f'Backward step: {step}')
    #         timestep = torch.full((1, 1), step).to(device)
    #         noise_pred = model(test_window_t, timestep).permute((0, 2, 1))
    #         alpha_bar_t = alpha_bars[step].to(device)
    #         alpha_bar_t_1 = alpha_bars[step - 1].to(device)
    #         alpha_t = alphas[step].to(device)
    #         beta_t = betas[step].to(device)
    #         if step > 0:
    #             vari = beta_t * ((1 - alpha_bar_t_1) / (1 - alpha_bar_t)) * torch.normal(0, 1,
    #                                                                                      size=noise_pred.shape).to(
    #                 device)
    #         else:
    #             vari = 0.0
    #
    #         # TODO: Update rule for the test window
    #
    # generated_window = test_window_t[0, :, uncond_indices].cpu().numpy()
    # actual_window = df_train.values[:1024, uncond_indices]
    # plt.plot(actual_window, c='black')
    # plt.plot(generated_window, c='green')
    # plt.show()
