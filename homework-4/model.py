"""Одна GRU и общий квантильный выход для всех товаров."""

from copy import deepcopy

import numpy as np
import pandas as pd
import torch
from torch import nn
from torch.utils.data import DataLoader, TensorDataset


def make_windows(panel, scales, origins, config):
    values = panel.to_numpy(dtype=np.float32)
    weekdays = np.eye(7, dtype=np.float32)[panel.index.dayofweek]
    histories, calendars, targets = [], [], []
    context, horizon = config["context"], config["horizon"]
    for origin in origins:
        start = panel.index.get_loc(pd.Timestamp(origin))
        past_days = weekdays[start - context:start]
        future_days = weekdays[start:start + horizon]
        steps = np.arange(1, horizon + 1, dtype=np.float32) / horizon
        for item, scale in enumerate(scales):
            history = values[start - context:start, item] / scale
            histories.append(np.column_stack([np.log1p(history), past_days]))
            calendars.append(np.column_stack([future_days, steps]))
            targets.append(values[start:start + horizon, item] / scale)
    x = torch.tensor(np.array(histories), dtype=torch.float32)
    calendar = torch.tensor(np.array(calendars), dtype=torch.float32)
    y = torch.tensor(np.array(targets), dtype=torch.float32)
    return TensorDataset(x, calendar, y)


class QuantileGRU(nn.Module):
    def __init__(self, hidden_size, head_size):
        super().__init__()
        self.gru = nn.GRU(8, hidden_size, batch_first=True)
        self.head = nn.Sequential(
            nn.Linear(hidden_size + 8, head_size), nn.ReLU(), nn.Linear(head_size, 3)
        )

    def forward(self, history, calendar):
        _, state = self.gru(history)
        state = state[-1].unsqueeze(1).expand(-1, calendar.shape[1], -1)
        forecast = self.head(torch.cat([state, calendar], dim=2))
        return torch.sort(forecast, dim=2).values


def pinball_loss(prediction, actual, quantiles):
    error = actual.unsqueeze(-1) - prediction
    q = prediction.new_tensor(quantiles)
    return torch.maximum(q * error, (q - 1) * error).mean()


def fit_model(train_data, validation_data, hidden_size, config):
    torch.manual_seed(config["seed"])
    torch.set_num_threads(config["threads"])
    torch.use_deterministic_algorithms(True)
    model = QuantileGRU(hidden_size, config["head_size"])
    optimizer = torch.optim.Adam(model.parameters(), lr=config["learning_rate"])
    train_loader = DataLoader(train_data, batch_size=config["batch_size"], shuffle=True)
    validation_loader = DataLoader(validation_data, batch_size=config["batch_size"])
    best_loss = float("inf")
    best_epoch = 0
    for epoch in range(1, config["max_epochs"] + 1):
        model.train()
        for x, calendar, y in train_loader:
            optimizer.zero_grad()
            loss = pinball_loss(model(x, calendar), y, config["quantiles"])
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), config["grad_clip"])
            optimizer.step()
        model.eval()
        validation_total = 0
        with torch.no_grad():
            for x, calendar, y in validation_loader:
                prediction = model(x, calendar).clamp(min=0)
                loss = pinball_loss(prediction, y, config["quantiles"])
                validation_total += loss.item() * len(x)
        validation_loss = validation_total / len(validation_data)
        if validation_loss < best_loss:
            best_loss = validation_loss
            best_epoch = epoch
            best_weights = deepcopy(model.state_dict())
        if epoch - best_epoch >= config["patience"]:
            break
    model.load_state_dict(best_weights)
    return model, best_loss, best_epoch


def predict_gru(model, dataset, scales, config):
    model.eval()
    forecasts = []
    with torch.no_grad():
        for history, calendar, _ in DataLoader(dataset, batch_size=config["batch_size"]):
            forecasts.append(model(history, calendar).clamp(min=0).numpy())
    prediction = np.concatenate(forecasts)
    repeated_scales = np.tile(scales, len(prediction) // len(scales))
    return prediction * repeated_scales[:, None, None]
