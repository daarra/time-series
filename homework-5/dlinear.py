"""Общая DLinear с двумя линейными ветвями."""

from copy import deepcopy

import numpy as np
import pandas as pd
import torch
from torch import nn
from torch.nn import functional as F
from torch.utils.data import DataLoader, TensorDataset


def make_windows(panel, scales, origins, config):
    values = panel.to_numpy(dtype=np.float32) / scales
    histories, targets = [], []
    for origin in origins:
        start = panel.index.get_loc(pd.Timestamp(origin))
        histories.append(values[start - config["context"]:start].T)
        targets.append(values[start:start + config["horizon"]].T)
    x = torch.from_numpy(np.concatenate(histories))
    y = torch.from_numpy(np.concatenate(targets))
    return TensorDataset(x, y)


class DLinear(nn.Module):
    def __init__(self, context, horizon, window):
        super().__init__()
        self.window = window
        self.trend = nn.Linear(context, horizon)
        self.remainder = nn.Linear(context, horizon, bias=False)
        nn.init.constant_(self.trend.weight, 1 / context)
        nn.init.zeros_(self.trend.bias)
        nn.init.zeros_(self.remainder.weight)

    def components(self, history):
        padding = (self.window - 1) // 2
        padded = F.pad(history.unsqueeze(1), (padding, padding), mode="replicate")
        smooth = F.avg_pool1d(padded, self.window, stride=1).squeeze(1)
        remainder = history - smooth
        return self.trend(smooth), self.remainder(remainder)

    def forward(self, history):
        trend, remainder = self.components(history)
        return trend + remainder


def fit_model(train_data, validation_data, window, config):
    torch.manual_seed(config["seed"])
    torch.set_num_threads(config["threads"])
    torch.use_deterministic_algorithms(True)
    model = DLinear(config["context"], config["horizon"], window)
    optimizer = torch.optim.Adam(model.parameters(), lr=config["learning_rate"])
    train_loader = DataLoader(train_data, batch_size=config["batch_size"], shuffle=True)
    validation_loader = DataLoader(validation_data, batch_size=config["batch_size"])
    best_loss = float("inf")
    best_epoch = 0

    for epoch in range(1, config["max_epochs"] + 1):
        model.train()
        for history, actual in train_loader:
            optimizer.zero_grad()
            loss = (model(history) - actual).abs().mean()
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), config["grad_clip"])
            optimizer.step()
        model.eval()
        validation_total = 0
        with torch.no_grad():
            for history, actual in validation_loader:
                loss = (model(history).clamp(min=0) - actual).abs().mean()
                validation_total += loss.item() * len(history)
        validation_loss = validation_total / len(validation_data)
        if validation_loss < best_loss:
            best_loss = validation_loss
            best_epoch = epoch
            best_weights = deepcopy(model.state_dict())
        if epoch - best_epoch >= config["patience"]:
            break

    model.load_state_dict(best_weights)
    return model, best_loss, best_epoch
