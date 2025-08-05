#!/usr/bin/env python3
import torch
import torch.nn as nn

class SiameseLSTM(nn.Module):
    """
    Siamese network using an LSTM encoder for trajectory pairs.
    Input x shape: (batch, 2, seq_len, feat_dim)
    """

    def __init__(self, input_dim, hidden_dim):
        super().__init__()
        self.lstm = nn.LSTM(
            input_size=input_dim,
            hidden_size=hidden_dim,
            num_layers=1,
            batch_first=True
        )
        self.fc = nn.Sequential(
            nn.Linear(hidden_dim*2, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, 1),
            nn.Sigmoid()
        )

    def forward(self, x):
        x1, x2 = x[:,0], x[:,1]  # each is (batch, seq_len, feat_dim)
        _, (h1, _) = self.lstm(x1)
        _, (h2, _) = self.lstm(x2)
        e1, e2 = h1[-1], h2[-1]  # (batch, hidden_dim)
        combined = torch.cat([e1, e2], dim=1)
        return self.fc(combined).view(-1)  # (batch,)
