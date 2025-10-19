#!/usr/bin/env ipython

import torch
import torch.nn as nn
import torch.nn.functional as F


class GRUEEG(nn.Module):
    def __init__(
        self,
        n_class=2,
        in_channels=19,
        n_layers=4,
        hidden_dim=128,
        bidirectional=True,
        dropout=0.5,
    ):
        super().__init__()

        self.hidden_dim = hidden_dim
        self.n_layers = 2 if bidirectional else 1

        # Define the GRU layer
        self.gru = nn.GRU(
            in_channels,
            hidden_dim,
            n_layers,
            bidirectional=bidirectional,
            batch_first=True,
        )

        self.dropout = nn.Dropout(dropout)

        # Define the output layer
        self.fc = nn.Linear(hidden_dim * self.n_layers, n_class)

    def forward(self, x):
        x = torch.permute(x, (0, 2, 1))
        # Initialize hidden state with zeros
        n_dim = self.n_layers * self.gru.num_layers
        h0 = torch.zeros(n_dim, x.size(0), self.hidden_dim).to(x.device)

        # We need to detach as we are doing truncated backpropagation through time (BPTT)
        # If we don't, we'll backprop all the way to the start even after going through another batch
        out, _ = self.gru(x, h0.detach())

        out = self.dropout(out)
        # Decode the hidden state of the last time step
        out = self.fc(out[:, -1, :])

        return out
