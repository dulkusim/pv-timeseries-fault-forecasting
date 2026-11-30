"""Original polynomial contextual LSTM architecture."""

import torch
import torch.nn as nn


class PolynomialContextBasis(nn.Module):
    def forward(self, z):
        # z: (batch, 4)
        terms = [torch.ones_like(z[:, :1]), z]

        quadratic_terms = [
            z[:, i : i + 1] * z[:, j : j + 1]
            for i in range(z.shape[1])
            for j in range(i, z.shape[1])
        ]

        return torch.cat(terms + quadratic_terms, dim=-1)


class CSLSTMCell(nn.Module):
    def __init__(self, input_size, context_size, hidden_size):
        super().__init__()

        self.input_size = input_size
        self.context_size = context_size
        self.hidden_size = hidden_size

        self.basis = PolynomialContextBasis()

        basis_size = 1 + context_size + context_size * (context_size + 1) // 2
        expanded_size = input_size * basis_size

        # Context-dependent primary-input contribution
        self.input_projection = nn.Linear(expanded_size, 4 * hidden_size, bias=False)

        # Standard recurrent hidden-state contribution
        self.hidden_projection = nn.Linear(hidden_size, 4 * hidden_size, bias=True)

    def forward(self, x, z, h, c):
        # x: (batch, input_size)
        # z: (batch, context_size)

        theta = self.basis(z)

        # Kronecker-style expansion:
        # (batch, input_size, basis_size)
        expanded = torch.einsum("bi,bj->bij", x, theta)
        expanded = expanded.reshape(x.size(0), -1)

        gates = self.input_projection(expanded) + self.hidden_projection(h)

        # Gate order: forget, input, candidate, output
        f, i, g, o = gates.chunk(4, dim=-1)

        f = torch.sigmoid(f)
        i = torch.sigmoid(i)
        g = torch.tanh(g)
        o = torch.sigmoid(o)

        c_new = f * c + i * g
        h_new = o * torch.tanh(c_new)

        return h_new, c_new


class CSLSTMRegressor(nn.Module):
    def __init__(self, input_size=8, context_size=4, hidden_size=20):
        super().__init__()

        self.hidden_size = hidden_size

        self.cell = CSLSTMCell(
            input_size=input_size, context_size=context_size, hidden_size=hidden_size
        )

        self.output_layer = nn.Linear(hidden_size, 1)

    def forward(self, x_primary, x_context):
        batch_size, seq_len, _ = x_primary.shape

        h = x_primary.new_zeros(batch_size, self.hidden_size)
        c = x_primary.new_zeros(batch_size, self.hidden_size)

        for t in range(seq_len):
            h, c = self.cell(x_primary[:, t, :], x_context[:, t, :], h, c)

        return self.output_layer(h).squeeze(-1)
