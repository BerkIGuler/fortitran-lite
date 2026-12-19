"""FortiTran channel estimator in one file.

The model maps the LS estimates at the pilots to an estimate of the full
OFDM channel. It uses one real-valued network for the real part and the
imaginary part of the input.

    pilots [B, 40, 2]
      -> linear upsampler         -> grid [B, 120, 14]
      -> conv block (A)           -> grid
      -> patches (3 x 2)          -> sequence [B, 280, 6]
      -> transformer encoder      -> sequence [B, 280, 6]
      -> fold patches + grid (A)  -> grid  (residual connection)
      -> conv block (B)           -> output [B, 120, 14]

The parameter names and the order of construction are the same as in
FortiTranEstimator of the original AdaFortiTran code. Thus a checkpoint of
one model loads into the other, and the same seed gives the same initial
weights.

Tran is the same model without the two conv blocks (conv_blocks=False): the
conv blocks (A) and (B) become identity operations, so the transformer gets
the patches of the upsampled grid, and the output is the upsampled grid
plus the folded transformer output.
"""
import torch
from torch import nn


class ConvEnhancer(nn.Module):
    """Four 3x3 convolutions (1 -> 8 -> 32 -> 8 -> 1 channels) on the grid."""

    def __init__(self):
        super().__init__()
        self.conv_block = nn.Sequential(
            nn.Conv2d(1, 8, kernel_size=3, padding=1),
            nn.ReLU(),
            nn.Conv2d(8, 32, kernel_size=3, padding=1),
            nn.ReLU(),
            nn.Conv2d(32, 8, kernel_size=3, padding=1),
            nn.ReLU(),
            nn.Conv2d(8, 1, kernel_size=3, padding=1),
        )

    def forward(self, x):  # x: [B, S, T]
        return self.conv_block(x.unsqueeze(1)).squeeze(1)


class LearnablePositionalEncoding(nn.Module):
    def __init__(self, max_len, model_dim):
        super().__init__()
        self.position_embeddings = nn.Parameter(torch.zeros(1, max_len, model_dim))
        nn.init.trunc_normal_(self.position_embeddings, std=0.02)

    def forward(self, x):  # x: [B, L, D]
        return x + self.position_embeddings[:, :x.size(1), :]


class TransformerEncoderForChannels(nn.Module):
    """Linear in, positional encoding, transformer layers, linear out."""

    def __init__(self, input_dim, model_dim, num_head, num_layers, dropout, activation, max_len):
        super().__init__()
        self.linear_1 = nn.Linear(input_dim, model_dim)
        self.positional_encoding = LearnablePositionalEncoding(max_len, model_dim)
        layer = nn.TransformerEncoderLayer(
            d_model=model_dim,
            nhead=num_head,
            dim_feedforward=2 * model_dim,
            activation=activation,
            dropout=dropout,
            batch_first=True,
        )
        self.transformer = nn.TransformerEncoder(layer, num_layers=num_layers)
        self.linear_2 = nn.Linear(model_dim, input_dim)

    def forward(self, x):  # x: [B, L, input_dim]
        x = self.positional_encoding(self.linear_1(x))
        return self.linear_2(self.transformer(x))


class FortiTran(nn.Module):
    def __init__(self, num_subcarriers=120, num_symbols=14, num_pilot_subcarriers=40,
                 num_pilot_symbols=2, patch_size=(3, 2), model_dim=32, num_head=4,
                 num_layers=6, dropout=0.1, activation="gelu", max_seq_len=512, conv_blocks=True):
        super().__init__()
        self.grid_size = (num_subcarriers, num_symbols)
        patch_size = tuple(patch_size)
        patch_length = patch_size[0] * patch_size[1]

        self.pilot_upsampler = nn.Linear(num_pilot_subcarriers * num_pilot_symbols,
                                         num_subcarriers * num_symbols)
        self.initial_enhancer = ConvEnhancer() if conv_blocks else nn.Identity()
        self.to_patches = nn.Unfold(kernel_size=patch_size, stride=patch_size)
        self.transformer_encoder = TransformerEncoderForChannels(
            patch_length, model_dim, num_head, num_layers, dropout, activation, max_seq_len)
        self.from_patches = nn.Fold(output_size=self.grid_size, kernel_size=patch_size, stride=patch_size)
        self.final_refiner = ConvEnhancer() if conv_blocks else nn.Identity()

    def forward(self, pilots):
        """pilots: complex [B, 40, 2] -> channel estimate: complex [B, 120, 14]."""
        return torch.complex(self.forward_real(pilots.real), self.forward_real(pilots.imag))

    def forward_real(self, x):
        batch_size = x.shape[0]
        grid = self.pilot_upsampler(x.reshape(batch_size, -1)).view(batch_size, *self.grid_size)
        grid = self.initial_enhancer(grid)
        patches = self.to_patches(grid.unsqueeze(1)).transpose(1, 2)    # [B, L, patch_length]
        patches = self.transformer_encoder(patches)
        grid = grid + self.from_patches(patches.transpose(1, 2)).squeeze(1)
        return self.final_refiner(grid)
