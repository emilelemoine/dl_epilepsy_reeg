#!/usr/bin/env ipython

from functools import partial
from typing import Callable, OrderedDict
import torch
import torch.nn as nn
import torch.nn.functional as F
import math
from einops import rearrange, repeat, unpack, pack
from einops.layers.torch import Rearrange
from torchvision.ops import MLP


def exists(val):
    return val is not None


def default(val, d):
    return val if exists(val) else d


def pair(t):
    return t if isinstance(t, tuple) else (t, t)


def _get_tokenizer(tokenizer: str) -> nn.Module:
    tokenizers = {
        "linear": LinearTokenizer,
        "fbcsp": FBCSPTokenizer,
        "conv1d": Conv1dTokenizer,
    }

    return tokenizers[tokenizer]


class LinearTokenizer(nn.Module):
    def __init__(
        self,
        in_channels,
        n_timepoints,
        patch_size,
        dim_hidden,
    ):
        super().__init__()
        self.in_channels = in_channels
        self.n_timepoints = n_timepoints
        self.patch_size = patch_size
        self.dim_hidden = dim_hidden
        self.patch_dim = in_channels * patch_size

        self.linear_embedding = nn.Sequential(
            Rearrange("b c (n p) -> b n (p c)", p=patch_size),
            nn.LayerNorm(self.patch_dim),
            nn.Linear(self.patch_dim, dim_hidden),
            nn.LayerNorm(dim_hidden),
        )

    def get_seq_length(self):
        return self.n_timepoints // self.patch_size

    def forward(self, input):
        return self.linear_embedding(input)


class FBCSPTokenizer(nn.Module):
    def __init__(
        self,
        in_channels,
        n_timepoints,
        patch_size,
        dim_hidden,
    ):
        super().__init__()

        self.in_channels = in_channels
        self.n_timepoints = n_timepoints
        self.kernel_size = patch_size
        self.dim_hidden = dim_hidden
        # CCTTokenizer downsamples by kernel_size
        stride = max(1, (self.kernel_size // 2) - 1)
        padding = max(1, (self.kernel_size // 2))

        # Reparametrized as 1D convolutions (compared to original paper)
        self.fbcsp_conv = nn.Sequential(
            # Space conv
            nn.Conv1d(
                in_channels=in_channels,
                out_channels=dim_hidden,
                kernel_size=1,
                stride=1,
                padding="same",
                bias=False,
            ),
            nn.ReLU(),
            # Time conv
            nn.Conv1d(
                in_channels=dim_hidden,
                out_channels=dim_hidden,
                kernel_size=self.kernel_size,
                stride=stride,
                padding=padding,
                bias=False,
            ),
        )
        self.max_pool = nn.MaxPool1d(
            kernel_size=3,
            stride=2,
            padding=1,
        )
        self.apply(self.init_weight)

    def forward(self, input):
        x = self.fbcsp_conv(input)
        x = self.max_pool(x)

        return rearrange(x, "b c n -> b n c")

    def get_seq_length(self):
        input = torch.zeros((1, self.in_channels, self.n_timepoints))
        return self.forward(input).shape[1]

    @staticmethod
    def init_weight(m):
        if isinstance(m, nn.Conv1d):
            nn.init.kaiming_normal_(m.weight)


class Conv1dTokenizer(nn.Module):
    def __init__(
        self,
        in_channels,
        n_timepoints,
        downsampling_factor,  # equivalent of patch_size
        dim_hidden,
        dim_internal=32,
        n_layers=3,
    ):
        super().__init__()
        self.in_channels = in_channels
        self.n_timepoints = n_timepoints
        self.dim_hidden = dim_hidden

        # Increase the number of channel in an exponential manner
        if n_layers == 1:
            growth_factor = dim_hidden / dim_internal
        else:
            growth_factor = (dim_hidden / dim_internal) ** (1 / (n_layers - 1))

        # Downsample constantly throughout convolutions
        cumulative_downsampling = 1
        ideal_per_layer_downsampling = downsampling_factor ** (1 / n_layers)
        self.kernel_size = int(ideal_per_layer_downsampling * 3)
        padding = self.kernel_size // 2

        layers = OrderedDict()
        current_in_channels = in_channels
        current_out_channels = dim_internal

        for i in range(n_layers):
            # Adjust stride for each layer
            if i < n_layers - 1:
                stride = round(ideal_per_layer_downsampling)
            else:
                # Adjust the last layer to compensate for any rounding off in
                # previous layers
                stride = round(downsampling_factor / cumulative_downsampling)
            cumulative_downsampling *= stride

            layers[f"conv_stem_{i}"] = nn.Sequential(
                nn.Conv1d(
                    in_channels=current_in_channels,
                    out_channels=int(current_out_channels),
                    kernel_size=self.kernel_size,
                    stride=stride,
                    padding=padding,
                ),
                nn.BatchNorm1d(num_features=int(current_out_channels)),
                nn.ReLU(),
            )
            current_in_channels = int(current_out_channels)
            current_out_channels *= growth_factor

        layers["conv_last"] = nn.Conv1d(
            in_channels=current_in_channels, out_channels=dim_hidden, kernel_size=1
        )

        self.layers = nn.Sequential(layers)

    def get_seq_length(self):
        input = torch.zeros((1, self.in_channels, self.n_timepoints))
        return self.forward(input).shape[1]

    def forward(self, input):
        x = self.layers(input)
        return rearrange(x, "b c n -> b n c")


# TODO: fix input args and store in self
class CCTTokenizer(nn.Module):
    def __init__(
        self,
        in_channels,
        n_timepoints,
        patch_size,
        dim_hidden,
    ):
        super().__init__()

        self.in_channels = in_channels
        self.n_timepoints = n_timepoints
        self.kernel_size = patch_size
        self.dim_hidden = dim_hidden

        # CCTTokenizer downsamples by kernel_size
        stride = max(1, (self.kernel_size // 2) - 1)
        padding = max(1, (self.kernel_size // 2))

        self.conv_layers = nn.Sequential(
            nn.Conv1d(
                in_channels,
                dim_hidden,
                kernel_size=self.kernel_size,
                stride=stride,
                padding=padding,
                bias=False,
            ),
            nn.ReLU(),
            nn.MaxPool1d(
                kernel_size=3,
                stride=2,
                padding=1,
            ),
        )

        self.apply(self.init_weight)

    def get_seq_length(self):
        input = torch.zeros((1, self.in_channels, self.n_timepoints))
        return self.forward(input).shape[1]

    def forward(self, input):
        x = self.conv_layers(input)
        return rearrange(x, "b c n -> b n c")

    @staticmethod
    def init_weight(m):
        if isinstance(m, nn.Conv1d):
            nn.init.kaiming_normal_(m.weight)


class FeedForward(MLP):
    def __init__(self, dim, dim_mlp, dropout):
        super().__init__(
            dim, [dim_mlp, dim], activation_layer=nn.GELU, inplace=None, dropout=dropout
        )

        for m in self.modules():
            if isinstance(m, nn.Linear):
                nn.init.xavier_uniform_(m.weight)
                if m.bias is not None:
                    nn.init.normal_(m.bias, std=1e-6)


class EncoderBlock(nn.Module):
    """From PyTorch: ViT implementation"""

    def __init__(
        self,
        n_heads: int,
        dim_hidden: int,
        dim_mlp: int,
        dropout: float,
        attention_dropout: float,
        norm_layer: Callable[..., torch.nn.Module] = partial(nn.LayerNorm, eps=1e-6),
    ):
        super().__init__()
        self.n_heads = n_heads

        # Attention
        self.ln_1 = norm_layer(dim_hidden)
        self.self_attention = nn.MultiheadAttention(
            dim_hidden, n_heads, dropout=attention_dropout, batch_first=True
        )
        self.dropout = nn.Dropout(dropout)

        # MLP
        self.ln_2 = norm_layer(dim_hidden)
        self.mlp = FeedForward(dim_hidden, dim_mlp, dropout)

    def forward(self, input: torch.Tensor):
        x = self.ln_1(input)
        x, _ = self.self_attention(x, x, x, need_weights=False)
        x = self.dropout(x)
        x = x + input

        y = self.ln_2(x)
        y = self.mlp(y)
        return x + y


class TransformerEncoder(nn.Module):
    def __init__(
        self,
        n_layers,
        n_heads,
        dim_hidden,
        dim_mlp,
        dropout,
        attention_dropout,
        norm_layer: Callable[..., torch.nn.Module] = partial(nn.LayerNorm, eps=1e-6),
    ):
        super().__init__()

        layers = OrderedDict()
        for i in range(n_layers):
            layers[f"encoder_layer_{i}"] = EncoderBlock(
                n_heads,
                dim_hidden,
                dim_mlp,
                dropout,
                attention_dropout,
                norm_layer,
            )
        self.layers = nn.Sequential(layers)
        self.ln = norm_layer(dim_hidden)

    def forward(self, input):
        x = self.layers(input)
        out = self.ln(x)
        return out


class PositionalEncoding(nn.Module):
    def __init__(self, dim_hidden: int, dropout: float = 0.1, max_len: int = 5000):
        super().__init__()
        self.dropout = nn.Dropout(p=dropout)

        position = torch.arange(max_len).unsqueeze(1)
        div_term = torch.exp(
            torch.arange(0, dim_hidden, 2) * (-math.log(10000.0) / dim_hidden)
        )
        pe = torch.zeros(max_len, 1, dim_hidden)
        pe[:, 0, 0::2] = torch.sin(position * div_term)
        pe[:, 0, 1::2] = torch.cos(position * div_term)
        self.pe = pe

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        Arguments:
            x: torch.Tensor, shape ``[n_timepoints, batch_size, embedding_dim]``
        """
        x = x + self.pe[: x.size(0)]
        out = self.dropout(x)
        return out


class ViT1d(nn.Module):
    def __init__(
        self,
        n_class=2,
        in_channels=19,
        n_timepoints=2000,
        patch_size=50,
        tokenizer="linear",
        n_layers=12,
        n_heads=4,
        dim_hidden=192,
        dim_mlp=768,
        dropout=0.1,
        attention_dropout=0.1,
    ) -> None:
        super().__init__()

        assert (n_timepoints % patch_size) == 0

        self.stem = _get_tokenizer(tokenizer)(
            in_channels,
            n_timepoints,
            patch_size,
            dim_hidden,
        )

        self.pos_embedding = nn.Parameter(
            torch.randn(1, self.stem.get_seq_length() + 1, dim_hidden)
        )
        self.cls_token = nn.Parameter(torch.randn(dim_hidden))
        self.dropout = nn.Dropout(dropout)

        self.encoder = TransformerEncoder(
            n_layers,
            n_heads,
            dim_hidden,
            dim_mlp,
            dropout,
            attention_dropout,
        )

        self.mlp_head = nn.Linear(dim_hidden, n_class)

    def forward(self, series):
        x = self.stem(series)
        b, n, _ = x.shape

        cls_tokens = repeat(self.cls_token, "d -> b d", b=b)

        x, ps = pack([cls_tokens, x], "b * d")

        x += self.pos_embedding[:, : (n + 1)]

        x = self.encoder(x)

        cls_tokens, _ = unpack(x, ps, "b * d")

        return self.mlp_head(cls_tokens)


# https://github.com/lucidrains/vit-pytorch/blob/main/vit_pytorch/simple_vit_1d.py
def posemb_sincos_1d(patches, temperature=10000, dtype=torch.float32):
    _, n, dim, device, dtype = *patches.shape, patches.device, patches.dtype

    n = torch.arange(n, device=device)
    assert (dim % 2) == 0, "feature dimension must be multiple of 2 for sincos emb"
    omega = torch.arange(dim // 2, device=device) / (dim // 2 - 1)
    omega = 1.0 / (temperature**omega)

    n = n.flatten()[:, None] * omega[None, :]
    pe = torch.cat((n.sin(), n.cos()), dim=1)
    return pe.type(dtype)


class SimpleViT1d(nn.Module):
    def __init__(
        self,
        *,
        n_class=2,
        in_channels=19,
        n_timepoints=2000,
        patch_size=50,
        tokenizer="linear",
        n_layers=12,
        n_heads=2,
        dim_hidden=192,
        dim_mlp=768,
        dropout=0.1,
        attention_dropout=0.1,
    ):
        super().__init__()

        assert n_timepoints % patch_size == 0

        num_patches = n_timepoints // patch_size
        patch_dim = in_channels * patch_size

        self.stem = _get_tokenizer(tokenizer)(
            in_channels,
            n_timepoints,
            patch_size,
            dim_hidden,
        )
        self.dropout = nn.Dropout(dropout)

        self.encoder = TransformerEncoder(
            n_layers,
            n_heads,
            dim_hidden,
            dim_mlp,
            dropout,
            attention_dropout,
        )

        self.mlp_head = nn.Linear(dim_hidden, n_class)

    def forward(self, series):
        *_, n, dtype = *series.shape, series.dtype

        x = self.stem(series)
        pe = posemb_sincos_1d(x)
        x = rearrange(x, "b ... d -> b (...) d") + pe
        x = self.dropout(x)  # need to change for consistency: include in pos embed

        x = self.encoder(x)
        x = x.mean(dim=1)

        return self.mlp_head(x)


# https://github.com/lucidrains/vit-pytorch/blob/main/vit_pytorch/cct.py
def sinusoidal_embedding(n_channels, dim):
    pe = torch.FloatTensor(
        [
            [p / (10000 ** (2 * (i // 2) / dim)) for i in range(dim)]
            for p in range(n_channels)
        ]
    )
    pe[:, 0::2] = torch.sin(pe[:, 0::2])
    pe[:, 1::2] = torch.cos(pe[:, 1::2])
    return rearrange(pe, "... -> 1 ...")


class AttentionCCT(nn.Module):
    def __init__(self, dim, num_heads=8, attention_dropout=0.1, projection_dropout=0.1):
        super().__init__()
        self.heads = num_heads
        head_dim = dim // self.heads
        self.scale = head_dim**-0.5

        self.qkv = nn.Linear(dim, dim * 3, bias=False)
        self.attn_drop = nn.Dropout(attention_dropout)
        self.proj = nn.Linear(dim, dim)
        self.proj_drop = nn.Dropout(projection_dropout)

    def forward(self, x):
        B, N, C = x.shape

        qkv = self.qkv(x).chunk(3, dim=-1)
        q, k, v = map(lambda t: rearrange(t, "b n (h d) -> b h n d", h=self.heads), qkv)

        q = q * self.scale

        attn = torch.einsum("b h i d, b h j d -> b h i j", q, k)
        attn = attn.softmax(dim=-1)
        attn = self.attn_drop(attn)

        x = torch.einsum("b h i j, b h j d -> b h i d", attn, v)
        x = rearrange(x, "b h n d -> b n (h d)")

        return self.proj_drop(self.proj(x))


# TODO: check if Pytorch implementation is ok
class TransformerEncoderLayer(nn.Module):
    """
    Inspired by torch.nn.TransformerEncoderLayer and
    rwightman's timm package.
    """

    def __init__(
        self,
        dim_hidden,
        nhead,
        dim_feedforward=2048,
        dropout=0.1,
        attention_dropout=0.1,
        drop_path_rate=0.1,
    ):
        super().__init__()

        self.pre_norm = nn.LayerNorm(dim_hidden)
        self.self_attn = AttentionCCT(
            dim=dim_hidden,
            num_heads=nhead,
            attention_dropout=attention_dropout,
            projection_dropout=dropout,
        )

        self.linear1 = nn.Linear(dim_hidden, dim_feedforward)
        self.dropout1 = nn.Dropout(dropout)
        self.norm1 = nn.LayerNorm(dim_hidden)
        self.linear2 = nn.Linear(dim_feedforward, dim_hidden)
        self.dropout2 = nn.Dropout(dropout)

        self.drop_path = DropPath(drop_path_rate)

        self.activation = F.gelu

    def forward(self, src, *args, **kwargs):
        src = src + self.drop_path(self.self_attn(self.pre_norm(src)))
        src = self.norm1(src)
        src2 = self.linear2(self.dropout1(self.activation(self.linear1(src))))
        src = src + self.drop_path(self.dropout2(src2))
        return src


class DropPath(nn.Module):
    def __init__(self, drop_prob=None):
        super().__init__()
        self.drop_prob = float(drop_prob)

    def forward(self, x):
        batch, drop_prob, device, dtype = x.shape[0], self.drop_prob, x.device, x.dtype

        if drop_prob <= 0.0 or not self.training:
            return x

        keep_prob = 1 - self.drop_prob
        shape = (batch, *((1,) * (x.ndim - 1)))

        keep_mask = torch.zeros(shape, device=device).float().uniform_(0, 1) < keep_prob
        output = x.div(keep_prob) * keep_mask.float()
        return output


class TransformerClassifier(nn.Module):
    def __init__(
        self,
        seq_pool=True,
        embedding_dim=768,
        num_layers=2,
        num_heads=2,
        mlp_ratio=2.0,
        dropout=0.1,
        attention_dropout=0.1,
        stochastic_depth_rate=0.1,
        positional_embedding="sine",
        seq_length=None,
        *args,
        **kwargs,
    ):
        super().__init__()
        assert positional_embedding in {"sine", "learnable", "none"}

        dim_feedforward = int(embedding_dim * mlp_ratio)
        self.embedding_dim = embedding_dim
        self.seq_length = seq_length
        self.seq_pool = seq_pool

        assert exists(seq_length) or positional_embedding == "none", (
            f"Positional embedding is set to {positional_embedding} and"
            f" the sequence length was not specified."
        )

        if not seq_pool:
            seq_length += 1
            self.class_emb = nn.Parameter(
                torch.zeros(1, 1, self.embedding_dim), requires_grad=True
            )
        else:
            self.attention_pool = nn.Linear(self.embedding_dim, 1)

        if positional_embedding == "none":
            self.positional_emb = None
        elif positional_embedding == "learnable":
            self.positional_emb = nn.Parameter(
                torch.zeros(1, seq_length, embedding_dim), requires_grad=True
            )
            nn.init.trunc_normal_(self.positional_emb, std=0.2)
        else:
            self.positional_emb = nn.Parameter(
                sinusoidal_embedding(seq_length, embedding_dim),
                requires_grad=False,
            )

        self.dropout = nn.Dropout(p=dropout)

        dpr = [x.item() for x in torch.linspace(0, stochastic_depth_rate, num_layers)]

        self.blocks = nn.ModuleList(
            [
                TransformerEncoderLayer(
                    dim_hidden=embedding_dim,
                    nhead=num_heads,
                    dim_feedforward=dim_feedforward,
                    dropout=dropout,
                    attention_dropout=attention_dropout,
                    drop_path_rate=layer_dpr,
                )
                for layer_dpr in dpr
            ]
        )

        self.norm = nn.LayerNorm(embedding_dim)

        self.apply(self.init_weight)

    def forward(self, x):
        if not exists(self.positional_emb) and x.size(1) < self.seq_length:
            x = F.pad(
                x, (0, 0, 0, self.n_channels - x.size(1)), mode="constant", value=0
            )

        if exists(self.positional_emb):
            x += self.positional_emb

        x = self.dropout(x)

        for blk in self.blocks:
            x = blk(x)

        x = self.norm(x)

        attn_weights = rearrange(self.attention_pool(x), "b n 1 -> b n")
        x = torch.einsum("b n, b n d -> b d", attn_weights.softmax(dim=1), x)

        return x

    @staticmethod
    def init_weight(m):
        if isinstance(m, nn.Linear):
            nn.init.trunc_normal_(m.weight, std=0.02)
            if isinstance(m, nn.Linear) and exists(m.bias):
                nn.init.constant_(m.bias, 0)
        elif isinstance(m, nn.LayerNorm):
            nn.init.constant_(m.bias, 0)
            nn.init.constant_(m.weight, 1.0)


class CCT1d(nn.Module):
    def __init__(
        self,
        n_class=2,
        n_timepoints=2000,
        in_channels=19,
        dim_hidden=128,
        patch_size=3,
        n_heads=2,
        n_layers=2,
        *args,
        **kwargs,
    ):
        super().__init__()

        self.tokenizer = CCTTokenizer(
            in_channels,
            n_timepoints,
            patch_size,
            dim_hidden,
        )

        self.classifier = TransformerClassifier(
            seq_length=self.tokenizer.get_seq_length(),
            embedding_dim=dim_hidden,
            num_layers=n_layers,
            num_heads=n_heads,
            dropout=0.3,
            attention_dropout=0.1,
            stochastic_depth=0.1,
            *args,
            **kwargs,
        )
        self.fc = nn.Linear(dim_hidden, n_class)

    def forward(self, x):
        x = self.tokenizer(x)
        # Change classifier for other name
        x = self.classifier(x)

        return self.fc(x)


class FBCSPViT(nn.Module):
    def __init__(
        self,
        n_class=2,
        n_timepoints=2000,
        in_channels=19,
        embedding_dim=128,
        kernel_size=3,
        n_heads=2,
        n_layers=2,
        *args,
        **kwargs,
    ):
        super().__init__()

        self.tokenizer = FBCSPTokenizer(
            in_channels=in_channels,
            dim_hidden=embedding_dim,
            patch_size=kernel_size,
        )

        self.classifier = TransformerClassifier(
            seq_length=self.tokenizer.get_seq_length(),
            embedding_dim=embedding_dim,
            num_layers=n_layers,
            seq_pool=True,
            num_heads=n_heads,
            dropout=0.3,
            attention_dropout=0.1,
            stochastic_depth=0.1,
            *args,
            **kwargs,
        )
        self.fc = nn.Linear(embedding_dim, n_class)

    def forward(self, x):
        x = self.tokenizer(x)
        x = self.classifier(x)

        return self.fc(x)
