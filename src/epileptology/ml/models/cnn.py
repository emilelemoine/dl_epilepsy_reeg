#!/usr/bin/env ipython
"""
CNN models for EEG data.

For testing:
eeg = torch.from_numpy(np.load("tests/test_data/torch_test_dataset/data.npy"))
labels = pd.read_feather("tests/test_data/torch_test_dataset/labels.feather")["seizure_recurrence_3m"]

"""

import torch
import torch.nn as nn
import torch.nn.functional as F


class SeparableConv1d(nn.Module):
    def __init__(self, in_channels, out_channels, kernel_size, **kwargs):
        super().__init__(**kwargs)
        self.depthwise = nn.Conv1d(
            in_channels,
            in_channels,
            kernel_size=kernel_size,
            padding="same",
            groups=in_channels,
            bias=False,
        )
        self.pointwise = nn.Conv1d(
            in_channels, out_channels, kernel_size=1, padding="same"
        )

    def forward(self, x):
        out = self.depthwise(x)
        out = self.pointwise(out)
        return out


class EEGNet(nn.Module):
    """
    EEGNet from [1].

    References
    ----------
    .. [1] 1. Lawhern, V. J. et al. EEGNet: a compact convolutional neural
       network for EEG-based brain–computer interfaces.
       J. Neural Eng. 15, 056013 (2018).
    """

    def __init__(
        self,
        n_class=2,
        in_channels=19,
        n_timepoints=2001,
        temporal_filters=8,  # F1
        pointwise_filters=16,  # F2
        depth=2,  # Number of spatial filt for each temp conv
        dropout=0.5,
        norm_rate=0.25,
    ):
        super().__init__()

        kernel_size = n_timepoints // 2

        self.time_conv = nn.Conv1d(
            in_channels=in_channels,
            out_channels=temporal_filters * in_channels,
            kernel_size=kernel_size,
            stride=1,
            groups=in_channels,
            padding="same",
            bias=False,
        )

        self.new_shape = (in_channels, temporal_filters)
        self.batch_norm1 = nn.BatchNorm2d(num_features=temporal_filters)

        # Missing the Maxnorm constraint
        self.depthwise_conv = nn.Conv2d(
            in_channels=temporal_filters,
            out_channels=depth * temporal_filters,
            groups=temporal_filters,
            kernel_size=(in_channels, 1),
            stride=1,
            padding="valid",
            bias=False,
        )
        self.l_out = n_timepoints - (in_channels - 1) + 1

        self.batch_norm2 = nn.BatchNorm1d(num_features=depth * temporal_filters)
        self.avg_pool1 = nn.AvgPool1d(kernel_size=4)
        self.dropout1 = nn.Dropout(p=dropout)

        self.separable_conv = SeparableConv1d(
            depth * temporal_filters, pointwise_filters, 16
        )

        self.batch_norm3 = nn.BatchNorm1d(num_features=pointwise_filters)
        self.avg_pool2 = nn.AvgPool1d(kernel_size=8)
        self.dropout2 = nn.Dropout(p=dropout)

        final_dim = n_timepoints // (8 * 4)
        self.fc = nn.Linear(pointwise_filters * final_dim, n_class)

    def __str__(self):
        return "EEGNet"

    def forward(self, input):
        x = self.time_conv(input)
        shape = (input.shape[0],) + self.new_shape + (input.shape[-1],)
        x = x.reshape(shape).permute(0, 2, 1, 3)
        x = self.batch_norm1(x)
        x = self.depthwise_conv(x).squeeze(2)
        # constraint to maxnorm
        x = self.batch_norm2(x)
        x = F.elu(x)
        x = self.avg_pool1(x)
        x = self.dropout1(x)

        x = self.separable_conv(x)
        x = self.batch_norm3(x)
        x = F.elu(x)
        x = self.avg_pool2(x)
        x = self.dropout2(x)

        x = torch.flatten(x, start_dim=1)

        out = self.fc(x)
        # constraint to maxnorm (norm_rate)

        return out


class ShallowConvNet(nn.Module):
    """
    Shallow ConvNet model from [2].

    References
    ----------
    .. [2] Schirrmeister, R. T., Springenberg, J. T., Fiederer, L. D. J.,
       Glasstetter, M., Eggensperger, K., Tangermann, M., Hutter, F. & Ball, T. (2017).
       Deep learning with convolutional neural networks for EEG decoding and
       visualization.
       Human Brain Mapping , Aug. 2017. Online: http://dx.doi.org/10.1002/hbm.23730
    """

    def __init__(
        self,
        n_class=2,
        in_channels=19,
        kernel_size=16,
        space_out_channels=40,
        time_out_channels=40,
        pool_output=80,
        dropout=0.5,
        **kwargs,
    ):
        super().__init__()

        # Reparametrized as 1D convolutions (compared to original paper)
        self.space_conv = nn.Conv1d(
            in_channels=in_channels,
            out_channels=space_out_channels,
            kernel_size=kernel_size,
            stride=1,
            padding="same",
            bias=False,
        )
        self.time_conv = nn.Conv1d(
            in_channels=space_out_channels,
            out_channels=time_out_channels,
            kernel_size=1,
            stride=1,
            padding="same",
            bias=False,
        )
        self.batch_norm = nn.BatchNorm1d(num_features=time_out_channels)
        self.max_pool = nn.AdaptiveMaxPool1d(output_size=pool_output)
        self.dropout = nn.Dropout(p=dropout)
        self.fc = nn.Linear(pool_output * time_out_channels, n_class)

    def __str__(self):
        return "ShallowNet"

    def forward(self, input):
        x = self.space_conv(input)
        x = F.relu(self.time_conv(x))
        x = self.batch_norm(x)
        x = self.max_pool(x)
        x = torch.log(torch.clamp(x, 1e-7))

        x = torch.flatten(x, start_dim=1)

        x = self.dropout(x)
        out = self.fc(x)
        return out


class InceptionModule(nn.Module):
    def __init__(
        self,
        in_channels: int,
        bottleneck_filters: int,  # m
        conv_filters: int,
        kernel_sizes: list[int],
        **kwargs,
    ):
        super().__init__(**kwargs)
        self.bottleneck = nn.Conv1d(
            in_channels=in_channels,
            out_channels=bottleneck_filters,
            kernel_size=1,
            padding="same",
            bias=False,
        )

        self.parallel_conv = nn.ModuleList()
        for kern in kernel_sizes:
            self.parallel_conv.append(
                nn.Conv1d(
                    in_channels=bottleneck_filters,
                    out_channels=conv_filters,
                    kernel_size=kern,
                    padding="same",
                    bias=False,
                )
            )

        self.max_pool = nn.Sequential(
            nn.MaxPool1d(kernel_size=3, stride=1, padding=1),
            nn.Conv1d(
                in_channels=in_channels,
                out_channels=conv_filters,
                kernel_size=1,
                padding="same",
                bias=False,
            ),
        )

        self.batch_norm = nn.BatchNorm1d(num_features=4 * conv_filters)

    def forward(self, input):
        bottleneck = self.bottleneck(input)
        max_pool = self.max_pool(input)
        mv_x = torch.cat(
            [conv(bottleneck) for conv in self.parallel_conv] + [max_pool], dim=1
        )
        x = self.batch_norm(mv_x)
        output = F.relu(x)

        return output


class InceptionBlock(nn.Module):
    def __init__(
        self,
        in_channels=19,
        bottleneck_filters=32,  # m
        conv_filters=32,
        kernel_size=40,
        **kwargs,
    ):
        super().__init__(**kwargs)

        inception_modules = []

        kernel_sizes = [kernel_size // (2**i) for i in range(3)]
        inception_in_channels = in_channels
        for _ in range(3):
            inception_modules.append(
                InceptionModule(
                    in_channels=inception_in_channels,
                    bottleneck_filters=bottleneck_filters,
                    conv_filters=conv_filters,
                    kernel_sizes=kernel_sizes,
                )
            )
            inception_in_channels = 4 * conv_filters

        self.inception_modules = nn.Sequential(*inception_modules)

        self.shortcut = nn.Sequential(
            nn.Conv1d(
                in_channels=in_channels,
                out_channels=inception_in_channels,
                kernel_size=1,
                padding="same",
                bias=False,
            ),
            nn.BatchNorm1d(num_features=inception_in_channels),
        )

    def forward(self, input):
        x = input
        x = self.inception_modules(x)

        res = self.shortcut(input)
        output = x + F.relu(res)

        return output


class InceptionTime(nn.Module):
    def __init__(
        self,
        n_class=2,
        in_channels=19,
        n_timepoints=2001,
        bottleneck_filters=32,  # m
        conv_filters=32,
        kernel_size=40,
        n_blocks=5,
        dropout=0.5,
    ):
        super().__init__()

        net = []
        for _ in range(n_blocks):
            net.append(
                InceptionBlock(
                    in_channels=in_channels,
                    bottleneck_filters=bottleneck_filters,
                    conv_filters=conv_filters,
                    kernel_size=kernel_size,
                )
            )
            in_channels = 4 * conv_filters

        self.net = nn.Sequential(*net)
        self.gap = nn.AvgPool1d(kernel_size=1)
        self.dropout = nn.Dropout(dropout)
        self.fc = nn.Linear(n_timepoints * 4 * conv_filters, n_class)

    def __str__(self):
        return "InceptionTime"

    def forward(self, input):
        x = self.net(input)

        x = self.gap(x)
        x = torch.flatten(x, start_dim=1)
        x = self.dropout(x)
        out = self.fc(x)
        return out
