"""
Data augmentation for EEG signal

The augmentation's parametrization allows to integrate them into the
RandAugment algorithm:

Cubuk, E. D., Zoph, B., Shlens, J. & Le, Q. V. RandAugment: Practical automated
data augmentation with a reduced search space.
Preprint at https://doi.org/10.48550/arXiv.1909.13719 (2019).

"""

# /usr/bin/env ipython
from abc import ABC, abstractmethod
import torch
from scipy.signal import butter, sosfilt
import numpy as np
import random


def standard_scale(eeg, eps=1e-20):
    means = eeg.mean(dim=-1, keepdim=True)
    stds = eeg.std(dim=-1, keepdim=True) + eps

    return (eeg - means) / stds


class Crop:
    def __init__(self, n_timepoints):
        self.n_timepoints = n_timepoints

    def __call__(self, eeg):
        return eeg[..., : self.n_timepoints]


class RandAugment:
    def __init__(self, n, m, augment_list):
        self.n = n
        self.m = m  # [0, 10]
        self.augment_list = augment_list

    def __call__(self, eeg):
        ops = random.choices(self.augment_list, k=self.n)
        for op in ops:
            op.magnitude = self.m
            eeg = op(eeg)

        return eeg.float()


class EEGAug(ABC):
    def __init__(self, magnitude=5):
        self.magnitude = magnitude

    @abstractmethod
    def augment(self, eeg: torch.Tensor) -> torch.Tensor:
        raise NotImplementedError

    def __call__(self, eeg: torch.Tensor) -> torch.Tensor:
        if random.choice([0, 1]) == 0:
            return eeg
        else:
            return self.augment(eeg)


### Frequency-based augmentation
class BPFilter(EEGAug):
    """Filters out a random frequency band"""

    def __init__(self, sample_freq=200, **kwargs):
        super().__init__(**kwargs)
        self.sample_freq = sample_freq

    def __str__(self):
        return "BPFilter"

    def augment(self, eeg):
        min_bandwidth = 0.05 * self.sample_freq
        max_bandwidth = self.sample_freq / 2 - min_bandwidth  # Nyquist theorem
        bandwidth = min_bandwidth + (max_bandwidth - min_bandwidth) / self.magnitude

        # Randomly decide the start frequency of the bandpass filter
        l_freq = np.random.uniform(1, self.sample_freq / 2 - bandwidth)
        h_freq = l_freq + bandwidth
        filter = butter(
            4, [l_freq, h_freq], btype="bandstop", output="sos", fs=self.sample_freq
        )
        filtered = sosfilt(filter, eeg, axis=-1)

        return torch.from_numpy(filtered)


class LPFilter(EEGAug):
    """Applies a random LP filter"""

    def __init__(self, sample_freq=200, **kwargs):
        super().__init__(**kwargs)
        self.sample_freq = sample_freq

    def __str__(self):
        return "LPFilter"

    def augment(self, eeg):
        nyquist = self.sample_freq / 2
        low_pass = nyquist - (nyquist - 15) * self.magnitude / 10

        random_factor = random.uniform(-nyquist / 10, nyquist / 10)

        l_freq = max(min(low_pass + random_factor, nyquist - 1), 15)
        filter = butter(
            4,
            l_freq,
            btype="lowpass",
            output="sos",
            fs=self.sample_freq,
        )
        filtered = sosfilt(filter, eeg, axis=-1)

        return torch.from_numpy(filtered)


class MaskRectangle(EEGAug):
    """Mask a segment of time in a random set of channels"""

    def __init__(self, **kwargs):
        super().__init__(**kwargs)

    def __str__(self):
        return "MaskRectangle"

    def augment(self, eeg):
        self.mask = random_rectangular_mask(*eeg.shape[-2:], M=self.magnitude)

        masked_eeg = np.where(self.mask, 0, eeg)
        return torch.from_numpy(masked_eeg)


class MaskChannel(EEGAug):
    def __init__(self, **kwargs):
        super().__init__(**kwargs)

    def __str__(self):
        return "MaskChannel"

    def augment(self, eeg):
        channels = eeg.shape[-2]

        self.mask = mask_random_channels(channels, M=self.magnitude)
        masked_eeg = np.where(self.mask, 0, eeg)

        return torch.from_numpy(masked_eeg)


class ScaleAmpChannel(EEGAug):
    """Scale the amplitude in a random set of channels"""

    def __init__(self, **kwargs):
        super().__init__(**kwargs)

    def __str__(self):
        return "ScaleAmpChannel"

    def augment(self, eeg):
        channels = eeg.shape[-2]

        self.mask = mask_random_cont_channels(channels, M=self.magnitude)

        amp_factor = np.exp(random.uniform(np.log(0.10), np.log(5)))

        amp_eeg = np.where(self.mask, eeg * amp_factor, eeg)

        return torch.from_numpy(amp_eeg)


class GaussianNoise(EEGAug):
    def __init__(self, **kwargs):
        super().__init__(**kwargs)

    def __str__(self):
        return "GaussianNoise"

    def augment(self, eeg):
        channels = eeg.shape[-2]

        self.mask = mask_random_channels(channels, self.magnitude)

        # Determine the maximum absolute value of the EEG signal within the masked channels
        amplitude = torch.max(eeg, -1).values - torch.min(eeg, -1).values
        mean_amplitude = torch.mean(amplitude)
        noise_std = (self.magnitude / 10.0) * (0.1 * mean_amplitude)

        # Generate Gaussian noise for the EEG data
        noise = np.random.normal(0, noise_std, eeg.shape)

        # Add the noise only to the masked channels
        noisy_eeg = np.where(self.mask, eeg + noise, eeg)

        return torch.from_numpy(noisy_eeg)


########
# Masks
def mask_random_channels(channels, M):
    # Max 80% probability of dropping all electrodes
    probability = M / 12.0

    # Create the mask
    mask = np.random.choice(
        [True, False], size=channels, p=[probability, 1 - probability]
    )

    return mask[:, np.newaxis]


def mask_random_cont_channels(channels, M):
    mask = np.zeros(channels, dtype=bool)
    min_channels = int(((M - 1) / 10.0 * channels) / 2) + 1
    max_channels = int(M / 10.0 * channels)
    amp_channels = min(np.random.randint(min_channels, max_channels + 1), channels)

    top_channel = np.random.randint(0, channels - amp_channels + 1)

    mask[top_channel : top_channel + amp_channels] = True

    return mask[:, np.newaxis]


def random_rectangular_mask(channels, time, M):
    # Initialize a matrix full of zeros (False values for a mask)
    mask = np.zeros((channels, time), dtype=bool)

    # Decide potential minimum and maximum sizes of the rectangle based on M
    min_rect_height = int(((M - 1) / 10.0 * channels) / 2) + 1
    max_rect_height = int(M / 10.0 * channels)

    min_rect_width = int(((M - 1) / 10.0 * time) / 2) + 1
    max_rect_width = int(M / 10.0 * time)

    # Randomly decide the size of the rectangle within that range
    rect_height = min(np.random.randint(min_rect_height, max_rect_height + 1), channels)
    rect_width = min(np.random.randint(min_rect_width, max_rect_width + 1), time)

    # Randomly decide the position (top-left corner) of the rectangle
    top_left_x = np.random.randint(0, time - rect_width + 1)
    top_left_y = np.random.randint(0, channels - rect_height + 1)

    # Fill in the mask for the rectangular region
    mask[
        top_left_y : top_left_y + rect_height, top_left_x : top_left_x + rect_width
    ] = True

    return mask
