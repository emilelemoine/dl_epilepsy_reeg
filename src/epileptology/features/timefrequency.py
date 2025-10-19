#!/usr/bin/env ipython
import pywt
import numpy as np

FrequencyBand = tuple[float, float]


def get_wpd_freqs(max_level: int, sfreq: float) -> list[FrequencyBand]:
    """Get frequency bands of Wavelet Packet decomposition"""
    wpd_freqs = [
        (
            n * sfreq / 2**max_level,
            (n + 1) * sfreq / 2**max_level,
        )
        for n in range(2 ** (max_level - 1))
    ]

    return wpd_freqs


def get_dwt_freqs(max_level: int, sfreq: float) -> list[FrequencyBand]:
    """Get frequency bands of Wavelet Packet decomposition"""
    dwt_freqs: list[FrequencyBand] = [
        (
            (sfreq / 2 ** (n + 2) if n != max_level else 0),
            sfreq / 2 ** (n + 1),
        )
        for n in reversed(range(max_level + 1))
    ]

    return dwt_freqs


def wpd_eeg(
    eeg: np.ndarray,
    wavelet: str = "sym5",
    max_level: int = 6,
    sfreq: float = 200,
) -> tuple[dict, np.ndarray]:
    """Compute WPD on the last dimension
    The coefficients are downsampled at each decomposition level, while the
    reconstructed signal has the same shape as original signal.

    Args:
        eeg: EEG with last dimension containing single-channel signal
        max_level: max level of WPD
        wavelet: name of wavelet
    Returns:
        tuple with dictionary of WPD coefficients and array of reconstructed signal
            at each level
    """

    wp = pywt.WaveletPacket(eeg, wavelet, mode="smooth", maxlevel=max_level, axis=-1)
    all_nodes = [node.path for node in wp.get_level(max_level, "freq")]

    # Remove all frequencies above nyquist
    nyquist_node = int(len(all_nodes) / 2)
    nodes = all_nodes[:nyquist_node]

    reconstr = np.zeros(shape=(eeg.shape + (len(nodes),)))
    # Iterate through decompositions at last level
    for i, node in enumerate(nodes):
        new_wp = pywt.WaveletPacket(
            np.zeros(eeg.shape), wavelet, mode="smooth", maxlevel=max_level, axis=-1
        )
        new_wp[node] = wp[node].data
        reconstr[..., i] = new_wp.reconstruct()

    # Dictionary as each node has different shape (downsampled)
    freqs = get_wpd_freqs(max_level, sfreq)
    coeff = {f: wp[node].data for f, node in zip(freqs, nodes)}

    # Put timepoints on last axis
    return coeff, reconstr.swapaxes(-1, -2)


def dwt_eeg(
    eeg: np.ndarray,
    wavelet: str = "sym5",
    max_level: int = 5,
    sfreq: float = 200,
) -> tuple[dict, np.ndarray]:
    """Compute DWT on the last dimension.

    The coefficients are downsampled at each decomposition level, while the
    reconstructed signal has the same shape as original signal.

    Args:
        eeg: EEG with last dimension containing single-channel signal
        max_level: max level of DWT
        wavelet: name of wavelet
    Returns:
        tuple with dictionary of DWT coefficients and array of reconstructed signal
            at each level
    """

    dwt = pywt.wavedec(eeg, wavelet, mode="smooth", level=max_level, axis=-1)
    coeff_names = [f"cA{max_level}"] + [f"cD{n+1}" for n in reversed(range(max_level))]

    # Dictionary as each node has different shape (downsampled)
    coeff = {name: data for (name, data) in zip(coeff_names, dwt)}

    reconstr = np.zeros(shape=(eeg.shape + (len(coeff_names),)))
    # Iterate through every node of the decomposition
    for i, node in enumerate(coeff_names):
        reconstr_coeffs = {
            c: (np.zeros_like(data) if c != node else data) for c, data in coeff.items()
        }
        reconstr[..., i] = pywt.waverec(
            list(reconstr_coeffs.values()),
            wavelet,
            mode="smooth",
            axis=-1,
        )[
            ..., : eeg.shape[-1]
        ]  # Sometimes, waverec needs trimming

    freqs = get_dwt_freqs(max_level, sfreq)
    coeff = {f: coeff for f, coeff in zip(freqs, coeff.values())}

    # Put timepoints on last axis
    return coeff, reconstr.swapaxes(-1, -2)
