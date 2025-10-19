#!/usr/bin/env ipython
"""
Helper functions for working with eeg files and data.
"""
from pathlib import Path
import numpy as np


def get_eeg_id(filename: str | Path) -> str:
    filename = Path(filename)
    filename = filename.with_suffix("").name
    eeg_id = filename.split("_")[1]
    eeg_id = eeg_id.split("-")[0]
    return eeg_id


def extract_ptid(filename: str | Path) -> str:
    filename = Path(filename)
    filename = filename.with_suffix("").name
    ptid = filename.split("_")[0]
    return ptid


def get_event_list(epoched_eeg):
    """Extract ordered list of events in epoched_eeg."""
    event_indices = epoched_eeg.events[:, 2]
    event_id_map = epoched_eeg.event_id
    event_inv_map = {v: k for k, v in event_id_map.items()}
    epoch_event_list = [event_inv_map[i] for i in event_indices]
    return epoch_event_list


def get_band_from_level(dwt_level):
    level_to_band = {
        "Level_1": "gamma",
        "Level_2": "beta_h",
        "Level_3": "beta_l",
        "Level_4": "alpha",
        "Level_5": "theta",
        "Level_6": "delta",
    }
    band = level_to_band.get(dwt_level)
    return band


def channel_map(ch):
    ch = ch.split("-")[0]
    ch = ch.replace("EEG ", "")
    return ch


def get_side(channel_name):
    electrode_pos = channel_name[-1]
    if electrode_pos.isdigit():
        if int(electrode_pos) % 2 == 0:
            side = "right"
        else:
            side = "left"
    else:
        side = "vertex"

    return side


def get_region_side(channel_name: str):
    if channel_name is None:
        return "none"
    try:
        electrode_pos = channel_name[-1]
        if electrode_pos.isdigit():
            if int(electrode_pos) % 2 == 0:
                side = "right"
            else:
                side = "left"
        else:
            side = "vertex"

        electrode_pos = channel_name[0]
        regions = {
            "F": "frontal",
            "T": "temporal",
            "P": "parietal",
            "C": "central",
            "O": "occipital",
        }
        region = regions.get(electrode_pos)

        region_side = "{}_{}".format(region, side)

    except TypeError:
        region_side = "none"

    return region_side


def get_region(channel_name):
    electrode_pos = channel_name[0]
    regions = {
        "F": "frontal",
        "T": "temporal",
        "P": "parietal",
        "C": "central",
        "O": "occipital",
    }
    region = regions.get(electrode_pos)
    return region


def get_event(epoch_name: str) -> str:
    event_map = {
        "PAT": "montage",
        "PHOTO": "ips",
        "HV": "hv",
        "POST HV": "post_hv",
        "YEUX FER": "eyes_closed",
        "YEUX OUV": "eyes_opened",
    }

    prefix = next(filter(epoch_name.startswith, event_map.keys()), None)

    if prefix is not None:
        return event_map[prefix]
    else:
        return "other"
