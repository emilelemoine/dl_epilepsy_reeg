"""
EEG processing functions.

For testing:
eeg = read_edf("tests/test_data/edf/S126565_NE201870291401.edf")
eeg = read_edf("tests/test_data/edf/S5472372_NE201870366801.edf")
Next has a lot of target_events:
eeg = read_edf("tests/test_data/edf/S5105748_NE201870689301.edf")
eeg = read_edf("tests/test_data/edf/S549451_NE201870431301.edf")
"""

from pathlib import Path
import mne
from mne.io import Raw
from mne.io.edf.edf import RawEDF
from mne.io.base import BaseRaw
import sys

try:
    import autoreject
except ModuleNotFoundError:
    import h5io

    sys.modules["mne.externals.h5io"] = h5io
    import autoreject
import numpy as np
import pandas as pd
import polars as pl
import warnings
import zarr

from epileptology import settings
from epileptology.utils import eeg_helpers
from epileptology.utils import toolkit as tk
from typing import TypeAlias, Iterable
from dataclasses import dataclass
from abc import ABC, abstractmethod

RawEEG: TypeAlias = BaseRaw | Raw | RawEDF
mne.set_log_level("ERROR")


def read_edf(
    edf_file: str | Path, channels: list[str] | None = None, **kwargs
) -> RawEEG:
    """Load edf file"""

    if channels is None:
        channels = settings.ELECTRODES

    edf_file_path = Path(edf_file)
    eeg: RawEEG = mne.io.read_raw_edf(edf_file_path, **kwargs)

    # Store eeg_id here just in case
    eeg.info["temp"] = {"eeg_id": eeg_helpers.get_eeg_id(edf_file_path.name)}
    eeg.rename_channels(eeg_helpers.channel_map)
    eeg = eeg.pick_channels(channels, ordered=True)  # type: ignore
    eeg.set_montage(mne.channels.make_standard_montage("standard_1020"))

    return eeg


def filter_eeg(eeg: RawEEG, notch_filter=60, l_freq=1, h_freq=70) -> Raw | RawEEG:
    """Filters EEG (returns a second instance of EEG)."""
    if not eeg.preload:
        eeg.load_data()

    # MNE functions modify instance inplace
    filtered_eeg = eeg.copy()
    if notch_filter is None:
        method = "spectrum_fit"
    else:
        method = "fir"
    filtered_eeg.notch_filter(notch_filter, picks="all", method=method)
    filtered_eeg.filter(l_freq=l_freq, h_freq=h_freq, picks="all")
    return filtered_eeg


def clean_eeg(
    eeg: mne.Epochs,
    n_interpolates: list | np.ndarray = np.array([1, 3, 6, 9]),
    n_consensus_percs: int = 4,
    cv: int = 5,
) -> mne.Epochs:
    """Automated rejection and interpolation of bad data spans.

    Args:
        eeg: Epoched, filtered EEG
        n_interpolates: Number of electrodes to interpolate
        n_consensus_percs: Number of percentages for bad electrodes needed to
                            label a segment as "bad"
        cv: Cross validation folds
    Returns:
        Cleaned epoch object

    Ref: Mainak Jas, Denis Engemann, Yousra Bekhti, Federico Raimondo, and
    Alexandre Gramfort. 2017. “Autoreject: Automated artifact rejection for
    MEG and EEG data”. NeuroImage, 159, 417-429.
    """

    if eeg.get_montage() is None:
        eeg.set_montage(mne.channels.make_standard_montage("standard_1020"))
    n_epochs = eeg.events.shape[0]

    if n_epochs < 3:
        warnings.warn(
            f"Number of Epochs ({n_epochs}) is too small for artifact rejection, "
            "returning uncorrected EEG."
        )
        return eeg

    consensus_percs = np.linspace(0, 0.9, n_consensus_percs)

    rejector = autoreject.AutoReject(
        n_interpolates, consensus_percs, cv=min(n_epochs, cv), verbose=False
    )

    rejector.fit(eeg.load_data())
    eeg_cleaned = rejector.transform(eeg)  # type: ignore

    return eeg_cleaned  # type: ignore


@dataclass
class MNEEvents:
    # Array with columns (onset, duration, description)
    event_array: np.ndarray = None
    # Dict with event_id: event_name
    event_dict_name_id: dict[str, int] = None
    sfreq: int = 200

    def __post_init__(self):
        self.event_dict_name_id = {
            e.strip(): k for e, k in self.event_dict_name_id.items()
        }

    @property
    def event_dict_id_name(self) -> dict[int, str]:
        return {v: k for k, v in self.event_dict_name_id.items()}

    @property
    def event_df(self) -> pd.DataFrame:
        """Dataframe with columns onset, duration, event_id"""
        event_df = pd.DataFrame(
            self.event_array, columns=["onset", "duration", "event_id"]
        )
        event_df["event_name"] = event_df["event_id"].map(self.event_dict_id_name)
        return event_df

    @property
    def mne_annotations(self) -> mne.Annotations:
        """MNE compatible format"""
        return mne.annotations_from_events(
            self.event_array, self.sfreq, self.event_dict_id_name
        )

    # def mne_events(self) ->


def remap_duplicate_segments(events: MNEEvents):
    """Build new mapping for MNEEvents object with new keys for duplicates"""
    new_events = MNEEvents(np.zeros_like(events.event_array), dict())
    next_new_event_num_key = max(events.event_dict_name_id.values()) + 1

    for i, row in enumerate(events.event_array):
        # Int key of event
        event_num_key: int = row[2]
        # Str name of event
        try:
            event_name: str = events.event_dict_id_name[event_num_key]
        except KeyError:
            event_name = "Unknown"

        new_event_suffix = 1
        new_event_name = event_name

        while new_event_name in new_events.event_dict_name_id:
            new_event_name = f"{event_name}_{new_event_suffix}"
            new_event_suffix += 1

        if new_event_name != event_name:
            new_event_num_key = next_new_event_num_key
            next_new_event_num_key += 1

            new_events.event_dict_name_id[new_event_name] = new_event_num_key
            new_events.event_array[i] = row
            new_events.event_array[i, 2] = new_event_num_key

        else:
            new_events.event_dict_name_id[new_event_name] = event_num_key
            new_events.event_array[i] = row

    return new_events


def mark_bad_events(event_to_mark: str, eeg: RawEEG) -> RawEEG:
    """Add "BAD" annotations to the EEG for specific events"""
    eeg_events = MNEEvents(*mne.events_from_annotations(eeg))
    if event_to_mark in eeg_events.event_dict_name_id:
        rows_to_mark = eeg_events.event_df[
            eeg_events.event_df["event_name"].str.contains(event_to_mark)
        ]
        eeg.annotations.append(
            eeg.times[rows_to_mark.onset],
            2.0 * len(rows_to_mark),
            "BAD" * len(rows_to_mark),
        )

    return eeg


def segment_eeg(
    eeg: RawEEG,
    target_events: list[str] | None = None,
    tmin: float = 0,
    tmax: float = 10,
) -> mne.Epochs:
    """Wrapper for creating an mne Epochs object

    Args:
        eeg: EEG
        target_events: list of events to extract (default list in settings file)
        tmin = start of epoch after event annotation (in seconds)
        tmax = end of epoch after event annotation (in seconds)
        as_array: whether to return epochs as numpy array. If False, returns mne.Epochs
            object
    """
    if target_events is None:
        target_events = settings.EVENTS
    #
    target_events = [
        "YEUX FERMÃ\x89S" if e == "YEUX FERMÃ\\x89S" else e for e in target_events
    ]
    initial_eeg_events = MNEEvents(
        *mne.events_from_annotations(eeg), sfreq=eeg.info["sfreq"]
    )
    eeg_events_with_duplicates = remap_duplicate_segments(initial_eeg_events)
    eeg.set_annotations(eeg_events_with_duplicates.mne_annotations)
    # Update EEG events with duplicates
    eeg_events = MNEEvents(*mne.events_from_annotations(eeg), sfreq=eeg.info["sfreq"])

    # Filter event DF with target events and keep MNE cols
    target_events_re = "|".join(target_events)
    target_events_df = eeg_events.event_df.loc[
        eeg_events.event_df["event_name"].str.contains(target_events_re)
    ]

    # mne.Epochs need array AND dict with event key -> name
    events_to_segment_array = np.array(
        target_events_df.loc[:, ["onset", "duration", "event_id"]]
    )
    events_to_segment_id = dict(
        zip(target_events_df["event_name"], target_events_df["event_id"])
    )

    # Mark IMP CHECK as bad for 2 seconds following start
    eeg = mark_bad_events("IMP CHECK", eeg)

    epoched_eeg = mne.Epochs(
        eeg,
        events=events_to_segment_array,
        event_id=events_to_segment_id,
        tmin=tmin,
        tmax=tmax,
        reject_by_annotation=True,
        baseline=(None, None),
        event_repeated="drop",
    )

    return epoched_eeg


def segment_overlapping_windows(
    eeg: RawEEG,
    window_duration: float = 5,
    overlap: float = 0.9,
    target_event: str | None = None,
    duration: float = 90,
) -> mne.Epochs:
    if target_event and duration:
        initial_eeg_events = MNEEvents(
            *mne.events_from_annotations(eeg), sfreq=eeg.info["sfreq"]
        )

        # Find segment start inside EEG
        target_event_info = initial_eeg_events.event_df[
            initial_eeg_events.event_df.event_name == target_event
        ].iloc[0]

        t_0 = target_event_info.onset
        duration = duration

    else:
        t_0 = 0
        duration = eeg.n_times / eeg.info["sfreq"]

    step_size = window_duration * eeg.info["sfreq"]
    n_windows = int(duration // window_duration // (1 - overlap))

    # Create annotations every window_duration timesteps
    onsets = np.array([i * step_size * (1 - overlap) for i in range(n_windows)])
    onsets += t_0
    durations = np.zeros(n_windows)
    new_ids = np.arange(n_windows)
    new_events_dict = {
        f"{window_duration}": window_duration for window_duration in new_ids
    }
    new_events_array = np.column_stack((onsets, durations, new_ids)).astype(int)
    new_events = MNEEvents(
        np.column_stack((onsets, durations, new_ids)), new_events_dict
    )

    eeg = eeg.copy()
    eeg.set_annotations(new_events.mne_annotations)

    epoched_eeg = mne.Epochs(
        eeg,
        events=new_events_array,
        tmin=0,
        tmax=window_duration,
        reject_by_annotation=False,
        baseline=(None, None),
        event_repeated="drop",
        preload=False,
    )

    return epoched_eeg


class Segmentor(ABC):
    def __init__(self):
        self.session_ids: list[str]
        self.epochs: list[mne.Epochs | None]
        self.dropped_sessions: list[str]
        self.row: int = 0

        # Will be set during segmentation
        self.data_destination = None
        self.data = None

    @abstractmethod
    def _read_and_segment(self, eegs: list[RawEEG]) -> None:
        raise NotImplementedError

    @property
    def total_n_epochs(self) -> int:
        return sum([len(ep.selection) for ep in self.epochs])  # type: ignore

    @property
    def final_data_shape(self) -> tuple[int, ...]:
        sample_epoch = self.epochs[0].copy()
        return (self.total_n_epochs, *sample_epoch.get_data().shape[1:])

    def _init_data(self) -> zarr.core.Array:
        self.data_store = zarr.LMDBStore(self.data_destination)
        lmdb_array = zarr.empty(
            self.final_data_shape,
            chunks=(1, *self.final_data_shape[1:]),
            # order="F",
            store=self.data_store,
            overwrite=True,
            dtype="float32",
        )
        self.data_store.flush()
        return lmdb_array

    def _init_label_dict(self) -> dict:
        sessions = np.empty(self.total_n_epochs, dtype="<U50")
        events = np.empty(self.total_n_epochs, dtype="<U50")

        return {"session": sessions, "event": events}

    def _drop_sessions(self) -> None:
        dropped_sessions_idx = [i for i, v in enumerate(self.epochs) if v == None]
        for i in sorted(dropped_sessions_idx, reverse=True):
            self.dropped_sessions.append(self.session_ids[i])
            del self.session_ids[i]

    def _extract_data_single_epoch(self, i, ep_unloaded) -> None:
        # Avoid loading all data from self.epochs in RAM
        ep = ep_unloaded.copy()
        # Needs to do this first to identify dropped epochs (under the hood)
        ep_data: np.ndarray = ep.get_data().astype("float32")

        # Get event names in correct order
        event_mapping = {v: k for k, v in ep.event_id.items()}
        event_ids = [event_mapping[event] for event in ep.events[:, 2]]

        row_end = len(ep_data) + self.row

        # Insert values in data structures
        self.data[self.row : row_end] = ep_data
        self.data_store.flush()
        self.label_dict["event"][self.row : row_end] = event_ids
        self.label_dict["session"][self.row : row_end] = self.session_ids[i]

        self.row += len(ep_data)
        del ep

    def segment_eeg(self, eegs, destination) -> tuple[zarr.core.Array, pl.DataFrame]:
        """Segment EEG in parallel and extract the DataFrame of labels"""

        self.session_ids = [eeg.get_entities()["session"] for eeg in eegs]

        self.epochs = [self._read_and_segment(eeg) for eeg in eegs]
        print("Epochs segmented")
        self._drop_sessions()

        # Remove epochs which could not be segmented
        self.epochs = [ep for ep in self.epochs if ep is not None]

        self.data_destination = destination
        self.data = self._init_data()
        self.label_dict = self._init_label_dict()

        for i, ep_unloaded in enumerate(self.epochs):
            self._extract_data_single_epoch(i, ep_unloaded)

        print("All data in zarr")

        # Trim excess epochs
        new_shape = (self.row, *self.data.shape[1:])
        self.data.resize(new_shape)
        print("Zarr array trimmed")
        self.data_store.close()

        self.label_dict = {k: v[: self.row] for k, v in self.label_dict.items()}
        print("Label dict completed")
        self.labels = pl.DataFrame(self.label_dict)
        print("Label dataframe created")

        print(f"Data with shape: {self.data.shape}")
        print(f"Labels with shape: {self.labels.shape}")
        return self.data, self.labels


class EventSegmentor(Segmentor):
    def __init__(
        self,
        tmin: float = 0.0,
        tmax: float = 10.0,
        target_events: list[str] | None = None,
        **kwargs,
    ):
        super().__init__(**kwargs)
        self.target_events = target_events
        self.tmin = tmin
        self.tmax = tmax

    def _read_and_segment(self, edf_file) -> mne.Epochs | None:
        eeg = read_edf(edf_file)

        try:
            epoch = segment_eeg(
                eeg, target_events=self.target_events, tmin=self.tmin, tmax=self.tmax
            )
            return epoch
        # Error when not event matches target events
        except ValueError:
            return None


class OverlappingWindowSegmentor(Segmentor):
    def __init__(self, window_duration=2.0, overlap=0.5, **kwargs):
        super().__init__(**kwargs)
        self.window_duration = window_duration
        self.overlap = overlap

    def _read_and_segment(self, edf_file) -> mne.Epochs | None:
        eeg = read_edf(edf_file)

        try:
            epoch = segment_overlapping_windows(
                eeg,
                window_duration=self.window_duration,
                overlap=self.overlap,
            )
            print(f"Segmented {edf_file}")
            return epoch
        # Error when not event matches target events
        except ValueError:
            return None


class RandomSegmentor(Segmentor):
    pass
