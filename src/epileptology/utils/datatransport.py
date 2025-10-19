"""
Generate a BIDS-compliant routine EEG dataset from folder of .edf files.
"""

from bids import BIDSLayout
import json
import random
import shutil
from abc import ABC, abstractmethod
from dataclasses import dataclass, asdict
from functools import cached_property, partial
from pathlib import Path
import logging
from rich.progress import MofNCompleteColumn, Progress
from rich.console import Console

import pandas as pd
from epileptology import preprocessing as pp
from epileptology.preprocessing import MNEEvents, RawEEG
from epileptology.utils import eeg_helpers
from mne import events_from_annotations


@dataclass
class BIDSInfo:
    """BIDS compliant JSON sidecar info"""

    SamplingFrequency: float
    RecordingDuration: float  # In seconds
    # TODO: Dynamically assign TaskName and Recording type
    TaskName: str = "Routine|Sleep deprived"
    RecordingType: str = "Routine"
    InstitutionName: str = "CHUM"
    Manufacturer: str = "Nihon-Kohden"
    EEGPlacementScheme: str = "10-20"
    PowerLineFrequency: int = 60
    EEGReference: str = "A1A2"


@dataclass
class EEGfile(ABC):
    """Store information relative to current EEG"""

    orig_filename: Path
    bids_layout: BIDSLayout

    @property
    @abstractmethod
    def ptid(self) -> str:
        """Current ptid, from directory and filename. Origin-specific"""
        raise NotImplementedError

    @property
    @abstractmethod
    def eeg_id(self) -> str:
        """Current eegid, from directory and filename. Origin-specific"""
        raise NotImplementedError

    @abstractmethod
    def write_bids_files(self) -> None:
        """Write important BIDS files"""
        raise NotImplementedError

    @cached_property
    def eeg(self) -> RawEEG:
        """RawEEG object from EDF file"""
        return pp.read_edf(self.orig_filename)

    @cached_property
    def _events(self) -> pd.DataFrame:
        """EEG events dataframe"""
        events = MNEEvents(*events_from_annotations(self.eeg, verbose="ERROR"))
        return events.event_df

    @cached_property
    def _channels(self) -> pd.DataFrame:
        """EEG channel dataframe"""
        return self.eeg.describe(data_frame=True)  # type: ignore

    @property
    def _bids_entities(self) -> dict:
        """Dict of BIDS entities required for a valid BIDS paths"""
        return {"subject": self.ptid, "session": self.eeg_id, "task": "00"}

    @property
    def _dest_edf(self) -> Path:
        """Path to EDF file in BIDS destination"""
        dest_edf = self._build_bids_path(extension=".edf", suffix="eeg")
        return dest_edf

    @property
    def bids_info(self) -> BIDSInfo:
        """Metadata for the dataset (BIDS compliant)"""
        sfreq = self.eeg.info["sfreq"]

        # TODO: dynamically assign values based on the origin dataset
        # Could be implemented by each individual adapters?
        bids_info = BIDSInfo(
            SamplingFrequency=sfreq,
            RecordingDuration=len(self.eeg) / sfreq,
            # RecordingType...
            # InstitutionName...
        )

        return bids_info

    def _build_bids_path(self, **kwargs) -> Path:
        """Build path for BIDS file using pybids function

        Args:
            kwargs: Additional BIDS entries

        Example:
                info_file = self._build_bids_path(suffix="eeg", extension=".json")

        """

        updated_entities = dict(self._bids_entities, **kwargs)

        # If the file is a 'sessions' file, need to provide a specific "path_patterns"
        if "sessions" in updated_entities.values():
            sessions_pattern = "sub-{subject}/sub-{subject}_sessions.tsv"
        else:
            sessions_pattern = None

        path = Path(
            self.bids_layout.build_path(
                updated_entities, path_patterns=sessions_pattern
            )
        )

        if not path.parent.exists():
            path.parent.mkdir(parents=True)

        return path

    def transfer(self) -> None:
        """Copy EEG file from origin to destination using BIDS file formats"""

        shutil.copy(self.orig_filename, self._dest_edf)
        self.write_bids_files()


class CHUMEEGfile(EEGfile):
    def __init__(
        self,
        orig_filename: Path,
        bids_layout: BIDSLayout,
        clinical_info: pd.DataFrame,
    ) -> None:
        """Note: Need to init with functools.partial to make a factory

        Args:
            orig_filename: Path to EDF file in original dataset
            bids_layout: BIDS layout of destination
            clinical_db: Clinical database with one row per EEG, with eeg_id as key and clinical variables
                as col. This will be used to generate a 'sessions' file.
        """
        super().__init__(orig_filename, bids_layout)
        self.clinical_info = clinical_info

    @property
    def ptid(self) -> str:
        return eeg_helpers.extract_ptid(self.orig_filename)

    @property
    def eeg_id(self) -> str:
        return eeg_helpers.get_eeg_id(self.orig_filename)

    def _get_sessions_info(self) -> pd.DataFrame:
        """Retrieve clinical information for the current EEG in clinical_db"""
        sessions: pd.DataFrame = self.clinical_info.loc[
            self.clinical_info.eeg_id == self.eeg_id
        ].reset_index(drop=True)

        # Drop ptid and eeg_id columns, insert "session" column at beginning
        sessions = sessions.drop(["ptid_chum", "eeg_id"], axis=1)
        sessions.insert(0, "session", self.eeg_id)

        return sessions

    def _update_sessions_file(self) -> None:
        """Update the 'sessions' file containing the clinical information"""
        try:
            sessions = self.bids_layout.get_collections(
                subject=self.ptid, level="subject"
            ).to_df()  # type: ignore
            sessions.append = self._get_sessions_info()

        # If no file: bids_layout.get returns empty list with no .to_df()
        except AttributeError:
            sessions = self._get_sessions_info()

        sessions_file = self._build_bids_path(suffix="sessions")
        sessions.to_csv(sessions_file, sep="\t")

    def write_bids_files(self) -> None:
        ######################################
        # BIDS Info file: metadata for the EEG
        ######################################
        info_file = self._build_bids_path(suffix="eeg", extension=".json")

        with open(info_file, "w") as fp:
            json.dump(asdict(self.bids_info), fp)

        ###############
        # Channels file
        ###############
        channels_file = self._build_bids_path(
            datatype="eeg", suffix="channels", extension=".tsv"
        )
        self._channels.to_csv(channels_file, sep="\t")

        #############
        # Events file
        #############
        events_file = self._build_bids_path(
            datatype="eeg", suffix="events", extension=".tsv"
        )
        self._events.to_csv(events_file, sep="\t")

        # Add this EEG to the "sessions" file
        self._update_sessions_file()


class Transporter:
    """Transfers an EEG dataset from origin to a BIDS-compliant destination"""

    def __init__(
        self,
        origin: Path,
        destination: Path,
        eeg_file_factory: type[EEGfile] | partial[EEGfile],
    ):
        """
        Args:
            origin: the root folder of the origin dataset
            destination: the new root folder for the destination dataset. Must contain
                a "dataset_description.json" file before transferring.
            eeg_file_factory: A class to construct the EEG file object
        """
        self.origin = origin
        self.destination = destination
        self.destination.mkdir(exist_ok=True)
        # TODO: could be refactored to avoid using functools.partial
        self.eeg_file_factory = eeg_file_factory

        # Current EEG being processed
        self._eeg: EEGfile

        self.logger = self._init_logger()
        self.console = self._init_console()

    def _init_logger(self):
        logger = logging.getLogger(__name__)

        log_path = Path(self.destination / "logs")
        log_path.mkdir(exist_ok=True)

        file_handler = logging.FileHandler(log_path / "datatransport.log")
        file_handler.setFormatter(
            logging.Formatter("%(levelname)s: %(asctime)s - %(process)s - %(message)s")
        )
        file_handler.setLevel(logging.INFO)
        logger.addHandler(file_handler)
        logger.setLevel(logging.INFO)

        return logger

    def _init_console(self):
        return Console()

    @cached_property
    def _eeg_files(self) -> list[Path]:
        """List of all .edf files in origin"""
        eeg_files = self.origin.rglob("*.edf")
        return list(eeg_files)

    @cached_property
    def _bids_layout(self) -> BIDSLayout:
        return BIDSLayout(self.destination)

    def _transfer_one_eeg(self, eeg_filename) -> None:
        """Iterate over EEGs and transfer"""

        # Create the EEGFile object (with updated bids_layout)
        self._eeg = self.eeg_file_factory(eeg_filename, self._bids_layout)

        # Skip already transferred EEG
        if self._eeg._dest_edf.exists():
            self.console.log(f"Already transferred: {eeg_filename}")
            return

        try:
            self._eeg.eeg  # Ensures that EEG will be transferrable
            self._eeg.transfer()
            del self.__dict__["_bids_layout"]  # BIDSLayout takes up a lot of RAM

        except Exception as e:
            self.console.log(f"Could not transfer {eeg_filename}")
            self.logger.warning(f"Could not transfer {eeg_filename}")

    def transfer(self):
        """Iterate through the list of .edf files in origin and transfer each
        EEG to BIDS-compliant destination"""
        self.console.log(
            f"Transferring {len(self._eeg_files)} from",
            f"{self.origin} to {self.destination}...",
        )

        with Progress(
            *Progress.get_default_columns(),
            MofNCompleteColumn(),
            console=self.console,
            transient=True,
            refresh_per_second=0.2,
        ) as progress:
            task_id = progress.add_task("Transferring...", total=len(self._eeg_files))

            for eeg_file in self._eeg_files:
                self._transfer_one_eeg(eeg_file)
                self.console.log(f"Transferred {eeg_file}")
                self.logger.info(f"Transferred {eeg_file}")
                progress.advance(task_id)

        self.console.log("Transfer complete")

    def update(self):
        """TODO: Update existing BIDS dataset.
        For example: provide only the clinical database and use it to update all
        "sessions" files without needing to transfer all EEGs again."""
        raise NotImplementedError
