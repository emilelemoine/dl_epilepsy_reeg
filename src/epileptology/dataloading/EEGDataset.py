"""
Custom Dataset and dataloader for EEG dataset constructed from a BIDS-compliant
dataset.
"""
import warnings
from sklearn.preprocessing import LabelEncoder, OneHotEncoder, OrdinalEncoder
from sklearn.impute import SimpleImputer
import torch
import torch.utils.data
from pathlib import Path
import pandas as pd
import polars as pl
import polars.selectors as cs
import zarr
from typing import Callable
from bids import BIDSLayout
from functools import cached_property

from epileptology import preprocessing as pp


class EEGDataset(torch.utils.data.Dataset):
    """Base class for rouinte EEG datasets

    The object can load from a BIDS dataset into a more efficient
    on disk data format.
    Labels are read from the ..._sessions.tsv file (via pybids .get_collections()
    function).
    EEG events are read directly from the .edf file.

    Relies on a Segmentor strategy that must implement a segment_over_pool() method.
    """

    def __init__(
        self,
        root_dir: Path | str,
        label: str,
        name: str,
        eeg_ids: list[str] | None = None,
        segmentor: pp.Segmentor | None = None,
        clinical_db: pd.DataFrame | None = None,
        clinical_keys: list[str] | None = None,
        load_from: Path | None = None,
        overwrite: bool = False,
        overwrite_labels: bool = False,
        transforms: Callable | None = None,
        transform_target: Callable | None = None,
        encoder: OneHotEncoder | None = None,
    ) -> None:
        """Instantiate EEG dataset object.

        Args:
            root_dir: Path containing the numpy arrays and parquet labels / Cache directory
            label: Variable name to predict
            eeg_ids: EEG to consider for this dataset
            segmentor: A Segmentor object with a segment_over_pool method
            name
            load_from: root directory of an origin dataset in BIDS format
            overwrite: Reconstruct the data files in root_dir from scratch.
            transforms: Preprocessing steps.
            target_transform: Preprocessing on the label.
        """

        self.root_dir = Path(root_dir)
        self.name = name
        self.data_destination = self._dataset_dir / "data.mdb"
        self.labels_destination = self._dataset_dir / "labels.parquet"

        if eeg_ids is None:
            self.eeg_ids = self.tabular_data["session"].to_list()
        else:
            self.eeg_ids = eeg_ids

        self.dropped_eegs: set[str]
        self.additional_eegs: set[str]
        self.final_eegs: set[str]

        self.label = label
        if clinical_keys is None:
            self.clinical_keys = []
        else:
            self.clinical_keys = clinical_keys
        self.encoder = encoder
        self.n_clinical_features: int
        self.clinical_features_encoded_names: list[str]

        self.overwrite = overwrite
        if clinical_db is None:
            self.overwrite = False
        self.clinical_db = clinical_db  # type: ignore

        self.transforms = transforms
        self.transform_target = transform_target

        if not self._dataset_exists or self.overwrite:
            print("Creating dataset")
            self.bids = BIDSLayout(load_from)
            self.segmentor = segmentor
            self._create_dataset()

        if overwrite_labels == True:
            self._overwrite_labels()

        self.check_final_session_set()
        self.init_clinical_features()

    def init_logger(self):
        raise NotImplementedError

    def check_final_session_set(self):
        self.final_eegs = set(self.tabular_data["session"].to_list())
        self.dropped_eegs = set(self.eeg_ids) - self.final_eegs
        self.additional_eegs = self.final_eegs - set(self.eeg_ids)
        if set(self.eeg_ids) != self.final_eegs:
            warnings.warn(
                "EEG provided do not match final EEGs in dataset."
                f" Missing {len(self.dropped_eegs)} and contain additional {len(self.additional_eegs)}"
            )

    # TODO: clean up to make more modular
    def _overwrite_labels(self):
        if "session" not in self.clinical_db.columns:
            self.clinical_db["session"] = self.clinical_db["eeg_id"]

        self.clinical_db = pl.from_pandas(self.clinical_db).drop(self.label)  # type: ignore

        # Ensure both df have same datatype for session
        self.clinical_db: pl.DataFrame = self.clinical_db.with_columns(
            pl.col("session").cast(pl.Utf8)
        )
        self.tabular_data_cast: pl.DataFrame = self.tabular_data.with_columns(
            pl.col("session").cast(pl.Utf8)
        )

        new_tabular_data = (
            self.tabular_data_cast.join(self.clinical_db, on="session", how="left")
            .lazy()
            .select(
                self.clinical_keys + [self.label, "session"]
            )  # "event" is supposed to be there also
        ).collect()

        new_tabular_data.write_parquet(self.labels_destination)

        # Reset tabular_data, as it is a cached property
        self.__dict__.pop("tabular_data", None)

    @cached_property
    def tabular_data(self) -> pl.DataFrame:
        """Read label file and store it in object"""
        return pl.read_parquet(self.labels_destination)

    @cached_property
    def labels(self) -> torch.Tensor:
        labels = self.tabular_data[self.label]
        return torch.tensor(labels)

    @property
    def label_names(self) -> list[str]:
        return [self.label]

    def init_clinical_features(self) -> None:
        if len(self.clinical_keys) > 0:
            _ = self.clinical_features
        pass

    def _encode_non_numeric_features(self, features) -> torch.Tensor:
        if self.encoder is None:
            self.encoder = OneHotEncoder(sparse_output=False)
            self.encoder.fit(features)
        encoded_features = self.encoder.transform(features)

        return torch.Tensor(encoded_features)

    @cached_property
    def clinical_features(self) -> torch.Tensor:
        # Select subset of clinical columns
        clinical = self.tabular_data.select(*self.clinical_keys)

        numeric_clinical = clinical.select(cs.numeric())
        non_numeric_clinical = clinical.select(~cs.numeric())

        # Impute missing values
        numeric_clinical = numeric_clinical.fill_nan(None).fill_null(strategy="mean")
        non_numeric_clinical = non_numeric_clinical.fill_null(strategy="max")

        if not non_numeric_clinical.is_empty():
            non_numeric_tensor = self._encode_non_numeric_features(non_numeric_clinical)
            non_numeric_names = self.encoder.get_feature_names_out().tolist()
        else:
            non_numeric_tensor = torch.empty((len(clinical), 0))
            non_numeric_names = []

        numeric_tensor = torch.Tensor(numeric_clinical.to_numpy())
        clinical_tensor = torch.cat([numeric_tensor, non_numeric_tensor], 1)

        numeric_names = numeric_clinical.columns
        self.clinical_features_encoded_names = numeric_names + non_numeric_names
        self.n_clinical_features = len(self.clinical_features_encoded_names)

        return clinical_tensor

    @cached_property
    def data(self) -> zarr.core.Array:
        """Read .npy file as a mmemap (changes are not reflected on the disk files)"""
        store = zarr.LMDBStore(self.data_destination)
        return zarr.open(store, mode="r")

    @property
    def _dataset_exists(self) -> bool:
        """Check if dataset already exists and contains labels and data files"""
        return self.data_destination.exists() & self.labels_destination.exists()

    @property
    def _dataset_dir(self):
        """Directory of dataset (inside root dir)"""
        dataset_path = Path(self.root_dir / self.name)
        dataset_path.mkdir(exist_ok=True)
        return dataset_path

    def _write_labels(self, segment_labels: pl.DataFrame) -> None:
        # TODO: put in method
        df = (
            segment_labels.join(self.clinical_db, on="session", how="inner")
            .lazy()
            .select(
                self.clinical_keys + [self.label, "session"]
            )  # "event" is supposed to be there also
            .with_columns(labels_int=pl.col(self.label).rank("dense") - 1)
            .rename({self.label: "class", "labels_int": self.label})
            .collect()
        )

        # write to file
        df.write_parquet(self.labels_destination)

    def _create_dataset(self) -> None:
        """Create the dataset on disk."""
        # log creating dataset

        eegs = self.bids.get(session=self.eeg_ids, extension="edf")

        print("Segmenting EEGs")
        _, segment_labels = self.segmentor.segment_eeg(eegs, self.data_destination)
        print("Done segmenting")
        print("Wrote data to file")

        # Get clinical db
        if self.clinical_db is None:
            self.clinical_db: pd.DataFrame = self.bids.get_collections(
                session=self.eeg_ids, level="subject", merge=True
            ).to_df()
        else:
            if "session" not in self.clinical_db.columns:
                self.clinical_db["session"] = self.clinical_db["eeg_id"]

        self.clinical_db = pl.from_pandas(self.clinical_db)  # type: ignore

        self._write_labels(segment_labels)

    def __len__(self) -> int:
        """Get len of dataset."""
        return len(self.data)

    def __getitem__(
        self, idx: int
    ) -> tuple[torch.Tensor | tuple[torch.Tensor, ...], torch.Tensor, int]:
        """Retrieve single observation with its label."""

        eeg = torch.from_numpy(self.data[idx])
        label = self.labels[idx]

        if self.transforms:
            processed_eeg = self.transforms(eeg)
        else:
            processed_eeg = eeg

        if self.clinical_keys:
            clinical = self.clinical_features[idx]
            input = (processed_eeg, clinical)
        else:
            input = processed_eeg

        return input, label, idx


class CHUMEEGDataset(EEGDataset):
    """CHUM EEG Dataset for pytorch"""


class TUHEEGDataset(EEGDataset):
    """CHUM EEG Dataset for pytorch"""
