#!/usr/bin/env ipython
import pandas as pd
from pathlib import Path
import numpy as np
from bids import BIDSLayout
from bids.layout import parse_file_entities

from epileptology.features.featureextraction import FeatureExtractor
from epileptology import settings

from epileptology.utils.parsers import parse_featureextraction_config
from epileptology.utils.toolkit import calculate_over_pool
import epileptology.preprocessing as pp


from epileptology.utils.parsers import parse_config

config = parse_config("proj_config.yaml")

PROJECT = config["project"]

REDCAP = pd.read_feather(config["data"]["clinical"])
TRAIN_TEST_SPLIT_DATE = config["data"]["train_test_split_date"]
TRAIN_VAL_SPLIT = config["data"]["train_val_split"]

BIDS_ROOT = Path(config["data"]["bids_root"])
DATASET_PATH = Path(config["data"]["dataset_path"])
PREDICTION_PATH = Path(config["data"]["prediction_path"])
MARKERS_PATH = config["data"]["markers"]

FEATURES, FRAMEWORKS = parse_featureextraction_config("markers_config.yaml")

OUTCOME = config["data"]["outcome"]

NUM_WORKERS = 40

PREPROCESSING_KWARGS = {
    "read_edf": {
        "channels": None,
    },
    "filter_eeg": {
        "l_freq": 1,
        "h_freq": 70,
        "notch_filter": 60,
    },
    "segment_eeg": {
        "target_events": settings.EVENTS,
        "tmin": 0,
        "tmax": 30,
    },
    "artifact_correction": {
        "n_interpolates": np.array([1, 5, 9]),
        "n_consensus_percs": 4,
        "cv": 5,
    },
}


def feature_extraction_pipeline(
    path, features, frameworks, segmenting_function, preprocessing_kwargs
):
    try:
        eeg = pp.read_edf(path, **preprocessing_kwargs["read_edf"])
        eeg = pp.filter_eeg(eeg, **preprocessing_kwargs["filter_eeg"])
        eeg_seg = segmenting_function(eeg, **preprocessing_kwargs["segment_eeg"])
        cleaned_eeg = pp.clean_eeg(
            eeg_seg, **preprocessing_kwargs["artifact_correction"]
        )
        extractor = FeatureExtractor(features, frameworks)
        features = extractor.extract_feature(cleaned_eeg)
        features["eeg_id"] = parse_file_entities(path)["session"]

        return features.reset_index(drop=True)

    except (FileNotFoundError, IndexError, ValueError) as e:
        error_log = {"Patient_filename": str(path), "Error": str(e)}
        print(error_log)
        return


def main():
    debug = False

    redcap_data = REDCAP[(REDCAP.exclude_eeg == False)]
    eeg_list = redcap_data.eeg_id.tolist()
    if debug:
        eeg_list = eeg_list[:10]

    bids = BIDSLayout(BIDS_ROOT)
    eeg_files = bids.get(session=eeg_list, extension=".edf", return_type="filename")

    features = calculate_over_pool(
        feature_extraction_pipeline,
        eeg_files,
        num_workers=NUM_WORKERS,
        debug=debug,
        features=FEATURES,
        frameworks=FRAMEWORKS,
        segmenting_function=pp.segment_eeg,
        preprocessing_kwargs=PREPROCESSING_KWARGS,
    )

    df = pd.concat(features)
    df.to_parquet(MARKERS_PATH)


if __name__ == "__main__":
    main()
