#!/usr/bin/env ipython

from epileptology import preprocessing as pp
from epileptology.features.featureextraction import FeatureExtractor
from epileptology.utils.eeg_helpers import get_eeg_id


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
        features["eeg_id"] = get_eeg_id(path)

        return features

    except FileNotFoundError as e:
        error_log = {"Patient_filename": str(path), "Error": str(e)}
        return
