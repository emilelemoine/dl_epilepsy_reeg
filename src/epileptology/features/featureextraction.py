#!/usr/bin/env ipython
"""
Feature extraction for EEG.

The user provides a set of Frameworks (time-frequency decomposition, connectivity,
bispectrum). Each framework has its own set of hyperparameters and leads to a certain
representation, from which features can be extracted.

For example, a connectivity matrix can be constructed via different methods. After obtaining
the matrix, a specific set of features can be computed from it (path length, mean degree, etc.)

For each Framework, the user must define a function that takes as input the EEG as a numpy
ndarray and returns the transformed EEG. The structure of the transform EEG is either a dict of
numpy ndarray or a numpy ndarray.
The user must also define a class that inherits from PreExtractionTransform. This is the interface
between the general FeaturExtraction pipeline and the user-defined transform. This class implements
one function:
1. `transform`: this takes as input the eeg array and returns a dict of arrays or an array. The features
will be calculated along the last dimension of the transformed array.
Dictionaries are useful is the dimensions differ between frequency bands (e.g.: Discrete wavelet transforms).
2. also, if the transform function returns a dict, the "key" class attribute is required to
specify the meaning of the dict key (e.g.: freq_band, wvt_level)


All parameters are described in a YAML file:

# features.yaml

features:
  tf_decomposition:
    - name: sampen
      function: univariate.sample_entropy
      params:
        m: [2, 3, 4]
        r: [0.25, 0.5]
    - name: corr_dim
      function: univariate.corr_dim
      params:
        embed_dim: 3
  simple:
    - name: peak_alpha
      function: univariate.peak_alpha
      params:
  connectivity:
    - name: average_shortest_path_length
      function: connectivity.average_shortest_path_length
      params:

frameworks:
  tf_decomposition:
    - name: wpd
      function: timefrequency.wpd_eeg
      params:
        wavelet: [sym5, db1]
        max_level: 4
    - name: dwt
      function: timefrequency.dwt_eeg
      params:
        wavelet: sym5
        max_level: 6
  connectivity:
    - name: pli
      function: connectivity.spectral_connectivity
      params:
        freqs:
          - !!python/tuple [8, 13]
          - !!python/tuple [13, 25]
        method: pli
        wavelet: cmor1.5-1.0
"""

from dataclasses import dataclass
from functools import cached_property
from itertools import product
from typing import Any, Protocol, Type, TypeVar, Generic

import numpy as np
import pandas as pd
from epileptology.utils import eeg_helpers, toolkit
from epileptology.utils.parsers import (
    ExtractionParams,
    TransformParams,
    PreGridParams,
    FeatureParams,
    FeatureFunction,
)
from mne import Epochs

from collections.abc import Mapping, Callable, Iterable
from abc import ABC, abstractmethod

T = TypeVar("T")


class PreExtractionTransform(ABC, Generic[T]):
    """Defines a pre-extraction transform

    These transforms take as input an EEG in the form of a numpy array with
    shape (channel, epoch, timepoints)
    """

    # For transforms that return a dict: meaning of the dict key (will be
    # stored in the final feature dataframe)
    key: str

    def __init__(self, transform: TransformParams) -> None:
        """See the definition for TransformParams. These are parsed from a
        YAML config file specifying the pre-extraction transform name, function,
        and parameters"""
        self._name = transform.name
        self._function = (
            transform.function
        )  # Must conform to TransformFunction protocol
        self._params = transform.params

    def complete_df(self, df: pd.DataFrame) -> pd.DataFrame:
        """Complete the dataframe with informations from _params.params"""
        df["pre_transform"] = self._name
        for k, v in self._params.items():
            df[k] = v
        return df

    @abstractmethod
    def transform(self, eeg: Epochs) -> T:
        """Apply pre-extraction transformation to EEG"""

    @abstractmethod
    def extract_feature(
        self,
        transformed_eeg: T,
        feature_function: FeatureFunction,
        **feature_params,
    ) -> pd.DataFrame:
        """Apply feature extraction function to transformed EEG"""


############
# User-defined pre-extraction transforms
###########


class TFDecompositionTransform(PreExtractionTransform):
    """Pre-extraction transform with DWT or WPD"""

    key = "freqs"
    events: list[str]
    ch_names: list[str]

    def transform(self, eeg: Epochs) -> dict[str, np.ndarray]:
        eeg_coeff, _ = self._function(eeg.get_data(), **self._params)
        self.events = eeg_helpers.get_event_list(eeg)
        self.ch_names = eeg.ch_names
        return eeg_coeff

    def extract_feature(
        self,
        transformed_eeg: dict[str, np.ndarray],
        feature_function,
        **feature_params,
    ) -> pd.DataFrame:
        """Extract features for transforms that return a dictionary"""

        features_at_each_level = []

        # Each key is a level, each value is an eeg as a numpy array
        for level, eeg in transformed_eeg.items():
            features = self._extract_for_single_level(
                eeg, feature_function, **feature_params
            )
            features[self.key] = f"{level[0]:.1f}:{level[1]:.1f}"
            features_at_each_level.append(features)

        df = pd.concat(features_at_each_level)
        return df

    def _extract_for_single_level(
        self, eeg, feature_function, **feature_params
    ) -> pd.DataFrame:
        values = np.apply_along_axis(
            feature_function, -1, eeg, **feature_params  # type: ignore
        ).flatten()
        df = pd.DataFrame(dict(value=values.tolist()))
        # Add events and ch_names to the dataframe as index
        index = pd.MultiIndex.from_product(
            [self.events, self.ch_names], names=["epoch", "channel"]
        )
        df.index = index
        df = df.reset_index()
        return df


class SimpleTransform(PreExtractionTransform):
    key = "freqs"
    events: list[str]
    ch_names: list[str]

    def transform(self, eeg: Epochs) -> dict[str, np.ndarray]:
        eeg_data = eeg.get_data()
        self.events = eeg_helpers.get_event_list(eeg)
        self.ch_names = eeg.ch_names
        return eeg_data

    def extract_feature(
        self,
        transformed_eeg: np.ndarray,
        feature_function,
        **feature_params,
    ) -> pd.DataFrame:
        """Extract features for transforms that return a dictionary"""

        values = np.apply_along_axis(
            feature_function, -1, transformed_eeg, **feature_params  # type: ignore
        ).flatten()

        index = pd.MultiIndex.from_product(
            [self.events, self.ch_names], names=["epoch", "channel"]
        )

        # If function returns dict (e.g.: band power)
        if any(isinstance(x, dict) for x in values):
            df = pd.DataFrame(values.tolist())
            df.index = index
            df = df.reset_index().melt(id_vars=index.names, var_name=self.key)
            df[self.key] = df[self.key].apply(lambda row: f"{row[0]:.1f}:{row[1]:.1f}")
        # If function returns single value
        else:
            df = pd.DataFrame(dict(value=values.tolist()))
            df.index = index
            df = df.reset_index()

        return df


class FeatureExtractor:
    """Define and execute feature extraction pipelines for EEG data"""

    # ################################################
    # Add pretransform methods here; these classes need to
    # be defined above (dervied from the PreExtractionTransform ABC)

    _pre_transform_dict: dict[str, Type[PreExtractionTransform]] = {
        "tf_decomposition": TFDecompositionTransform,
        "simple": SimpleTransform,
    }

    def __init__(
        self,
        features: Mapping[str, list[PreGridParams]],
        frameworks: Mapping[str, list[PreGridParams]],
    ):
        # Feature extraction params for each feature
        self._features = features
        self._required_transforms = list(features.keys())
        self._frameworks = frameworks

        # List of param names to construct final df
        self._param_names = []

        self._eeg: Epochs
        self._transformed_eeg: np.ndarray

        # Initial params with multiple values per params
        self._curr_features: list[PreGridParams]
        self._curr_framework: list[PreGridParams]

        # Params with single value, ready for function
        self._curr_feature: FeatureParams
        self._curr_transform_params: TransformParams

        # Final list of extracted features
        self._extracted_features: list[pd.DataFrame] = []

    @cached_property
    def _eeg_array(self):
        return self._eeg.get_data()

    @property
    def _feature_param_grid(self) -> list[FeatureParams]:
        return self._make_param_grid(self._curr_features)

    @property
    def _transform_grid(self) -> list[TransformParams]:
        """Make a list of all kwargs given a dict of possible values for kwargs"""
        return self._make_param_grid(self._curr_framework)

    def _make_param_grid(self, params: list[PreGridParams]) -> list[ExtractionParams]:
        """Make a list of all kwargs given a dict of possible values for kwargs"""
        grid = []
        for element in params:
            single_param_grid = [
                dict(zip(element.params_for_grid.keys(), a))
                for a in product(*element.params_for_grid.values())
            ]
            for configuration in single_param_grid:
                grid.append(
                    ExtractionParams(
                        name=element.name,
                        function=element.function,
                        params=configuration,
                    )
                )
        return grid

    def _extract_for_single_transform(self, eeg: np.ndarray) -> pd.DataFrame:
        """Extract all features from a single, transformed eeg array"""

        features = []

        # Feature param grid is based on curr_features (for a single framework)
        for self._curr_feature in self._feature_param_grid:
            func = self._curr_feature.function
            params = self._curr_feature.params
            name = self._curr_feature.name

            self._param_names.extend(params.keys())

            ##########################################
            # Extract feature from pre-transformed EEG
            ##########################################
            df = self._curr_transform.extract_feature(eeg, func, **params)

            # Add the parameters to the dataframe
            df["feature"] = name
            if name != "band_power":
                for k, v in params.items():
                    df[k] = v
            features.append(df)

        return pd.concat(features, ignore_index=True)

    def _concat_params(self, param_names: pd.Series):
        params = [str(p) for p in param_names.values]

        return "_".join(params)

    def _clean_features_df(self, feature_df):
        feature_df["region_side"] = feature_df["channel"].apply(
            eeg_helpers.get_region_side
        )
        param_cols = set(self._param_names)
        param_cols.remove("band_ranges")
        feature_df["params"] = feature_df[list(param_cols)].apply(
            self._concat_params, axis=1
        )
        self._param_names = list(param_cols)
        feature_df = toolkit.convert_to_cat(feature_df, var_to_keep=["value"])

        return feature_df

    def extract_feature(self, eeg: Epochs) -> pd.DataFrame:
        """Extract all features from one EEG"""

        self._eeg = eeg

        # _curr_framework is a list[InitialParams]
        for framework_name, self._curr_framework in self._frameworks.items():
            # transform grid is a list of Extraction params based on curr_framework
            for self._curr_transform_params in self._transform_grid:
                ################################
                # Construct a pre-extraction transform pipeline
                ################################
                self._curr_transform = self._pre_transform_dict[framework_name](
                    self._curr_transform_params
                )
                self._param_names.extend(self._curr_transform._params.keys())

                ################################
                # Apply pre-extraction transform
                ################################
                self._transformed_eeg = self._curr_transform.transform(eeg)

                ################################
                # Extract all features for this transform
                ################################
                self._curr_features = self._features[framework_name]
                features = self._extract_for_single_transform(self._transformed_eeg)

                ################################
                # Add hyperparameters to dataframe
                ################################
                self._transformed_df = self._curr_transform.complete_df(features)

                ################################
                # Append to list of dataframes
                ################################
                self._extracted_features.append(self._transformed_df)

        final_features = pd.concat(self._extracted_features, ignore_index=True)
        final_features_cleaned = self._clean_features_df(final_features)
        return final_features_cleaned
