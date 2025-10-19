#!/usr/bin/env ipython
import yaml
from pathlib import Path
from abc import ABC
from typing import Callable, Any, Protocol, Type
from dataclasses import dataclass
from epileptology.utils import toolkit
import numpy as np
from importlib import import_module
from sklearn.pipeline import Pipeline
from epileptology.ml import feature_engineering as fe
from skopt import space

import scipy.stats as stats
import lightgbm as lgb
import yaml
from sklearn import svm
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import SGDClassifier
from sklearn.preprocessing import StandardScaler

# from epileptology.ml.fit_bayesian_opt import Model


@dataclass
class ExtractionParams(ABC):
    """Holds function and parameters necessary for feature
    pre-extraction and feature extraction."""

    name: str
    function: Callable
    params: dict


class TransformFunction(Protocol):
    def __call__(
        self, eeg: np.ndarray, *args, **kwargs
    ) -> tuple[dict, np.ndarray] | np.ndarray:
        ...


class FeatureFunction(Protocol):
    def __call__(self, eeg: np.ndarray, *args, **kwargs) -> float | dict[str, float]:
        ...


@dataclass
class PreGridParams(ExtractionParams):
    def __post_init__(self):
        if self.params is None:
            self.params_for_grid = {}
        else:
            self.params_for_grid: dict[str, list[Any]] = toolkit.deep_list(self.params)


@dataclass
class TransformParams(ExtractionParams):
    function: TransformFunction
    params: dict[str, str | float]


@dataclass
class FeatureParams(ExtractionParams):
    function: FeatureFunction
    params: dict[str, str | float]


class PrettySafeLoader(yaml.SafeLoader):
    def construct_python_tuple(self, node):
        return tuple(self.construct_sequence(node))

    # Need to work on model.py before turing this on
    # def construct_model(self, node):
    #     return Model(**self.construct_mapping(node))


###########################################
# Bayesian optimization grid search configs
def update_nested(in_dict, instance):
    for k, v in in_dict.items():
        if isinstance(v, instance):
            in_dict[k] = v.get_model()
        elif isinstance(v, list):
            in_dict[k] = [
                val.get_model() if isinstance(val, instance) else val for val in v
            ]

    return in_dict


def pipeline_from_yaml(models, key):
    models_copy = models.copy()
    pipelines = models_copy[key]
    pipeline = Pipeline(
        [
            ("agg", "passthrough"),
            ("hsr", "passthrough"),
            ("fs", fe.FeatureSelection()),  # Scaling is included in FS
            ("clf", "passthrough"),
        ]
    )
    updated_params = {k: update_nested(p, Model) for k, p in pipelines.items()}

    return pipeline, updated_params


class Model:
    def __init__(self, key, args):
        self.key = key
        self.args = args
        self.model_map = {
            "real": space.Real,
            "int": space.Integer,
            "loguniform": stats.loguniform,
            "stdscaler": StandardScaler,
            "hsr": fe.HyperspectralReducer,
            "svm": svm.SVC,
            "enet": SGDClassifier,
            "lgb": lgb.LGBMClassifier,
            "rf": RandomForestClassifier,
        }

    def get_model(self):
        return self.model_map[self.key](**self.args)


def model_constructor(loader: yaml.SafeLoader, node: yaml.nodes.MappingNode) -> Model:
    return Model(**loader.construct_mapping(node))


def parse_bayes_opt(models_file):
    """Read a YAML models file."""

    f = Path(models_file)

    with open(f, "r") as stream:
        try:
            models = yaml.load(stream, Loader=get_loader())
        except yaml.YAMLError as exc:
            print(exc)
            return dict()
    return models


def get_loader():
    """Add constructors to PyYAML loader."""
    loader = PrettySafeLoader
    # loader.add_constructor("!Model", PrettySafeLoader.construct_model)
    loader.add_constructor(
        "tag:yaml.org,2002:python/tuple", PrettySafeLoader.construct_python_tuple
    )
    loader.add_constructor("!Model", model_constructor)
    return loader


# Used this getter in eeg_entropy_class
# def get_loader():
#     """Add constructors to PyYAML loader."""
#     loader = yaml.SafeLoader
#     loader.add_constructor("!Model", model_constructor)
#     return loader


def parse_config(config_file):
    """Read a YAML config file."""

    f = Path(config_file)

    with open(f, "r") as stream:
        try:
            config = yaml.load(stream, Loader=get_loader())
        except yaml.YAMLError as exc:
            print(exc)
            return dict()

    return config


def load_feature_extraction_func(dotpath: str | None) -> Callable:
    """load function in module.  function is right-most segment (shorturl.at/mMV47)"""
    if dotpath is None:
        return None
    else:
        module_, func = dotpath.rsplit(".", maxsplit=1)
        m = import_module("epileptology.features." + module_)
        return getattr(m, func)


def parse_featureextraction_config(config_file):
    conf = parse_config(config_file)

    features = conf["features"]
    frameworks = conf["frameworks"]
    # Two outer dicts: Features and Frameworks
    for outer_dict in (features, frameworks):
        for framework, method_list in outer_dict.items():
            # Each dict contains a list of methods for extraction
            for i, extraction_params in enumerate(method_list):
                extraction_params["function"] = load_feature_extraction_func(
                    extraction_params["function"]
                )
                method_list[i] = PreGridParams(**extraction_params)

    return features, frameworks
