"""
Feature extraction and engineering

For testing:
eeg = read_edf("test/test_data/edf/S126565_NE201870291401.edf")
eeg = read_edf("test/test_data/edf/S5472372_NE201870366801.edf")
Next has a lot of events:
eeg = read_edf("test/test_data/edf/S5105748_NE201870689301.edf")
eeg = read_edf("test/test_data/edf/S549451_NE201870431301.edf")

"""
from itertools import product
import numpy as np
import pandas as pd
from sklearn import svm
from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.decomposition import IncrementalPCA
from sklearn.feature_selection import RFECV, SelectFromModel, SelectPercentile
from sklearn.linear_model import LogisticRegression
from sklearn.manifold import LocallyLinearEmbedding
from sklearn.utils._testing import ignore_warnings
from sklearn.exceptions import ConvergenceWarning

from epileptology.utils import eeg_helpers
from warnings import simplefilter

simplefilter(action="ignore", category=FutureWarning)


def stack_df(
    df,
    agg_cols=["eeg_id", "feature", "params", "freqs", "epoch", "region_side"],
    eeg_id_col="eeg_id",
    epoch_id_col="epoch",
    individual_epoch=True,
):
    """Change long df to wide df, with one row per EEG (or one row per epoch
    if individual_epoch is True, by default)."""

    if individual_epoch:
        X_mi = pd.DataFrame(
            df.groupby(agg_cols, sort=False, observed=True).value.median()
        )
        X_stacked = X_mi.unstack(
            [c for c in agg_cols if c not in [eeg_id_col, epoch_id_col]]
        )

    # TODO: Not tested
    else:
        try:
            to_drop = ["side", "region", "region_side", "event"]
            df = df.drop(to_drop, axis=1)
        except KeyError:
            pass
        pivot_cols = df.columns.difference(["value"], sort=False).tolist()
        X_mi = pd.DataFrame(
            df.groupby(pivot_cols, sort=False, observed=True).value.median()
        )
        X_stacked = X_mi.unstack([c for c in pivot_cols if c != "eeg_id"])

    X_stacked = X_stacked.droplevel(None, axis=1)
    X_stacked_cleaned = X_stacked.replace(np.inf, np.nan)
    X_stacked_cleaned = X_stacked_cleaned.dropna(axis=1, how="all")

    return X_stacked_cleaned


def impute(df, imputer, method="fit"):
    pivot_cols = df.columns.difference(
        ["feature", "params", "band", "value"], sort=False
    ).tolist()

    df_w = df.pivot(columns=pivot_cols, values="value")

    if method == "fit":
        imputed = imputer.fit(flatten_index(df_w))
        return imputed

    elif method == "transform":
        imputer_ind = df.set_index(["feature", "params", "band"]).index.unique()
        single_imputer = imputer[imputer_ind].values[0]
        imputed = single_imputer.transform(flatten_index(df_w))

        imputed_df = pd.DataFrame(imputed, index=df_w.index, columns=df_w.columns)
        imputed_df = imputed_df.melt(ignore_index=False)
        imputed_df[["feature", "params", "band"]] = df[["feature", "params", "band"]]

        return imputed_df


def reduce(df, reducer, agg_cols, method="fit"):
    pivot_cols = df.columns.difference(agg_cols + ["value"], sort=False).tolist()

    df_w = df.pivot(columns=pivot_cols, values="value")
    mean = df_w.mean()
    df_norm = df_w - mean

    if method == "fit":
        try:
            reducer_fit = reducer.fit(flatten_index(df_norm))
        except ValueError:
            print(df)
            print(df_norm)
            return 0
        return reducer_fit

    elif method == "transform":
        subset_ind = df.set_index(agg_cols).index.unique()
        single_reducer = reducer[subset_ind].values[0]
        reducer_cols = list(single_reducer.feature_names_in_)
        to_reduce = flatten_index(df_norm).reindex(columns=reducer_cols)
        to_reduce.fillna(0, inplace=True)

        # try:
        arr_reducer = single_reducer.transform(flatten_index(df_norm))
        # except ValueError:
        #     print(df_norm)
        #     print(f"NA: {df_norm.isna().sum().sum()}")
        #     print(f"Inf: {(df_norm == np.inf).sum().sum()}")
        #     print(f"-Inf: {(df_norm == -np.inf).sum().sum()}")
        #     return 0
        col_names = ["dim_{}".format(i) for i in range(arr_reducer.shape[1])]
        reducer_df = pd.DataFrame(arr_reducer, index=df_norm.index, columns=col_names)

        return reducer_df


def flatten_index(df, axis=1):
    df_flat = df.copy()
    if axis in (1, "both"):
        df_flat.columns = df_flat.columns.map("_".join)
    if axis in (0, "both"):
        df_flat.index = df_flat.index.map("_".join)

    return df_flat


class Aggregator(TransformerMixin, BaseEstimator):
    """Aggregate EEG on events and region_side."""

    def __init__(self, agg=False):
        self.agg = agg
        self.agg_cols = ["eeg_id", "feature", "params", "band", "event", "region_side"]

    def fit(self, X, y=None):
        return self

    def transform(self, X):
        if self.agg:
            index = X.index
            X_long = X.melt(ignore_index=False)
            X_long["region_side"] = (
                X_long["channel"].apply(eeg_helpers.get_region_side).astype("category")
            )
            X_long["event"] = (
                X_long["epoch"].apply(eeg_helpers.get_event).astype("category")
            )

            X_g = pd.DataFrame(
                X_long.groupby(self.agg_cols, sort=False, observed=True).value.median()
            )

            X_restacked = stack_df(X_g.reset_index()).reindex(index, level=0)

            return X_restacked

        else:
            return X


class ParamSelector(TransformerMixin, BaseEstimator):
    def __init__(self, i=0, feature=None):
        self.i = i
        self.feature = feature

    def fit(self, X, y=None):
        X_long = X.melt(ignore_index=False)
        features = X_long.feature.unique()
        feat_params = {
            f: list(X_long[X_long["feature"] == f].params.unique()) for f in features
        }
        keys, values = zip(*feat_params.items())
        param_permutations = [dict(zip(keys, v)) for v in product(*values)]
        self.param_permutations = param_permutations

        return self

    def transform(self, X):
        index = X.index
        X_long = X.melt(ignore_index=False)

        param_comb = self.param_permutations[self.i]

        if self.feature:
            query = '(feature == "{0}" & params == "{1}")'.format(
                self.feature, param_comb[self.feature]
            )
        else:
            query_list = [
                '(feature == "{0}" & params == "{1}")'.format(k, v)
                for (k, v) in param_comb.items()
            ]
            query = " | ".join(query_list)

        X_long_select = X_long.query(query)
        X_long_select_stacked = X_long_select.pivot(
            columns=X.columns.names, values="value"
        )
        X_long_select_sorted = X_long_select_stacked.reindex(index)

        return X_long_select_sorted


class HyperspectralReducer(TransformerMixin, BaseEstimator):
    reducers = {
        "pca": IncrementalPCA,
        "lle": LocallyLinearEmbedding,
    }

    def __init__(self, agg_fun="median", perc_n_comp=0.05, n_neighbors=5):
        self.agg_fun = agg_fun
        self.perc_n_comp = perc_n_comp
        self.n_neighbors = n_neighbors
        self.agg_cols = [
            "feature",
            "params",
            # "band",
        ]

    def fit(self, X, y=None):
        if self.agg_fun != "median":
            X_long = X.melt(ignore_index=False)
            n_cols = (
                X_long.groupby(
                    ["eeg_id", "epoch"] + self.agg_cols,
                    dropna=True,
                    observed=True,
                )
                .value.count()
                .min()
            )
            n_rows = X.shape[0]
            n_comp = max(5, int(self.perc_n_comp * n_cols))
            self.n_comp = min(n_comp, n_rows - 1)

            self.reducers_kwargs = {
                "pca": {"n_components": self.n_comp},
                "lle": {
                    "n_neighbors": self.n_neighbors,
                    "n_components": self.n_comp,
                    "eigen_solver": "arpack",
                    "reg": 1e-6,
                },
            }

            agg_fit = X_long.groupby(self.agg_cols, sort=False, observed=True).apply(
                lambda x: reduce(
                    x,
                    self.reducers[self.agg_fun](**self.reducers_kwargs[self.agg_fun]),
                    self.agg_cols,
                    method="fit",
                )
            )
            self.agg_fit = agg_fit

        return self

    def transform(self, X):
        index = X.index
        X_long = X.melt(ignore_index=False)

        if self.agg_fun == "median":
            X_aggregated = X_long.groupby(
                ["eeg_id", "feature", "params", "band"]
            ).value.median()
            X_aggregated = pd.DataFrame(X_aggregated.dropna())

        elif self.agg_fun in self.reducers.keys():
            X_aggregated = X_long.groupby(
                self.agg_cols, sort=False, observed=True
            ).apply(
                lambda x: reduce(x, self.agg_fit, self.agg_cols, method="transform")
            )

        else:
            X_aggregated = X_long

        self.X_aggregated = X_aggregated.reset_index(self.agg_cols)
        X_stacked = self.X_aggregated.pivot(columns=self.agg_cols)
        X_stacked = X_stacked.reorder_levels(
            self.agg_cols + [None], axis=1  # type: ignore
        )
        X_stacked_flat = flatten_index(X_stacked, axis="both")
        index_flat = index.map("_".join)
        X_stacked_flat.reindex(index_flat)

        return X_stacked_flat


class FeatureSelection(TransformerMixin, BaseEstimator):
    """Wrapper for feature selection estimators and skopt."""

    def __init__(self, estimator="selectf", C=1.0, percentile=0.1):
        self.estimator = estimator
        self.C = C
        self.percentile = percentile
        self.estimator_map = {
            "selectf": SelectPercentile(percentile=self.percentile),
            "selectfrommodel_svm": SelectFromModel(
                svm.LinearSVC(penalty="l1", dual=False, C=self.C)
            ),
            "rfecv_lr": RFECV(
                LogisticRegression(
                    penalty="l1", C=self.C, dual=False, solver="saga", max_iter=200
                )
            ),
        }

    @ignore_warnings(category=ConvergenceWarning)
    def fit(self, X, y=None):
        self.mean = X.mean()
        X = X - self.mean

        fs = self.estimator_map[self.estimator]
        fs.fit(X, y)
        self.fs = fs
        return self

    def transform(self, X):
        X = X - self.mean
        feature_selected = self.fs.transform(X)
        return feature_selected
