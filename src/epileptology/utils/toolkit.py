from pathos.multiprocessing import ProcessPool as Pool

from functools import partial
import os
import pathlib
from pathlib import Path
import shutil

from typing import Any
from collections.abc import Mapping
import pandas as pd


def in_container():
    return "IN_CONTAINER" in os.environ


def map_to_volume(path, data_volume):
    path = str(path).replace("\\", "/")
    path = Path(path)
    data_volume = Path(data_volume)
    rel_path = path.relative_to(path.parents[2])
    return data_volume / rel_path


def calculate_over_pool(
    func, objects, num_workers=None, debug=False, chunksize=10, **func_kwargs
):
    if debug:
        results = [func(file, **func_kwargs) for file in objects]

    else:
        func_part = partial(func, **func_kwargs)
        pool = Pool(num_workers)
        results = pool.map(func_part, objects, chunksize=chunksize)

    return results


def deep_list(mapping: dict[Any, Any]) -> dict[Any, Any]:
    updated_mapping = mapping.copy()
    for k, v in mapping.items():
        if isinstance(v, Mapping):
            updated_mapping[k] = deep_list(updated_mapping[k])
        else:
            updated_mapping[k] = v if isinstance(v, list) else [v]
    return updated_mapping


def save_as_parquet(by_eeg, dest_path, partition_cols=["feature"]):
    dest_path = pathlib.Path(dest_path)
    shutil.rmtree(dest_path, ignore_errors=True)
    dest_path.mkdir(parents=True, exist_ok=True)
    entropy_iter = (i for i in by_eeg)
    for df_eeg in entropy_iter:
        try:
            df_eeg.to_parquet(
                dest_path,
                partition_cols=partition_cols,
                index=False,
            )
        except AttributeError:
            pass
    pass


def convert_to_cat(df: pd.DataFrame, var_to_keep: list = None):
    df_to_convert = df.copy()

    for col in df_to_convert:
        # for col in [
        #     "dwt_level",
        #     "freqs",
        #     "epoch",
        #     "channel",
        #     "feature",
        #     "eeg_id",
        #     "side",
        #     "region",
        #     "region_side",
        #     "band",
        #     "event",
        #     "k",
        #     "m",
        #     "r",
        #     "tau",
        #     "tau_denom",
        #     "n",
        #     "params",
        #     "max_window",
        #     "min_window",
        #     "embed_dim",
        #     "pre_transform",
        #     "wavelet",
        #     "max_level",
        #     "eeg_id",
        # ]:
        if col not in var_to_keep:
            df_to_convert[col] = df_to_convert[col].astype("category")

    return df_to_convert
