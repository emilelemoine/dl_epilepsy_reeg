#!/usr/bin/env ipython
from pathlib import Path
import datetime

import pandas as pd
from sklearn.metrics import make_scorer, roc_auc_score, precision_score, recall_score
from epileptology.ml.fit_bayesian_opt import (
    fit_bayes_cv,
    prepare_data,
    test_model,
)
from epileptology.utils.parsers import parse_config, parse_bayes_opt
from skopt import dump


config = parse_config("proj_config.yaml")
models = parse_bayes_opt("markers_grid_search.yaml")

REDCAP = pd.read_feather(config["data"]["clinical"])
MARKERS = pd.read_parquet(config["data"]["markers"])
TRAIN_TEST_SPLIT_DATE = config["data"]["train_test_split_date"]
TRAIN_VAL_SPLIT = config["data"]["train_val_split"]

PREDICTION_PATH = Path(config["data"]["prediction_path"])
OUTCOME = config["data"]["outcome"]

SEGMENTS_DURATION = int(30)

if models["run"]["mode"] != "deploy":
    features_data = Path(config["data"]["test_markers"])
else:
    features_data = Path(config["data"]["markers"])


if models["run"]["multiprocess"]:
    n_jobs = models["cv"]["n_jobs"]
else:
    n_jobs = 1


def main():
    MARKERS["freqs"] = MARKERS["freqs"].cat.add_categories("none")
    MARKERS["freqs"] = MARKERS["freqs"].fillna("none")

    REDCAP.set_index("eeg_id",drop=False, inplace = True)
    train_redcap = REDCAP[
        (REDCAP.exclude_eeg == False) & (REDCAP.eeg_start_time < TRAIN_TEST_SPLIT_DATE)
    ]
    test_redcap = REDCAP[
        (REDCAP.exclude_eeg == False) & (REDCAP.eeg_start_time >= TRAIN_TEST_SPLIT_DATE)
    ]
    train_entropy = MARKERS[MARKERS.eeg_id.isin(train_redcap.eeg_id.values)]
    test_entropy = MARKERS[MARKERS.eeg_id.isin(test_redcap.eeg_id.values)]

    roc_auc = make_scorer(roc_auc_score, greater_is_better=True, needs_threshold=True)

    if models["run"]["mode"] != "deploy":
        test = True
        n_iter = models["cv_test_run"]["random_search_n_iter"]
        inner_cv_n_split = models["cv_test_run"]["inner_cv"]
        outer_cv_n_split = models["cv_test_run"]["outer_cv"]

    else:
        test = False
        n_iter = models["cv"]["random_search_n_iter"]
        inner_cv_n_split = models["cv"]["inner_cv"]
        outer_cv_n_split = models["cv"]["outer_cv"]

    prediction_df_list = []

    pipeline_key = "pipelines"
    input_for_cv = prepare_data(
        train_entropy,
        train_redcap,
        OUTCOME,
        models,
        inner_cv_n_split,
        outer_cv_n_split,
        pipeline_key,
        individual_epoch=True,
        shelve_dir="Results/markers",
        test=test,
    )

    print("Outcome: {}".format(OUTCOME))
    for name, param_grid in input_for_cv["param_grids"].items():
        try:
            skip = models["cv"]["skip"][OUTCOME]
        except (KeyError, TypeError):
            skip = []

        if name in skip:
            print("Skipping: {}, {}".format(OUTCOME, name))
            continue

        else:
            print(datetime.datetime.now())
            print("Evaluating model: {}".format(name))
            cv_clf = fit_bayes_cv(
                input_for_cv["X"],
                input_for_cv["y"],
                groups=input_for_cv["eeg_groups"],
                inner_cv=input_for_cv["inner_cv"],
                outer_cv=input_for_cv["outer_cv"],
                n_bayes_iter=n_iter,
                param_grid=param_grid,
                pipeline=input_for_cv["pipeline"],
                scoring=roc_auc,
                n_jobs=n_jobs,
                nested=False,
                name_optim_file=None,
            )
            print(datetime.datetime.now())
            print("Done with model: {}".format(name))

            clf_filename = f"Results/markers/clf_{name}_{OUTCOME}.pkl"
            dump(cv_clf["best_estimator"], clf_filename)

            prediction_df = test_model(
                test_entropy,
                test_redcap,
                OUTCOME,
                cv_clf["best_estimator"],
                cv_clf["imputer"],
                cv_clf["columns"],
                individual_epoch=True,
            )
            prediction_df["clf"] = name
            prediction_df["segment_duration"] = SEGMENTS_DURATION
            try:
                precision = precision_score(
                    prediction_df["y_true"], prediction_df["y_pred_bin"]
                )
                recall = recall_score(
                    prediction_df["y_true"], prediction_df["y_pred_bin"]
                )

                print(f"Prelim test results for {OUTCOME}, {name}:")
                print(f"Precision: {precision}\nRecall: {recall}")
            except ValueError:
                print(f"Could not compute prelim test results for {OUTCOME}, {name}")
            prediction_df_list.append(prediction_df)

    predictions = pd.concat(prediction_df_list, ignore_index=True)
    predictions.to_feather(f"Results/markers/predictions_markers_{SEGMENTS_DURATION}.feather")
    print("Predictions saved to file")


if __name__ == "__main__":
    main()
