#!/usr/bin/env ipython
import shelve

import pandas as pd
import warnings

from sklearn import metrics
from sklearn.preprocessing import OneHotEncoder
from epileptology.utils.parsers import pipeline_from_yaml
from skopt import BayesSearchCV, space, dump
from sklearn.model_selection import StratifiedGroupKFold
from sklearn.preprocessing import LabelEncoder
from skopt.plots import plot_objective
import matplotlib.pyplot as plt
from sklearn.experimental import enable_iterative_imputer  # type: ignore
from sklearn.impute import IterativeImputer

from epileptology.ml import feature_engineering as fe


def fit_bayes_cv(
    X,
    y,
    groups,
    inner_cv,
    outer_cv,
    n_bayes_iter,
    param_grid,
    pipeline,
    scoring,
    n_jobs,
    nested=True,
    keep_col_names=False,
    name_optim_file=None,
):
    outer_cv_results = {
        "auc": [],
        "precision": [],
        "recall": [],
        "roc_curve": [],
        "best_train": [],
        "best_val": [],
        "feat_sel": [],
        "feat_imp": [],
        "opt_results": [],
        "best_params": [],
        "best_estimator": [],
        "class_error": [],
        "prediction_df": [],
        "optimizer": [],
    }

    if nested:
        outer_loop = outer_cv.split(X, y, groups)
    else:
        outer_loop = [(0, 0)]

    for i, (train, test) in enumerate(outer_loop):
        if nested:
            X_train = X.iloc[train]
            y_train = [y[i] for i in train]  # type: ignore
            X_test = X.iloc[test]
            y_test = [y[i] for i in test]  # type: ignore
        else:
            X_train = X
            y_train = y
            X_test, y_test = None, None

        try:
            inner_groups = [i for i, _ in X_train.index.values]
        except (ValueError, TypeError):
            inner_groups = [i for i in X_train.index.values]

        # Sklearn cannot handle multiindex
        index_train = X_train.index
        X_train.reset_index(drop=True, inplace=True)
        if nested:
            index_test = X_test.index
            X_test.reset_index(drop=True, inplace=True)

        imp = IterativeImputer(
            sample_posterior=True,
            max_iter=5,
            n_nearest_features=15,
            min_value=0,
            max_value=5,
        )
        with warnings.catch_warnings():
            warnings.simplefilter(action="ignore", category=FutureWarning)
            try:
                X_train_imp = imp.fit_transform(X_train)
                if keep_col_names:
                    X_train_imp = pd.DataFrame(
                        X_train_imp, index=index_train, columns=X_train.columns
                    )
            except ValueError:
                X_train_imp = X_train

        print("Imputation done")

        #   Bayes cv_clf
        cv_clf = BayesSearchCV(
            pipeline,
            param_grid,
            n_iter=n_bayes_iter,
            cv=inner_cv,
            scoring=scoring,
            n_jobs=n_jobs,
            n_points=max(1, int(n_jobs / 3)),
            pre_dispatch=2 * n_jobs,
            return_train_score=True,
        )
        cv_clf.fit(X_train_imp, y_train, groups=inner_groups)

        #   Compare train vs. validation vs. test scores (training curve)
        outer_cv_results["best_train"].append(
            cv_clf.cv_results_["mean_train_score"][cv_clf.best_index_]
        )
        outer_cv_results["best_val"].append(
            cv_clf.cv_results_["mean_test_score"][cv_clf.best_index_]
        )
        if name_optim_file and i == 0:
            _ = plot_objective(cv_clf.optimizer_results_[0])
            plt.savefig(name_optim_file)

        if not nested:
            print("Best train: {}".format(outer_cv_results["best_train"]))
            print("Best val: {}".format(outer_cv_results["best_val"]))

            outer_cv_results["best_estimator"] = cv_clf.best_estimator_
            outer_cv_results["best_params"] = cv_clf.cv_results_["params"][
                cv_clf.best_index_
            ]
            outer_cv_results["imputer"] = imp
            outer_cv_results["columns"] = X_train.columns

            break

        # Performance metrics on test set
        with warnings.catch_warnings():
            warnings.simplefilter(action="ignore", category=FutureWarning)
            X_test_imp = imp.transform(X_test)
        if keep_col_names:
            X_test_imp = pd.DataFrame(
                X_test_imp, index=index_test, columns=X_test.columns
            )

        y_pred = cv_clf.predict(X_test_imp)
        try:  # SVM
            y_pred_decision = cv_clf.decision_function(X_test_imp)
        except AttributeError:  # RF and XGB
            y_pred_decision = cv_clf.predict_proba(X_test_imp)[:, 1]

        inner_cv_performances = {
            "auc": metrics.roc_auc_score(y_test, y_pred_decision),
            "precision": metrics.precision_score(y_test, y_pred),
            "recall": metrics.recall_score(y_test, y_pred),
            "roc_curve": metrics.roc_curve(y_test, y_pred_decision),
        }
        for name, result in inner_cv_performances.items():
            outer_cv_results[name].append(result)

        # Print results for loop
        print("Outer loop {} done".format(i + 1))
        print("AUC: {}".format(outer_cv_results["auc"]))
        print("Precision: {}".format(outer_cv_results["precision"]))
        print("Recall: {}".format(outer_cv_results["recall"]))
        print("Best train: {}".format(outer_cv_results["best_train"]))
        print("Best val: {}".format(outer_cv_results["best_val"]))

        # Dataframe for CI on AUC
        try:
            eeg_index = [i for i, _ in index_test.tolist()]
        except ValueError:
            eeg_index = index_test.tolist()

        prediction_df = pd.DataFrame(
            {
                "eeg_id": eeg_index,
                "y_pred": y_pred_decision,
                "y_true": y_test,
                "cv_fold": i,
            }
        )
        outer_cv_results["prediction_df"].append(prediction_df)

    # get 95% CI on AUC scores
    if nested:
        outer_cv_results["predictions_cv"] = pd.concat(
            outer_cv_results["prediction_df"], ignore_index=True
        )

    return outer_cv_results


def test_model(
    df, labels, label_key, trained_model, imputer, columns, individual_epoch=True
):
    X = fe.stack_df(df, individual_epoch=individual_epoch)
    ps = fe.ParamSelector(i=0)
    X = ps.fit_transform(X)
    X = X[columns]
    with warnings.catch_warnings():
        warnings.simplefilter(action="ignore", category=FutureWarning)
        X_imp = imputer.transform(X)
    index = X.index
    X.reset_index(drop=True, inplace=True)

    # Dataframe for CI on AUC
    try:
        eeg_index = [i for i, _ in index.tolist()]
    except ValueError:
        eeg_index = index.tolist()

    le = LabelEncoder()
    labels = labels[label_key].reindex(index.get_level_values(0)).values
    le.fit(labels)
    y = le.transform(labels)

    # Probabilities for AUC
    try:  # SVM
        y_pred_probs = trained_model.decision_function(X_imp)
    except AttributeError:  # RF and XGB
        y_pred_probs = trained_model.predict_proba(X_imp)[:, 1]
    # Binary for sens/spec
    y_pred_bin = trained_model.predict(X_imp)

    prediction_df = pd.DataFrame(
        {
            "eeg_id": eeg_index,
            "y_pred": y_pred_probs,
            "y_pred_bin": y_pred_bin,
            "y_true": y,
            "outcome": label_key,
        }
    )

    return prediction_df


def prepare_data(
    df,
    labels,
    label_key,
    models,
    inner_cv_n_split,
    outer_cv_n_split,
    pipeline_key,
    agg_cols=["eeg_id", "feature", "params", "freqs", "epoch", "region_side"],
    eeg_id_col="eeg_id",
    epoch_id_col="epoch",
    shelve_dir="Results/Models",
    clinical_features=None,
    interaction_term: str = None,
    single_feature=False,
    hsr=False,
    individual_epoch=True,
    test=True,
):
    if isinstance(clinical_features, list):
        individual_epoch = False
        single_feature = True
        hsr = False
        X = df[clinical_features]
        for col in X.columns:
            if X[col].dtype == object:
                X[col] = X[col].astype("category")
        onehot = OneHotEncoder(sparse=False)
        X = onehot.fit_transform(X)
        X = pd.DataFrame(X, index=df.index)
    else:
        X = fe.stack_df(
            df,
            individual_epoch=individual_epoch,
            agg_cols=agg_cols,
            eeg_id_col=eeg_id_cols,
            epoch_id_col=epoch_id_col,
        )

    # Don't select parameters if entropy and no interaction term
    if (not single_feature) or interaction_term:
        ps = fe.ParamSelector(i=0)
        X = ps.fit_transform(X)

    if interaction_term:
        interaction = labels[interaction_term]
        X_int_vals = X.join(interaction)[interaction_term]
        X_int = (X.to_numpy().T * X_int_vals.to_numpy()).T
        X_int = pd.DataFrame(X_int, columns=X.columns, index=X.index)
        col_int = {col: col + ":" + interaction.name for col in X_int.columns.levels[0]}
        X_int.rename(columns=col_int, level=0, inplace=True)
        X = pd.concat([X, X_int], axis=1)

    le = LabelEncoder()
    labels = labels[label_key].reindex(X.index.get_level_values(0)).values
    le.fit(labels)
    y = le.transform(labels)

    if individual_epoch:
        eeg_groups = [i for i, _ in X.index.values]
    else:
        eeg_groups = [i for i in X.index.values]

    inner_cv = StratifiedGroupKFold(
        n_splits=inner_cv_n_split,
        shuffle=True,
        random_state=310,
    )
    outer_cv = StratifiedGroupKFold(
        n_splits=outer_cv_n_split,
        shuffle=True,
        random_state=310,
    )

    pred_filename_elements = ["cv_dict_{}".format(label_key)]
    if test:
        pred_filename_elements.append("test")
    if single_feature:
        pred_filename_elements.append("feature")
    # HyperSpectralReduction: not implemented
    if hsr:
        pred_filename_elements.append("hsr")
    shelve_filename = "_".join(pred_filename_elements)

    shelve_path = shelve_dir + "/" + shelve_filename

    pipeline, param_grids = pipeline_from_yaml(models, pipeline_key)

    if test:
        param_grids = {"test": param_grids["test"]}
    else:
        try:
            _ = param_grids.pop("test")
        except KeyError:
            pass

    input_for_cv = {
        "X": X,
        "y": y,
        "eeg_groups": eeg_groups,
        "outer_cv": outer_cv,
        "inner_cv": inner_cv,
        "pipeline": pipeline,
        "param_grids": param_grids,
        "shelve_path": shelve_path,
    }
    return input_for_cv


def save_cv_results(shelve_path, label_key, entropy=False, hsr=False, test=True):
    predictions_cv = []

    with shelve.open(shelve_path) as cv_results:
        for name, cv in cv_results.items():
            print(f"Name: {name};\nShelve_path: {shelve_path}\nEntropy: {entropy}")
            if entropy:
                cv["predictions_cv"]["entropy"] = name
            else:
                cv["predictions_cv"]["clf"] = name
            predictions_cv.append(cv["predictions_cv"])

    predictions_cv = pd.concat(predictions_cv, ignore_index=True)
    predictions_cv["outcome"] = label_key

    pred_filename_elements = ["predictions_{}".format(label_key)]
    if test:
        pred_filename_elements.append("test")
    if entropy:
        pred_filename_elements.append("entropy")
    if hsr:
        pred_filename_elements.append("hsr")
    pred_filename = "_".join(pred_filename_elements)

    predictions_cv.to_feather("Results/Models/{}.feather".format(pred_filename))
    print("Predictions saved to file: {}".format(pred_filename))
