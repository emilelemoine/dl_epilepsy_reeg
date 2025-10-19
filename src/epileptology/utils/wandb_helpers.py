#!/usr/bin/env ipython
"""
Integration with wandb library
"""
import wandb
import pandas as pd


def fetch_wandb_summary(entity: str, project: str, queries: dict) -> pd.DataFrame:
    """Retrieve dataframe with summary statistics for an experiment
    Args:
        entity: Name of hosting account
        project: Name of project
        queries: MongoDB style query for runs
    """

    api = wandb.Api()
    runs = api.runs(f"{entity}/{project}", queries)

    run_list = []
    for run in runs:
        # .summary contains the output keys/values for metrics like accuracy.
        #  We call ._json_dict to omit large files
        summary_df = pd.DataFrame(
            {
                k: [v]
                for k, v in run.summary._json_dict.items()
                if not (k.startswith("_") or k.startswith("gradients"))
            }
        )

        # .config contains the hyperparameters.
        #  We remove special values that start with _.
        config_df = pd.DataFrame(
            {
                k: [v]
                for k, v in run.config.items()
                if not (k.startswith("_") or k.startswith("gradients"))
            }
        )

        run_df = pd.concat([config_df, summary_df], axis=1)
        run_df["name"] = run.name
        run_df["id"] = run.id
        run_df["tags"] = ";".join(run.tags)
        run_list.append(run_df)

    runs_df = pd.concat(run_list)
    #
    # Remove columns that contain dicts
    runs_df = dict_to_cols(runs_df)

    return runs_df.reset_index(drop=True)


def dict_to_cols(df):
    # Expand a column containing a dict to multiple columns
    is_dict = df.transform(lambda x: x.apply(type).eq(dict)).all()
    col_names = list(df.columns)
    new_df = df
    for col in col_names:
        if is_dict[col]:
            col_dicts = list(new_df[col])
            col_index = new_df.columns.get_loc(col)
            dict_df = pd.DataFrame(col_dicts)
            df_before = new_df.iloc[:, :col_index]
            df_after = new_df.iloc[:, col_index + 1 :]
            to_concat = [
                i.reset_index(drop=True)
                for i in [df_before, dict_df, df_after]
                if not i.empty
            ]

            new_df = pd.concat(to_concat, axis=1)

    return new_df


def plot_wandb_runs(
    runs_df: pd.DataFrame, metric: str, hyperparameters: list[str], col_comp: str = None
):
    id_vars = filter(None, ["name", metric, col_comp])
    long_runs = pd.melt(
        runs_df,
        id_vars=id_vars,
        var_name="hyperparameter",
        value_vars=hyperparameters,
    )

    g = sns.FacetGrid(
        data=long_runs,
        col=col_comp,
        row="hyperparameter",
        sharex=False,
        margin_titles=True,
    )

    g.map(sns.scatterplot, "value", "test/accuracy")
    g.tight_layout()
    return g


# From IFT6135
def wandb_training_curves(
    entity: str,
    project: str,
    curve_keys: list[str],
    queries: dict = None,
):
    api = wandb.Api()
    runs = api.runs(f"{entity}/{project}", queries)

    runs_list = []
    for run in runs:
        history = run.history(keys=curve_keys)
        history_long = pd.melt(history, id_vars="_step")

        for key, item in run.config.items():
            history_long[key] = item

        runs_list.append(history_long)

    df = pd.concat(runs_list)

    df["Metric"] = np.where(
        df["variable"].str.startswith("train"), "Train loss", "Valid accuracy"
    )

    conditions = [
        df["dim"].eq(2048) & df["MLP_mode"].isna() & df["stop_gradient"].eq(True),
        df["dim"].eq(2048) & df["MLP_mode"].isna() & df["stop_gradient"].eq(False),
        df["dim"].eq(2048)
        & df["MLP_mode"].eq("no_pred_mlp")
        & df["stop_gradient"].eq(True),
        df["dim"].eq(4096) & df["MLP_mode"].isna() & df["stop_gradient"].eq(True),
    ]
    choices = ["Base", "No stop-grad", "No predictor", "Dim = 4096"]

    df["Training"] = np.select(conditions, choices, default=0)

    g = None
    # g = sns.relplot(
    #     data=df,
    #     x="_step",
    #     y="value",
    #     hue="Training",
    #     col="Metric",
    #     kind="line",
    #     height=3,
    #     facet_kws={"sharey": False, "sharex": True},
    # )
    # g.set_xlabels("Epoch")

    # g.tight_layout()

    return g
