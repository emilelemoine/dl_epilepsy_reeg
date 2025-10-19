"""
Functions to evaluate models
"""
from sklearn.metrics import roc_auc_score
import torch
import numpy as np
from abc import ABC, abstractmethod
import polars as pl
from sksurv.metrics import (
    concordance_index_censored,
    cumulative_dynamic_auc,
    integrated_brier_score,
)

from torch.nn.functional import softmax

from epileptology.ml.models.survival import (
    predict_chf,
    predict_hazard,
    predict_risk_score,
    predict_surv,
)
from epileptology.dataloading.EEGSurvDataset import EEGSurvDataset


class Metric(ABC):
    def __init__(self, logging_steps: str | list[str]) -> None:
        if type(logging_steps) is not list:
            logging_steps = [logging_steps]  # type: ignore

        self.logging_steps = logging_steps

    @abstractmethod
    def __str__(self) -> str:
        ...

    @abstractmethod
    def _value(
        self, predictions: torch.Tensor, labels: torch.Tensor, sessions: list | None
    ) -> float:
        ...

    def get_metric_dict(
        self,
        step: str,
        predictions: torch.Tensor,
        labels: torch.Tensor,
        **kwargs,
    ) -> dict[str, float]:
        """Retrieve the value of each metric in a dictionary format,
        with the key reflecting the training step"""

        value = self._value(predictions, labels, **kwargs)
        name = step + "/" + str(self)
        return {name: value}


class MetricStorage:
    """Wrapper for deep learning metrics. This wrapper will be called at several times
    during training and testing, and will log the metrics that registered the
    current step during initialization"""

    def __init__(self, *metrics: Metric) -> None:
        self.metrics = list(metrics)

    def log_metrics(
        self, predictions, labels, current_step, sessions=None, dataset=None
    ) -> dict:
        to_log = {}

        # Check if current step was registered for each metric
        for metric in self.metrics:  # type: ignore
            if current_step in metric.logging_steps:
                to_log.update(
                    metric.get_metric_dict(
                        current_step,
                        predictions,
                        labels,
                        sessions=sessions,
                        dataset=dataset,
                    )
                )

        return to_log


class Accuracy(Metric):
    def __str__(self):
        return "accuracy"

    def _value(self, predictions, labels, **kwargs):
        predictions = predictions.detach().cpu()
        labels = labels.cpu()
        return (predictions.argmax(dim=1) == labels).float().mean().numpy()


class AUROC(Metric):
    def __str__(self):
        return "auroc"

    def _value(self, predictions, labels, **kwargs):
        predictions = predictions.detach().cpu()
        labels = labels.cpu().numpy()
        probabilities = get_probabilites(predictions).numpy()
        auroc = roc_auc_score(labels, probabilities, multi_class="ovo")

        return auroc


class AggAUROC(Metric):
    def __init__(self, *args, agg_fun: str = "mean", **kwargs) -> None:
        super().__init__(*args, **kwargs)
        self.agg_fun = agg_fun

    def __str__(self):
        return "agg_auroc" + "_" + self.agg_fun

    def _value(
        self, predictions, labels, sessions: list | None = None, **kwargs
    ) -> float:
        if sessions is None:
            raise ValueError("Sessions must be provided or Aggregated metrics")
        predictions = predictions.detach().cpu()
        labels = labels.cpu().numpy()

        probabilities = get_probabilites(predictions).numpy()
        agg_df = make_agg_pred_df(
            probabilities,
            labels,
            sessions,
            self.agg_fun,
            prediction_type="prob",
        )

        agg_auroc: float = roc_auc_score(
            np.round(agg_df["labels"]),
            np.array(agg_df["probabilities"]),
            multi_class="ovo",
        )

        return agg_auroc


class SurvAUROC(Metric):
    def __str__(self):
        return "surv_auroc"

    def _value(
        self,
        predictions,
        labels,
        dataset: EEGSurvDataset = None,
        **kwargs,
    ) -> float:
        predictions = predictions.detach().cpu().numpy()
        labels = labels.cpu().numpy()

        prepared_labels = prepare_labels_for_surv(labels)
        prepared_labels_train = prepare_labels_for_surv(dataset.training_labels)

        times = select_auc_surv_times(predictions, prepared_labels)
        chf = predict_chf(predictions).numpy()[:, times]

        _, mean_auc = cumulative_dynamic_auc(
            prepared_labels_train, prepared_labels, chf, times
        )

        return mean_auc


class AggSurvAUROC(Metric):
    def __init__(self, *args, agg_fun: str = "mean", **kwargs) -> None:
        super().__init__(*args, **kwargs)
        self.agg_fun = agg_fun

    def __str__(self):
        return "agg_surv_auroc" + "_" + self.agg_fun

    def _value(
        self,
        predictions,
        labels,
        sessions: list = None,
        dataset: EEGSurvDataset = None,
        **kwargs,
    ) -> float:
        if sessions is None:
            raise ValueError("Sessions must be provided for Aggregated metrics")

        predictions = predictions.detach().cpu().numpy()
        labels = labels.cpu().numpy()

        chf = predict_chf(predictions).numpy()
        agg_df = make_agg_pred_df(
            chf,
            labels,
            sessions,
            agg_fun=self.agg_fun,
            prediction_type="surv",
        )

        prepared_labels = prepare_labels_from_agg(agg_df)
        prepared_labels_train = prepare_labels_for_surv(dataset.training_labels)

        times = select_auc_surv_times(predictions, prepared_labels)
        chf = prepare_hazards_from_agg(agg_df)[:, times]

        _, mean_auc = cumulative_dynamic_auc(
            prepared_labels_train, prepared_labels, chf, times
        )

        return mean_auc


class IntegratedBrierScore(Metric):
    def __str__(self):
        return "ibs"

    def _value(
        self,
        predictions,
        labels,
        dataset: EEGSurvDataset = None,
        **kwargs,
    ) -> float:
        predictions = predictions.detach().cpu()
        labels = labels.cpu().numpy()

        prepared_labels = prepare_labels_for_surv(labels)
        prepared_labels_train = prepare_labels_for_surv(dataset.training_labels)

        times = select_auc_surv_times(predictions, prepared_labels)
        surv = predict_surv(predictions).numpy()[:, times]

        ibs = integrated_brier_score(
            prepared_labels_train, prepared_labels, surv, times
        )

        return ibs


class AggIntegratedBrierScore(Metric):
    def __init__(self, *args, agg_fun: str = "mean", **kwargs) -> None:
        super().__init__(*args, **kwargs)
        self.agg_fun = agg_fun

    def __str__(self):
        return "agg_ibs" + "_" + self.agg_fun

    def _value(
        self,
        predictions,
        labels,
        sessions: list = None,
        dataset: EEGSurvDataset = None,
        **kwargs,
    ) -> float:
        if sessions is None:
            raise ValueError("Sessions must be provided for Aggregated metrics")

        predictions = predictions.detach().cpu().numpy()
        labels = labels.cpu().numpy()

        surv = predict_surv(predictions).numpy()
        agg_df = make_agg_pred_df(
            surv,
            labels,
            sessions,
            agg_fun=self.agg_fun,
            prediction_type="surv",
        )

        prepared_labels = prepare_labels_from_agg(agg_df)
        prepared_labels_train = prepare_labels_for_surv(dataset.training_labels)

        times = select_auc_surv_times(predictions, prepared_labels)
        surv = prepare_hazards_from_agg(agg_df)[:, times]

        ibs = integrated_brier_score(
            prepared_labels_train, prepared_labels, surv, times
        )

        return ibs


class Cindex(Metric):
    def __str__(self):
        return "c"

    def _value(
        self,
        predictions,
        labels,
        **kwargs,
    ) -> float:
        predictions = predictions.detach().cpu()
        labels = labels.cpu().numpy()

        event_indicator = np.array(labels[:, 1], dtype=bool)
        event_times = labels[:, 0]

        estimated_risk_score = predict_risk_score(predictions).numpy()

        c_index, _, _, _, _ = concordance_index_censored(
            event_indicator, event_times, estimated_risk_score
        )

        return c_index


class AggCindex(Metric):
    def __init__(self, *args, agg_fun: str = "mean", **kwargs) -> None:
        super().__init__(*args, **kwargs)
        self.agg_fun = agg_fun

    def __str__(self):
        return "agg_c" + "_" + self.agg_fun

    def _value(
        self,
        predictions,
        labels,
        sessions: list = None,
        **kwargs,
    ) -> float:
        if sessions is None:
            raise ValueError("Sessions must be provided for Aggregated metrics")

        predictions = predictions.detach().cpu().numpy()
        labels = labels.cpu().numpy()

        risk_score = predict_risk_score(predictions).numpy()
        agg_df = make_agg_pred_df(
            risk_score,
            labels,
            sessions,
            agg_fun=self.agg_fun,
            prediction_type="surv",
        )

        estimated_risk_scores = prepare_hazards_from_agg(agg_df)

        agg_c_index, _, _, _, _ = concordance_index_censored(
            agg_df["events"].round().cast(pl.Boolean).to_numpy(),
            agg_df["times"].to_numpy(),
            estimated_risk_scores.squeeze(),
        )

        return agg_c_index


def get_probabilites(predictions) -> torch.Tensor:
    """Transforms raw logits into probabilities"""
    if type(predictions) is not torch.Tensor:
        predictions = torch.tensor(predictions)
    probabilities = softmax(predictions, dim=1)[:, 1]
    return probabilities


def make_agg_pred_df(
    predictions: np.ndarray,
    labels: np.ndarray,
    sessions,
    agg_fun="median",
    prediction_type="prob",
) -> pl.DataFrame:
    """Aggregate predictions and labels.

    Args:
        predictions: Array with predictions. If classification, shoudl contain
            probabilities for the true class. If survival analysis, should contain
            hazards of event at each time with shape (n_samples, n_times)
    """
    match prediction_type:
        case "prob":
            data_dict = {
                "session": sessions,
                "probabilities": predictions,
                "labels": labels,
            }

        case "surv":
            data_dict = {
                "session": sessions,
                "events": labels[:, 1],
                "times": labels[:, 0],
            }
        case _:
            raise ValueError("Wrong prediction type.")

    df = pl.from_dict(data_dict)
    df.with_columns(pl.col("session").cast(pl.Categorical))

    if prediction_type == "surv":
        hazards_df = pl.from_numpy(predictions)
        df = pl.concat([df, hazards_df], how="horizontal")

    agg_df = getattr(df.group_by("session"), agg_fun)()

    return agg_df


def prepare_labels_for_surv(labels):
    """Reformat labels from torch Tensor to strucutred array for
    scikit-survival functions"""
    discrete_times = labels[:, 0]
    events = np.array(labels[:, 1], dtype=bool)

    label_list = list(zip(events, discrete_times))
    dt = [("events", "?"), ("times", "i4")]
    return np.array(label_list, dt)


def select_auc_surv_times(predictions, labels):
    """Select an interval where there exists data in the testing
    set."""
    min_time = labels["times"].min()
    max_time = labels["times"].max()
    n_predicted_times = predictions.shape[1]
    times = [t for t in range(0, n_predicted_times) if min_time <= t < max_time]
    return times


def prepare_labels_from_agg(agg_df):
    times = agg_df["times"]
    events = agg_df["events"].round().cast(pl.Boolean)

    torch_labels = torch.tensor(np.stack((times.to_numpy(), events.to_numpy())).T)
    labels = prepare_labels_for_surv(torch_labels)
    return labels


def prepare_hazards_from_agg(agg_df):
    return agg_df.drop("session", "events", "times").to_numpy()
