from concurrent.futures import ThreadPoolExecutor, as_completed
import gc
import logging
from typing import Callable, Dict

import numpy as np
import pandas as pd
import quantus
import torch
from captum.attr import InputXGradient, Saliency

logger = logging.getLogger(__name__)

_ATTRIBUTORS = {"Saliency": Saliency, "InputXGradient": InputXGradient}


def captum_explain(model, inputs, targets, method="Saliency", **kwargs):
    """Compute Captum attributions with the signature expected by Quantus."""
    x = torch.as_tensor(inputs, dtype=torch.float32).requires_grad_(True)
    t = torch.as_tensor(targets, dtype=torch.long)

    attributor = _ATTRIBUTORS[method](model)
    extra = {"abs": True} if method == "Saliency" else {}

    a = attributor.attribute(x, target=t, **extra)
    return a.detach().cpu().numpy()


class XAIEvaluator:
    """Evaluates gradient-based XAI methods on a discrete, action-masked policy head.

    Unlike the continuous SAC variant, the wrapped model carries per-sample action
    masks. Metrics are therefore run chunk-wise, with a freshly built wrapper per
    chunk, so that mask rows always line up with their observation rows.
    """

    def __init__(
        self,
        model_factory: Callable[[slice], torch.nn.Module],
        features: np.ndarray,
        targets: np.ndarray,
        num_classes: int,
        softmax: bool = False,
        max_workers: int = 1,
        chunk_size: int = 128,
    ):
        self.model_factory = model_factory
        self.features = np.asarray(features, dtype=np.float32)
        self.targets = np.asarray(targets)
        self.num_classes = num_classes
        self.softmax = softmax
        self.max_workers = max_workers
        self.chunk_size = chunk_size
        self.device = "cpu"

        self.results: pd.DataFrame = None
        self.std_results: pd.DataFrame = None

        self.setup_logger()
        self.initialize_xai_methods()
        self.setup_evaluation_metrics()

    def setup_logger(self):
        self.logger = logging.getLogger(self.__class__.__name__)

    def initialize_xai_methods(self):
        self.xai_methods: Dict[str, dict] = {
            "InputXGradient": {},
            "Saliency": {},
        }

    def setup_evaluation_metrics(self):
        self.evaluation_metrics: Dict[str, Callable] = {
            "Average\nSensitivity (Ro)": quantus.AvgSensitivity(),
            "Faithfulness\nEstimate (F)": quantus.FaithfulnessEstimate(
                perturb_baseline="mean"
            ),
        }

    def _chunks(self):
        n = len(self.features)
        for start in range(0, n, self.chunk_size):
            yield slice(start, min(start + self.chunk_size, n))

    def compute_scores(self, method_name, method_kwargs, metric_name, metric_func):
        gc.collect()
        torch.cuda.empty_cache()

        scores = []
        for sl in self._chunks():
            x = self.features[sl]
            y = self.targets[sl]
            model = self.model_factory(sl)

            chunk_scores = metric_func(
                model=model,
                x_batch=x,
                y_batch=y,
                a_batch=None,
                softmax=self.softmax,
                device=self.device,
                explain_func=captum_explain,
                explain_func_kwargs={"method": method_name},
                batch_size=len(x),  # verhindert internes Re-Batching
            )
            scores.extend(np.asarray(chunk_scores, dtype=float).ravel())

        return method_name, metric_name, np.asarray(scores)

    def evaluate(self):
        results = {m: {} for m in self.xai_methods}

        tasks = []
        with ThreadPoolExecutor(max_workers=self.max_workers) as executor:
            for method_name, method_kwargs in self.xai_methods.items():
                for metric_name, metric_func in self.evaluation_metrics.items():
                    logger.info(
                        f"Evaluating {metric_name.replace(chr(10), ' ')} "
                        f"with {method_name}..."
                    )
                    tasks.append(
                        executor.submit(
                            self.compute_scores,
                            method_name,
                            method_kwargs,
                            metric_name,
                            metric_func,
                        )
                    )

            for future in as_completed(tasks):
                method_name, metric_name, scores = future.result()
                results[method_name][metric_name] = scores

        results_agg, std_results_agg = {}, {}
        for method in results:
            results_agg[method], std_results_agg[method] = {}, {}
            for metric, values in results[method].items():
                v = np.asarray(values, dtype=float)
                finite = np.isfinite(v)
                n_bad = int((~finite).sum())
                vf = v[finite]
                clean = metric.replace("\n", " ")

                if n_bad:
                    logger.warning(
                        f"{method} / {clean}: {n_bad}/{len(v)} non-finite scores dropped"
                    )
                if vf.size:
                    logger.info(
                        f"{method} / {clean}: mean={vf.mean():.4f} "
                        f"median={np.median(vf):.4f} "
                        f"p95={np.percentile(vf, 95):.4f} max={vf.max():.4f}"
                    )

                results_agg[method][metric] = np.median(vf) if vf.size else np.nan
                std_results_agg[method][metric] = vf.std() if vf.size else np.nan

        self.results = pd.DataFrame.from_dict(results_agg).T
        self.std_results = pd.DataFrame.from_dict(std_results_agg).T
