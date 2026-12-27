"""Classification de news par SVM (Saigal & Khanna, 2020)."""

from .data import DATASETS, load
from .experiments import ARTICLE, ARTICLE_MODELS, BASELINES, cross_validate, make_models, per_class_report, sweep_param
from .extensions import bootstrap_accuracy_ci, cross_validate_pipelines, grid_search, mcnemar_test, subsample_docs
from .models import LSSVM, LSTWSVM, TWSVM
from .preprocessing import ArticleTfidf, preprocess, preprocess_corpus, preprocess_steps

__all__ = [
    "DATASETS", "load",
    "ARTICLE", "ARTICLE_MODELS", "BASELINES", "cross_validate", "make_models", "per_class_report", "sweep_param",
    "bootstrap_accuracy_ci", "cross_validate_pipelines", "grid_search", "mcnemar_test", "subsample_docs",
    "LSSVM", "LSTWSVM", "TWSVM",
    "ArticleTfidf", "preprocess", "preprocess_corpus", "preprocess_steps",
]
