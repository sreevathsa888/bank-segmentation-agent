from .eda import run_eda, eda_markdown           # noqa: F401
from .features import build_features, FEATURE_GLOSSARY  # noqa: F401
from .segmentation import segment_customers, SegmentationResult  # noqa: F401
from .explain import explain_segment, explain_customer, surrogate_rules  # noqa: F401
from .recommend import fit_thresholds, recommend_for_customer, recommend_for_segment, retention_actions  # noqa: F401
from .upgrade import upgrade_candidates          # noqa: F401
from .analytics import aggregate, METRIC_ALIASES  # noqa: F401
from .evaluate import evaluate_segmentation      # noqa: F401
from .visualize import make_all_plots            # noqa: F401
