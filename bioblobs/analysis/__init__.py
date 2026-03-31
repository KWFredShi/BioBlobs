"""Analysis and interpretability utilities for BioBlobs."""

from .interpretability import run_interpretability_analysis, dataset_inter_results
from .blob_viewer import (
    render_blob_html,
    render_blob_summary_html,
    render_blob_view,
    render_interpretability_browser_html,
    render_mcsa_browser_html,
)
from .mcsa_browser import build_mcsa_browser, fetch_mcsa_data
from .clustering_analysis import (
    collect_dataset_clustering_stats,
    plot_clustering_histograms,
    example_dataset_analysis,
)
from .inter_cluster import GlobalClusterAttention, FeatureWiseGateFusion
from .posthoc_blob_interpretability import (
    build_interpretability_browser_bundle,
    build_protein_export,
    export_dataset_interpretability,
    export_single_protein_interpretability,
    infer_num_classes_from_checkpoint,
    load_composed_config,
    load_posthoc_model,
    validate_ec_interpretability_config,
)
from .blob_robustness import (
    BlobMatching,
    hungarian_match_blobs,
    compute_all_pairwise_metrics,
    run_robustness_analysis,
)

__all__ = [
    'run_interpretability_analysis',
    'dataset_inter_results',
    'render_blob_html',
    'render_blob_summary_html',
    'render_blob_view',
    'render_interpretability_browser_html',
    'render_mcsa_browser_html',
    'build_mcsa_browser',
    'fetch_mcsa_data',
    'build_interpretability_browser_bundle',
    'build_protein_export',
    'export_dataset_interpretability',
    'export_single_protein_interpretability',
    'infer_num_classes_from_checkpoint',
    'load_composed_config',
    'load_posthoc_model',
    'validate_ec_interpretability_config',
    'collect_dataset_clustering_stats',
    'plot_clustering_histograms',
    'example_dataset_analysis',
    'GlobalClusterAttention',
    'FeatureWiseGateFusion',
    'BlobMatching',
    'hungarian_match_blobs',
    'compute_all_pairwise_metrics',
    'run_robustness_analysis',
]
