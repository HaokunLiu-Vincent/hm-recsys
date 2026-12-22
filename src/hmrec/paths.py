"""Every file path in the project comes from here (AGENTS.md §5).

All paths are derived from three roots in configs/base.yaml:
`paths.data_root`, `paths.artifacts_root`, `paths.results_root`.
Relative roots are resolved against the repository root, so the result does not
depend on the current working directory.

Usage:
    paths = get_paths()                      # reads configs/base.yaml
    paths.transactions_csv                   # data/raw/transactions_train.csv
    paths.candidates_file("D1", "pop")       # artifacts/candidates/D1/pop.parquet

The layout follows docs/v1/proposal.md §14 and §14.2.
"""

import re
from collections.abc import Mapping
from dataclasses import dataclass, replace
from datetime import date
from pathlib import Path

from hmrec.config import BaseConfig, load_base_config

# src/hmrec/paths.py -> parents[0] = src/hmrec, parents[1] = src, parents[2] = repo root.
PROJECT_ROOT = Path(__file__).resolve().parents[2]
CONFIGS_DIR = PROJECT_ROOT / "configs"
BASE_CONFIG_FILE = CONFIGS_DIR / "base.yaml"
# The channel whose candidates calibration item E reads from another tree than R1-R5, and
# the tree of a calibration run that holds its channels (see EndToEndInputPaths).
R6_CHANNEL_NAME = "r6_twotower"
CALIBRATION_MAIN_TREE = "main"

# The step folders of a week in the state of the weekly pipeline (StateLayout, M12).
INGEST_DIR = "ingest"
QUERIES_DIR = "queries"
RECALL_DIR_PREFIX = "recall_"
FEATURES_DIR = "features"
FEATURES_SHARED_DIR = "features_shared"
SHARDS_DIR = "shards"
SHARD_TOP_DIR = "top"
DATASET_DIR = "ranker_dataset"
MODEL_DIR = "ranker_model"
SCORES_DIR = "scores"
EVALUATION_DIR = "evaluation"
SAMPLE_DIR = "sample"
TWOTOWER_DIR = "twotower"
STAGING_DIR = ".staging"
FAILED_DIR = ".failed"
# The files of a prediction set (predictions/{anchor}/, written by step O5) and the folder
# of its serving form inside it (hmrec.serving_set, M14).
PREDICTION_FILE = "top.parquet"
PREDICTION_MANIFEST_FILE = "manifest.json"
SERVING_DIR = "serving"
R1_CHANNEL_NAME = "r1_popularity"
R5_CHANNEL_NAME = "r5_wals"

# Where a tick of the weekly pipeline reads its inputs and keeps its state when they do
# not lie inside the repository (M13: two folders of a mounted bucket). Code names no
# bucket: the two folders come from the environment of the process (TickRootPaths).
PIPELINE_INPUTS_ROOT_VARIABLE = "HMREC_PIPELINE_INPUTS_ROOT"
PIPELINE_STATE_ROOT_VARIABLE = "HMREC_PIPELINE_STATE_ROOT"
# The state of a calibration tick lies NEXT TO the state, in a folder with this suffix.
CALIBRATION_STATE_SUFFIX = "-calibration"
# The folder of the pipeline's result tables inside a state that is not in the repository.
STATE_TABLES_DIR = "results"
# The folder of the records of one v2 milestone under results/ (docs/proposal.md §7).
V2_MILESTONE_RECORDS = re.compile(r"v2_s[0-9]+_m[0-9]+")


def resolve_root(root: str, project_root: Path) -> Path:
    """Turn a root folder from base.yaml into an absolute path.

    Args:
        root: Folder name from the config; absolute or relative.
        project_root: Folder that relative roots are resolved against.

    Returns:
        The absolute path. A relative `root` is joined to `project_root`.
    """
    root_path = Path(root).expanduser()
    if root_path.is_absolute():
        return root_path
    return project_root / root_path


# Inputs that v2 adds to the bucket, built on this machine (v2-s2-m0): artifacts/v2_inputs/<key>.
V2_LOCAL_INPUTS_DIR = "v2_inputs"
ARTICLE_DEPARTMENTS_KEY = "v2_article_departments/article_departments.parquet"


@dataclass(frozen=True)
class ProjectPaths:
    """All project paths, derived from the three roots.

    Attributes:
        project_root: Repository root (holds configs/, src/, docs/).
        data_root: Folder with raw/ and processed/.
        artifacts_root: Folder for regenerable outputs.
        results_root: Folder for committed summary tables.
    """

    project_root: Path
    data_root: Path
    artifacts_root: Path
    results_root: Path

    # ------------------------------------------------------------ configs

    @property
    def configs_dir(self) -> Path:
        """configs/."""
        return self.project_root / "configs"

    @property
    def base_config_file(self) -> Path:
        """configs/base.yaml."""
        return self.configs_dir / "base.yaml"

    @property
    def fold_manifest_file(self) -> Path:
        """configs/fold_manifest.yaml."""
        return self.configs_dir / "fold_manifest.yaml"

    @property
    def selection_rule_file(self) -> Path:
        """configs/selection_rule.yaml."""
        return self.configs_dir / "selection_rule.yaml"

    @property
    def d_phase_grid_file(self) -> Path:
        """configs/hpo/d_phase.yaml: the D-phase experiments (proposal §5)."""
        return self.configs_dir / "hpo" / "d_phase.yaml"

    @property
    def preprocess_config_file(self) -> Path:
        """configs/preprocess.yaml."""
        return self.configs_dir / "preprocess.yaml"

    @property
    def catalog_config_file(self) -> Path:
        """configs/catalog.yaml."""
        return self.configs_dir / "catalog.yaml"

    @property
    def queries_config_file(self) -> Path:
        """configs/queries.yaml."""
        return self.configs_dir / "queries.yaml"

    @property
    def union_check_config_file(self) -> Path:
        """configs/m4_union_check.yaml."""
        return self.configs_dir / "m4_union_check.yaml"

    @property
    def features_config_file(self) -> Path:
        """configs/features.yaml: the 56 wide-table features and their dtypes (proposal §8)."""
        return self.configs_dir / "features.yaml"

    @property
    def ranker_config_file(self) -> Path:
        """configs/ranker.yaml: the Ranker's fixed parameters and tuned defaults (proposal §9)."""
        return self.configs_dir / "ranker.yaml"

    @property
    def v_phase_grid_file(self) -> Path:
        """configs/hpo/v_phase.yaml: the V-phase steps of the Ranker and their priority order."""
        return self.configs_dir / "hpo" / "v_phase.yaml"

    @property
    def m8_config_file(self) -> Path:
        """configs/m8_final.yaml: target folds, rehearsal fold and acceptance criteria of M8."""
        return self.configs_dir / "m8_final.yaml"

    @property
    def m8_diagnostics_config_file(self) -> Path:
        """configs/m8_diagnostics.yaml: what the descriptive diagnostics after M8 describe."""
        return self.configs_dir / "m8_diagnostics.yaml"

    @property
    def m6_config_file(self) -> Path:
        """configs/m6_candidates.yaml: monitoring and stop settings of M6 candidate generation."""
        return self.configs_dir / "m6_candidates.yaml"

    def recall_config_file(self, channel_file_stem: str) -> Path:
        """configs/recall/{channel_file_stem}.yaml, e.g. "r1_popularity"."""
        return self.configs_dir / "recall" / f"{channel_file_stem}.yaml"

    @property
    def locks_dir(self) -> Path:
        """configs/locks/ (append-only)."""
        return self.configs_dir / "locks"

    @property
    def channels_lock_file(self) -> Path:
        """configs/locks/channels.lock.yaml: the locked configs of R1-R5 (M5)."""
        return self.locks_dir / "channels.lock.yaml"

    @property
    def twotower_lock_file(self) -> Path:
        """configs/locks/twotower.lock.yaml: the locked config and model files of R6 (M5)."""
        return self.locks_dir / "twotower.lock.yaml"

    @property
    def features_lock_file(self) -> Path:
        """configs/locks/features.lock.yaml: the locked Ranker features (M6, proposal §8.7)."""
        return self.locks_dir / "features.lock.yaml"

    @property
    def ranker_lock_file(self) -> Path:
        """configs/locks/ranker.lock.yaml: the final Ranker configuration (M7, proposal §9.6)."""
        return self.locks_dir / "ranker.lock.yaml"

    # ------------------------------------------------------------ raw data

    @property
    def raw_dir(self) -> Path:
        """data/raw/: the original Kaggle CSV files."""
        return self.data_root / "raw"

    @property
    def transactions_csv(self) -> Path:
        """data/raw/transactions_train.csv."""
        return self.raw_dir / "transactions_train.csv"

    @property
    def customers_csv(self) -> Path:
        """data/raw/customers.csv."""
        return self.raw_dir / "customers.csv"

    @property
    def articles_csv(self) -> Path:
        """data/raw/articles.csv."""
        return self.raw_dir / "articles.csv"

    @property
    def sample_submission_csv(self) -> Path:
        """data/raw/sample_submission.csv."""
        return self.raw_dir / "sample_submission.csv"

    # ------------------------------------------------------------ processed data

    @property
    def processed_dir(self) -> Path:
        """data/processed/: M0 Parquet outputs and the precomputed embeddings."""
        return self.data_root / "processed"

    @property
    def image_features_dir(self) -> Path:
        """data/processed/image_features/ (read-only, CLIP ViT-B/32)."""
        return self.processed_dir / "image_features"

    @property
    def image_embeddings_file(self) -> Path:
        """float32 array [n_images, 512]; row i matches embedding_row = i."""
        return self.image_features_dir / "image_embeddings.npy"

    @property
    def image_article_ids_file(self) -> Path:
        """Parquet: embedding_row (int64) -> article_id (10-char string)."""
        return self.image_features_dir / "image_article_ids.parquet"

    @property
    def text_features_dir(self) -> Path:
        """data/processed/text_features/ (read-only, all-MiniLM-L6-v2)."""
        return self.processed_dir / "text_features"

    @property
    def text_embeddings_file(self) -> Path:
        """float32 array [n_articles, 384]; row i matches embedding_row = i."""
        return self.text_features_dir / "text_embeddings.npy"

    @property
    def text_article_ids_file(self) -> Path:
        """Parquet: embedding_row (int64) -> article_id (10-char string)."""
        return self.text_features_dir / "text_article_ids.parquet"

    # ------------------------------------------------------------ M0 outputs (data/processed/)

    @property
    def customer_id_map_file(self) -> Path:
        """Parquet: customer_idx (int32) <-> customer_id (64-char string)."""
        return self.processed_dir / "customer_id_map.parquet"

    @property
    def article_id_map_file(self) -> Path:
        """Parquet: article_idx (int32) <-> article_id (10-char string)."""
        return self.processed_dir / "article_id_map.parquet"

    @property
    def transactions_file(self) -> Path:
        """Parquet: one row per purchase line, sorted by (t_dat_day, customer_idx)."""
        return self.processed_dir / "transactions.parquet"

    @property
    def customers_file(self) -> Path:
        """Parquet: one row per customer, keyed by customer_idx."""
        return self.processed_dir / "customers.parquet"

    @property
    def articles_file(self) -> Path:
        """Parquet: one row per article, keyed by article_idx."""
        return self.processed_dir / "articles.parquet"

    @property
    def processed_embeddings_dir(self) -> Path:
        """data/processed/embeddings/: embeddings re-ordered by article_idx."""
        return self.processed_dir / "embeddings"

    @property
    def image_embeddings_by_idx_file(self) -> Path:
        """float32 array [n_articles, 512]; row i is article_idx i (zeros when missing)."""
        return self.processed_embeddings_dir / "image_by_article_idx.npy"

    @property
    def image_embedding_mask_file(self) -> Path:
        """Bool array [n_articles]; True where article_idx i has an image vector."""
        return self.processed_embeddings_dir / "image_mask.npy"

    @property
    def text_embeddings_by_idx_file(self) -> Path:
        """float32 array [n_articles, 384]; row i is article_idx i (zeros when missing)."""
        return self.processed_embeddings_dir / "text_by_article_idx.npy"

    @property
    def text_embedding_mask_file(self) -> Path:
        """Bool array [n_articles]; True where article_idx i has a text vector."""
        return self.processed_embeddings_dir / "text_mask.npy"

    @property
    def processed_metadata_file(self) -> Path:
        """JSON: day_zero, age buckets and config hash used to build data/processed/."""
        return self.processed_dir / "metadata.json"

    # ------------------------------------------------------------ artifacts (proposal §14.2)

    def queries_file(self, fold: str) -> Path:
        """artifacts/queries/{fold}.parquet."""
        return self.artifacts_root / "queries" / f"{fold}.parquet"

    def labels_file(self, fold: str) -> Path:
        """artifacts/labels/{fold}.parquet. Read only by eval/ and ranker/sampling.py."""
        return self.artifacts_root / "labels" / f"{fold}.parquet"

    def candidates_dir(self, fold: str) -> Path:
        """artifacts/candidates/{fold}/."""
        return self.artifacts_root / "candidates" / fold

    def candidates_file(self, fold: str, channel: str) -> Path:
        """artifacts/candidates/{fold}/{channel}.parquet."""
        return self.candidates_dir(fold) / f"{channel}.parquet"

    def r1_bucket_scores_file(self, fold: str) -> Path:
        """artifacts/candidates/{fold}/r1_bucket_scores.parquet: R1's full S(g, i) table.

        One row per (age_bucket, article_idx), not cut to Top-100 and not limited to
        A(a); read by features/ for pop_bucket_score (proposal §8.3). It is NOT a
        channel's candidate file.
        """
        return self.candidates_dir(fold) / "r1_bucket_scores.parquet"

    def wals_vectors_dir(self, fold: str) -> Path:
        """artifacts/models/wals/{fold}/: R5 vectors of the fold (hmrec.vectors files)."""
        return self.model_dir("wals", fold)

    def twotower_vectors_dir(self, fold: str) -> Path:
        """artifacts/models/twotower/vectors/{fold}/: R6 vectors of the fold (hmrec.vectors files).

        Computed with the model that PREDICTED the fold, i.e. before the fold's fine-tune.
        """
        return self.artifacts_root / "models" / "twotower" / "vectors" / fold

    def twotower_locked_chain_checkpoint_file(self, fold: str) -> Path:
        """artifacts/models/twotower/chain_locked/{fold}.pt: chain model after the fold's fine-tune.

        The F / V / T continuation of the training chain (proposal §6.6). The model
        of fold k predicts fold k + 1; its sha256 is in results/m6_twotower_chain.csv.
        """
        return self.artifacts_root / "models" / "twotower" / "chain_locked" / f"{fold}.pt"

    def features_dir(self, fold: str) -> Path:
        """artifacts/features/{fold}/ (holds part-*.parquet)."""
        return self.artifacts_root / "features" / fold

    def features_part_file(self, fold: str, part: int) -> Path:
        """artifacts/features/{fold}/part-{part:05d}.parquet: the wide table of one query chunk."""
        return self.features_dir(fold) / f"part-{part:05d}.parquet"

    def features_metadata_file(self, fold: str) -> Path:
        """artifacts/features/{fold}/features.json: written LAST; it marks a finished fold."""
        return self.features_dir(fold) / "features.json"

    @property
    def category_codes_file(self) -> Path:
        """artifacts/features/category_codes.json: the category code table shared by all folds."""
        return self.artifacts_root / "features" / "category_codes.json"

    def lgb_dataset_dir(self, run_id: str) -> Path:
        """artifacts/lgb_datasets/{run_id}/."""
        return self.artifacts_root / "lgb_datasets" / run_id

    def model_dir(self, model_name: str, fold: str) -> Path:
        """artifacts/models/{model_name}/{fold}/, model_name in {wals, twotower, ranker}."""
        return self.artifacts_root / "models" / model_name / fold

    def predictions_file(self, run_id: str, fold: str) -> Path:
        """artifacts/predictions/{run_id}/{fold}.parquet."""
        return self.artifacts_root / "predictions" / run_id / f"{fold}.parquet"

    # ------------------------------------------------------------ ranker (M7, M8)

    def ranker_sample_file(self, experiment: str, fold: str, ratio: int) -> Path:
        """artifacts/ranker/samples/{experiment}/{fold}/r{ratio}.parquet: sampled training rows.

        experiment is "full" or "minus_r6"; ratio is the negatives per positive.
        """
        return self.artifacts_root / "ranker" / "samples" / experiment / fold / f"r{ratio}.parquet"

    def ranker_sample_record_file(self, experiment: str, fold: str, ratio: int) -> Path:
        """The record next to a sample file (r{ratio}.json): written LAST, marks it finished."""
        return self.ranker_sample_file(experiment, fold, ratio).with_suffix(".json")

    def ranker_dataset_dir(self, experiment: str, target_fold: str, ratio: int) -> Path:
        """artifacts/lgb_datasets/{experiment}/{target_fold}_r{ratio}/: the binary Dataset.

        The Dataset holds the 4 training weeks of the model that predicts target_fold.
        """
        return self.lgb_dataset_dir(experiment) / f"{target_fold}_r{ratio}"

    def final_dataset_dir(self, area: str, experiment: str, target_fold: str, ratio: int) -> Path:
        """artifacts/lgb_datasets/{area}/{experiment}/{target_fold}_r{ratio}/: an M8 Dataset.

        area is "t_phase" or "m8_rehearsal". The area keeps M8's Datasets apart from
        the V phase's (ranker_dataset_dir): the rehearsal builds its own Dataset of
        the rehearsal fold instead of loading the one M7 built.
        """
        return self.lgb_dataset_dir(area) / experiment / f"{target_fold}_r{ratio}"

    def ranker_model_file(self, area: str, experiment: str, config_id: str, fold: str) -> Path:
        """artifacts/models/ranker/{area}/{experiment}/{config_id}/{fold}/model.txt.

        area is "v_phase", "speed_test", "t_phase" or "m8_rehearsal"; fold is the fold
        the model predicts.
        """
        return self.model_dir("ranker", area) / experiment / config_id / fold / "model.txt"

    def ranker_predictions_file(
        self, area: str, experiment: str, config_id: str, fold: str
    ) -> Path:
        """artifacts/predictions/{area}/{experiment}/{config_id}/{fold}.parquet: Top-K rows."""
        return self.predictions_file(f"{area}/{experiment}/{config_id}", fold)

    def ranker_per_query_file(self, area: str, experiment: str, config_id: str, fold: str) -> Path:
        """artifacts/predictions/.../{fold}_per_query.parquet: every query's metric values."""
        predictions = self.ranker_predictions_file(area, experiment, config_id, fold)
        return predictions.with_name(f"{fold}_per_query.parquet")

    def run_dir(self, run_id: str) -> Path:
        """artifacts/runs/{run_id}/: config snapshot, logs, metrics."""
        return self.artifacts_root / "runs" / run_id

    def twotower_data_dir(self, window_name: str) -> Path:
        """artifacts/twotower/data/{window_name}/: Two-Tower training arrays, e.g. "base"."""
        return self.artifacts_root / "twotower" / "data" / window_name

    def m4_candidates_file(self, fold: str, channel: str, trial_id: str) -> Path:
        """artifacts/m4/candidates/{fold}/{channel}_{trial_id}.parquet (M4 union check)."""
        return self.artifacts_root / "m4" / "candidates" / fold / f"{channel}_{trial_id}.parquet"

    def lock_check_candidates_file(self, fold: str, channel: str, run_name: str = "") -> Path:
        """artifacts/m5/lock_check/{fold}/{channel}.parquet: candidates of the M5 lock check.

        Kept apart from artifacts/candidates/ on purpose: these files only prove
        that the lock files reproduce the recorded D-phase scores. No later step
        reads them.

        A REPEATED check (e.g. a regression check after a refactor) passes a
        `run_name` and writes to artifacts/m5/lock_check_{run_name}/{fold}/..., so
        the files of the first check are never touched.
        """
        folder = "lock_check" if run_name == "" else f"lock_check_{run_name}"
        return self.artifacts_root / "m5" / folder / fold / f"{channel}.parquet"

    def twotower_checkpoint_file(self, epoch: int) -> Path:
        """artifacts/models/twotower/base/epoch_{epoch}.pt: base model after `epoch` epochs."""
        return self.model_dir("twotower", "base") / f"epoch_{epoch}.pt"

    def twotower_chain_checkpoint_file(self, trial_id: str, fold: str) -> Path:
        """artifacts/models/twotower/chain/{trial_id}/{fold}.pt: model after fine-tuning on fold."""
        return self.artifacts_root / "models" / "twotower" / "chain" / trial_id / f"{fold}.pt"

    def hpo_trial_dir(self, phase: str, channel: str, trial_id: str) -> Path:
        """artifacts/hpo/{phase}/{channel}/{trial_id}/: per-trial side files (pool flags)."""
        return self.artifacts_root / "hpo" / phase / channel / trial_id

    @property
    def union_precheck_dir(self) -> Path:
        """artifacts/hpo/D/union_precheck/: R1-R5 union pre-check (kept apart from M4)."""
        return self.artifacts_root / "hpo" / "D" / "union_precheck"

    def union_precheck_candidates_file(self, fold: str, channel: str, trial_id: str) -> Path:
        """artifacts/hpo/D/union_precheck/{fold}/{channel}_{trial_id}.parquet."""
        return self.union_precheck_dir / fold / f"{channel}_{trial_id}.parquet"

    # ------------------------------------------------------------ results (committed)

    @property
    def d_phase_results_file(self) -> Path:
        """results/d_phase.csv."""
        return self.results_root / "d_phase.csv"

    def d_phase_steps_file(self, channel: str) -> Path:
        """results/d_phase_steps/{channel}.csv: every step's candidates and decision."""
        return self.results_root / "d_phase_steps" / f"{channel}.csv"

    @property
    def union_precheck_results_file(self) -> Path:
        """results/d_phase_union_precheck.csv: union recall table of the R1-R5 pre-check."""
        return self.results_root / "d_phase_union_precheck.csv"

    @property
    def m4_union_check_results_file(self) -> Path:
        """results/m4_union_check.csv: the six-channel union check (proposal §5.7)."""
        return self.results_root / "m4_union_check.csv"

    def m4_union_check_variant_file(self, variant: str) -> Path:
        """results/m4_union_check_{variant}.csv: the union check of one variant."""
        return self.results_root / f"m4_union_check_{variant}.csv"

    @property
    def m4_trials_file(self) -> Path:
        """results/m4_trials.csv: trials of M4 variants (rule outcomes; never select)."""
        return self.results_root / "m4_trials.csv"

    @property
    def m6_runs_file(self) -> Path:
        """results/m6_runs.csv: one row per M6 process (fold, step): time and true memory peak."""
        return self.results_root / "m6_runs.csv"

    @property
    def m6_candidates_results_file(self) -> Path:
        """results/m6_candidates.csv: per fold, monitoring rows of each channel and of the union."""
        return self.results_root / "m6_candidates.csv"

    @property
    def m6_features_results_file(self) -> Path:
        """results/m6_features.csv: per fold and feature, missing rate, min, max and mean."""
        return self.results_root / "m6_features.csv"

    @property
    def m6_twotower_chain_results_file(self) -> Path:
        """results/m6_twotower_chain.csv: one row per saved chain model (sha256, losses)."""
        return self.results_root / "m6_twotower_chain.csv"

    @property
    def m5_lock_check_results_file(self) -> Path:
        """results/m5_lock_check.csv: one row per run of the M5 lock check (score, time, memory)."""
        return self.results_root / "m5_lock_check.csv"

    def d_phase_seeds_file(self, channel: str) -> Path:
        """results/d_phase_steps/{channel}_seeds.csv: extra-seed runs (reported only)."""
        return self.results_root / "d_phase_steps" / f"{channel}_seeds.csv"

    @property
    def v_phase_results_file(self) -> Path:
        """results/v_phase.csv: one row per Ranker trial (a configuration on one fold)."""
        return self.results_root / "v_phase.csv"

    @property
    def v_phase_metrics_file(self) -> Path:
        """results/v_phase_metrics.csv: one row per (configuration, fold, number of trees)."""
        return self.results_root / "v_phase_metrics.csv"

    @property
    def v_phase_steps_file(self) -> Path:
        """results/v_phase_steps.csv: every step's configurations, their k and the decision."""
        return self.results_root / "v_phase_steps.csv"

    @property
    def v_phase_feature_importance_file(self) -> Path:
        """results/v_phase_feature_importance.csv: gain of the selected configuration's models."""
        return self.results_root / "v_phase_feature_importance.csv"

    @property
    def m7_runs_file(self) -> Path:
        """results/m7_runs.csv: one row per M7 helper process (sampling, Dataset, baseline)."""
        return self.results_root / "m7_runs.csv"

    @property
    def m7_speed_test_file(self) -> Path:
        """results/m7_speed_test.csv: the trials of the speed test (same columns as v_phase.csv)."""
        return self.results_root / "m7_speed_test.csv"

    @property
    def m7_speed_test_metrics_file(self) -> Path:
        """results/m7_speed_test_metrics.csv: the speed test's metric rows."""
        return self.results_root / "m7_speed_test_metrics.csv"

    @property
    def t_phase_results_file(self) -> Path:
        """results/t_phase.csv: one row per trial of the final evaluation (one T fold)."""
        return self.results_root / "t_phase.csv"

    @property
    def t_phase_metrics_file(self) -> Path:
        """results/t_phase_metrics.csv: one row per (experiment, T fold): the metric values."""
        return self.results_root / "t_phase_metrics.csv"

    @property
    def t_phase_recall_file(self) -> Path:
        """results/t_phase_recall.csv: recall monitoring of the T folds (channels and union)."""
        return self.results_root / "t_phase_recall.csv"

    @property
    def t_phase_goals_file(self) -> Path:
        """results/t_phase_goals.csv: the verdict on G1-G3, one row per goal."""
        return self.results_root / "t_phase_goals.csv"

    @property
    def t_phase_label_access_file(self) -> Path:
        """results/t_phase_label_access.csv: when the labels of a T fold were first read."""
        return self.results_root / "t_phase_label_access.csv"

    @property
    def m8_rehearsal_results_file(self) -> Path:
        """results/m8_rehearsal.csv: the rehearsal's trial rows (same columns as v_phase.csv)."""
        return self.results_root / "m8_rehearsal.csv"

    @property
    def m8_rehearsal_metrics_file(self) -> Path:
        """results/m8_rehearsal_metrics.csv: the rehearsal's metric rows."""
        return self.results_root / "m8_rehearsal_metrics.csv"

    @property
    def m8_rehearsal_recall_file(self) -> Path:
        """results/m8_rehearsal_recall.csv: the rehearsal's recall monitoring rows."""
        return self.results_root / "m8_rehearsal_recall.csv"

    @property
    def m8_rehearsal_check_file(self) -> Path:
        """results/m8_rehearsal_check.csv: one row per comparison of a rehearsal with M7."""
        return self.results_root / "m8_rehearsal_check.csv"

    @property
    def m8_runs_file(self) -> Path:
        """results/m8_runs.csv: one row per M8 helper process (sampling, Dataset, monitor, ...)."""
        return self.results_root / "m8_runs.csv"

    @property
    def t_diag_label_access_file(self) -> Path:
        """results/t_diag_label_access.csv: every later read of T labels for diagnostics."""
        return self.results_root / "t_diag_label_access.csv"

    @property
    def t_diag_decomposition_file(self) -> Path:
        """results/t_diag_decomposition.csv: union recall, Recall@12, their ratio and MAP@12."""
        return self.results_root / "t_diag_decomposition.csv"

    @property
    def t_diag_concentration_file(self) -> Path:
        """results/t_diag_concentration.csv: how concentrated each label week's purchases are."""
        return self.results_root / "t_diag_concentration.csv"

    @property
    def t_diag_query_groups_file(self) -> Path:
        """results/t_diag_query_groups.csv: query groups by purchase history and their scores."""
        return self.results_root / "t_diag_query_groups.csv"

    @property
    def t_diag_bootstrap_file(self) -> Path:
        """results/t_diag_bootstrap.csv: bootstrap confidence intervals of the pooled MAP@12."""
        return self.results_root / "t_diag_bootstrap.csv"

    # ------------------------------------------------------------ DeepFM (stage 2, M9)

    @property
    def deepfm_config_file(self) -> Path:
        """configs/deepfm.yaml: the DeepFM model, its training and the speed test."""
        return self.configs_dir / "deepfm.yaml"

    @property
    def deepfm_study_config_file(self) -> Path:
        """configs/hpo/deepfm.yaml: the rules of the DeepFM study."""
        return self.configs_dir / "hpo" / "deepfm.yaml"

    @property
    def deepfm_extension_config_file(self) -> Path:
        """configs/hpo/deepfm_extension.yaml: the runs of the input-representation extension."""
        return self.configs_dir / "hpo" / "deepfm_extension.yaml"

    @property
    def deepfm_dir(self) -> Path:
        """artifacts/deepfm/: every file of the DeepFM study."""
        return self.artifacts_root / "deepfm"

    def deepfm_trial_dir(self, area: str, config_id: str, seed: int, fold: str) -> Path:
        """The files of one training: artifacts/deepfm/{area}/{config_id}/seed{seed}/{fold}/."""
        return self.deepfm_dir / area / config_id / f"seed{seed}" / fold

    def deepfm_cache_dir(self, target_fold: str, numeric_input: str, key: str) -> Path:
        """artifacts/deepfm/cache/{target_fold}_{numeric_input}_{key}/: encoded inputs of a week."""
        return self.deepfm_dir / "cache" / f"{target_fold}_{numeric_input}_{key}"

    def deepfm_log_file(self, label: str) -> Path:
        """The log of one DeepFM process: artifacts/deepfm/logs/{label}.log."""
        return self.deepfm_dir / "logs" / f"{label}.log"

    @property
    def deepfm_benchmark_file(self) -> Path:
        """results/deepfm_benchmark.csv: the device benchmark, one row per device run."""
        return self.results_root / "deepfm_benchmark.csv"

    @property
    def deepfm_trials_file(self) -> Path:
        """results/deepfm_trials.csv: one row per training (time, true memory peak, device)."""
        return self.results_root / "deepfm_trials.csv"

    @property
    def deepfm_study_file(self) -> Path:
        """results/deepfm_study.csv: what the study's rules decided, one row per configuration."""
        return self.results_root / "deepfm_study.csv"

    @property
    def m9_arms_file(self) -> Path:
        """results/m9_arms.csv: the four arms of the M9 comparison, per seed and summarised."""
        return self.results_root / "m9_arms.csv"

    @property
    def m9_contrasts_file(self) -> Path:
        """results/m9_contrasts.csv: bootstrap intervals of the differences between arms."""
        return self.results_root / "m9_contrasts.csv"

    @property
    def m9_groups_file(self) -> Path:
        """results/m9_groups.csv: MAP@12 of the four arms in the three query groups."""
        return self.results_root / "m9_groups.csv"

    @property
    def m9_ext_arms_file(self) -> Path:
        """results/m9_ext_arms.csv: the eight arms of the input-representation extension."""
        return self.results_root / "m9_ext_arms.csv"

    @property
    def m9_ext_contrasts_file(self) -> Path:
        """results/m9_ext_contrasts.csv: bootstrap intervals of the extension's contrasts."""
        return self.results_root / "m9_ext_contrasts.csv"

    @property
    def m9_ext_groups_file(self) -> Path:
        """results/m9_ext_groups.csv: MAP@12 of the eight arms in the three query groups."""
        return self.results_root / "m9_ext_groups.csv"

    @property
    def m9_lgb_trials_file(self) -> Path:
        """results/m9_lgb_trials.csv: one row per training of the two LightGBM arms of M9."""
        return self.results_root / "m9_lgb_trials.csv"

    @property
    def m9_lgb_metrics_file(self) -> Path:
        """results/m9_lgb_metrics.csv: one row per (arm, seed, fold, number of trees)."""
        return self.results_root / "m9_lgb_metrics.csv"

    def m9_lgb_predictions_file(self, arm: str, seed: int, fold: str) -> Path:
        """artifacts/predictions/m9_lgb/{arm}_s{seed}/{fold}.parquet: Top-K rows of an arm."""
        return self.predictions_file(f"m9_lgb/{arm}_s{seed}", fold)

    def m9_lgb_per_query_file(self, arm: str, seed: int, fold: str) -> Path:
        """artifacts/predictions/m9_lgb/{arm}_s{seed}/{fold}_per_query.parquet."""
        predictions = self.m9_lgb_predictions_file(arm, seed, fold)
        return predictions.with_name(f"{fold}_per_query.parquet")

    def m9_lgb_model_file(self, arm: str, seed: int, fold: str) -> Path:
        """artifacts/models/ranker/m9_lgb/{arm}_s{seed}/{fold}/model.txt."""
        return self.model_dir("ranker", "m9_lgb") / f"{arm}_s{seed}" / fold / "model.txt"

    @property
    def deepfm_metrics_file(self) -> Path:
        """results/deepfm_metrics.csv: one row per (configuration, seed, fold, epoch)."""
        return self.results_root / "deepfm_metrics.csv"

    # ------------------------------------------------------------ M9: the evaluation on T1-T4

    @property
    def t_eval_config_file(self) -> Path:
        """configs/m9_t_eval.yaml: the one configuration and the rules of the evaluation on T."""
        return self.configs_dir / "m9_t_eval.yaml"

    @property
    def m9_t_trials_file(self) -> Path:
        """results/m9_t_trials.csv: one row per training of the evaluation on T1-T4."""
        return self.results_root / "m9_t_trials.csv"

    @property
    def m9_t_metrics_file(self) -> Path:
        """results/m9_t_metrics.csv: the metric values of every training of that evaluation."""
        return self.results_root / "m9_t_metrics.csv"

    @property
    def m9_t_rehearsal_check_file(self) -> Path:
        """results/m9_t_rehearsal_check.csv: one row per comparison of a rehearsal with V4."""
        return self.results_root / "m9_t_rehearsal_check.csv"

    @property
    def m9_t_label_access_file(self) -> Path:
        """results/m9_t_label_access.csv: every read of T labels by the M9 evaluation."""
        return self.results_root / "m9_t_label_access.csv"

    @property
    def m9_t_arms_file(self) -> Path:
        """results/m9_t_arms.csv: DeepFM (per seed, summarised) and the M8 record on T1-T4."""
        return self.results_root / "m9_t_arms.csv"

    @property
    def m9_t_contrasts_file(self) -> Path:
        """results/m9_t_contrasts.csv: the bootstrap interval of DeepFM minus the M8 record."""
        return self.results_root / "m9_t_contrasts.csv"

    @property
    def m9_t_v_and_t_file(self) -> Path:
        """results/m9_t_v_and_t.csv: pooled MAP@12 of the two models on V1-V4 and on T1-T4."""
        return self.results_root / "m9_t_v_and_t.csv"

    # ------------------------------------------------------------ stage 3: platform records

    @property
    def platforms_dir(self) -> Path:
        """configs/platforms/: one record per accepted platform (append-only, like locks)."""
        return self.configs_dir / "platforms"

    def platform_record_file(self, platform: str) -> Path:
        """configs/platforms/{platform}.yaml, e.g. "linux-arm64" (hmrec.platform_records)."""
        return self.platforms_dir / f"{platform}.yaml"

    # ------------------------------------------------------------ stage 3: M10 calibration
    # docs/v1/mlops.md §8.3 and §18. Everything a calibration writes
    # lies under these two folders; no stage-1 artifact or table is written.

    @property
    def m10_calibration_config_file(self) -> Path:
        """configs/m10_calibration.yaml: the week, input hashes and the provisional tolerance."""
        return self.configs_dir / "m10_calibration.yaml"

    @property
    def r6_repeatability_config_file(self) -> Path:
        """configs/m10_r6_repeatability.yaml: the synthetic R6 fine-tuning reproducer."""
        return self.configs_dir / "m10_r6_repeatability.yaml"

    @property
    def r6_repeatability_file(self) -> Path:
        """results/m10_calibration/r6_repeatability.csv: one row per pair of reproducer runs."""
        return self.calibration_results_dir / "r6_repeatability.csv"

    @property
    def calibration_artifacts_dir(self) -> Path:
        """artifacts/m10_calibration/: every file a calibration generates (not in git)."""
        return self.artifacts_root / "m10_calibration"

    @property
    def calibration_results_dir(self) -> Path:
        """results/m10_calibration/: the calibration's own result tables (committed)."""
        return self.results_root / "m10_calibration"

    def calibration_tree_dir(self, platform: str, run: str, tree: str) -> Path:
        """artifacts/m10_calibration/{platform}/{run}/{tree}/: one artifacts tree of a run.

        Below it the layout is the one of artifacts/ (candidates/, models/, ...), so the
        stage-1 functions can write into it through a second ProjectPaths
        (calibration_output_paths).

        Args:
            platform: e.g. "linux-arm64" (hmrec.platform_fields.PlatformFields.name).
            run: "run1" or "run2" (the second run checks repeatability).
            tree: "main" (R1-R5, the R6 chain, the union, the Ranker) or
                "recorded_model" (R6 candidates from the recorded model, item C1).
        """
        return self.calibration_artifacts_dir / platform / run / tree

    @property
    def calibration_comparisons_file(self) -> Path:
        """results/m10_calibration/comparisons.csv: one row per measured quantity."""
        return self.calibration_results_dir / "comparisons.csv"

    @property
    def calibration_runs_file(self) -> Path:
        """results/m10_calibration/runs.csv: one row per calibration process."""
        return self.calibration_results_dir / "runs.csv"

    @property
    def calibration_repeatability_file(self) -> Path:
        """results/m10_calibration/repeatability.csv: two container runs compared bit by bit."""
        return self.calibration_results_dir / "repeatability.csv"

    def calibration_chain_file(self, platform: str, run: str) -> Path:
        """results/m10_calibration/twotower_chain_{platform}_{run}.csv: the R6 fine-tune of a run.

        The same columns as results/m6_twotower_chain.csv, which is never written
        by a calibration.
        """
        return self.calibration_results_dir / f"twotower_chain_{platform}_{run}.csv"

    def calibration_log_file(self, platform: str, run: str, label: str) -> Path:
        """artifacts/m10_calibration/{platform}/{run}/logs/{label}.log: the log of one process."""
        return self.calibration_artifacts_dir / platform / run / "logs" / f"{label}.log"

    # ------------------------------------------------------------ stage 3: M11 versioning
    # docs/v1/mlops.md §6.3 and §7. The data themselves are tracked with DVC; git holds the
    # pointer files (*.dvc) and the data manifest.

    @property
    def versioning_config_file(self) -> Path:
        """configs/m11_versioning.yaml: the bootstrap state and the local MLflow view."""
        return self.configs_dir / "m11_versioning.yaml"

    @property
    def data_manifest_file(self) -> Path:
        """configs/data_manifest.json: path, size and sha256 of every DVC-tracked file (in git)."""
        return self.configs_dir / "data_manifest.json"

    @property
    def bootstrap_dir(self) -> Path:
        """data/bootstrap/: the state at the end of F4 that the replay starts from.

        Below it the layout is the one of artifacts/ (models/, twotower/, ranker/),
        plus monitoring/ for the history rows of the result tables.
        """
        return self.data_root / "bootstrap"

    @property
    def bootstrap_manifest_file(self) -> Path:
        """data/bootstrap/manifest.json: every file of the state with its stage-1 source."""
        return self.bootstrap_dir / "manifest.json"

    @property
    def pipeline_runs_dir(self) -> Path:
        """artifacts/pipeline/runs/: one folder per tick (the runs/ prefix of mlops §7.2)."""
        return self.artifacts_root / "pipeline" / "runs"

    def run_manifest_file(self, run_id: str) -> Path:
        """artifacts/pipeline/runs/{run_id}/manifest.json: the record of one tick."""
        return self.pipeline_runs_dir / run_id / "manifest.json"

    def bootstrap_monitoring_file(self, table: str) -> Path:
        """data/bootstrap/monitoring/{table}: the F1-F4 rows of a stage-1 result table."""
        return self.bootstrap_dir / "monitoring" / table

    # ------------------------------------------------------------ stage 3: M12 weekly pipeline
    # docs/v1/mlops.md §6 and §7.2. The state of the pipeline lies under artifacts/pipeline/
    # (StateLayout); its result tables under results/m12_replay/.

    @property
    def pipeline_config_file(self) -> Path:
        """configs/m12_pipeline.yaml: shard size, metrics, output signals, the replay's ticks."""
        return self.configs_dir / "m12_pipeline.yaml"

    @property
    def monitoring_config_file(self) -> Path:
        """configs/m12_monitoring.yaml: the monitoring rules, fixed before the first replay tick."""
        return self.configs_dir / "m12_monitoring.yaml"

    @property
    def pipeline_state_dir(self) -> Path:
        """artifacts/pipeline/: the local state of the weekly pipeline (layout of mlops §7.2)."""
        return self.artifacts_root / "pipeline"

    @property
    def replay_results_dir(self) -> Path:
        """results/m12_replay/: the result tables of the weekly pipeline and its replay."""
        return self.results_root / "m12_replay"

    def replay_table_file(self, table: str) -> Path:
        """results/m12_replay/{table}.csv, e.g. "monitoring" or "comparison"."""
        return self.replay_results_dir / f"{table}.csv"

    @property
    def kaggle_reference_dir(self) -> Path:
        """artifacts/kaggle/submission/: the saved prediction set of the Kaggle late submission.

        Read only by the `serve` tick's diagnostic (docs/v1/mlops.md §6.3); the files
        were written on branch kaggle-late-submission and are never written here.
        """
        return self.artifacts_root / "kaggle" / "submission"

    # ------------------------------------------------------------ stage 3: M13 cloud

    @property
    def cloud_config_file(self) -> Path:
        """configs/m13_cloud.yaml: the shape of the Cloud Run job and the prices of its cost."""
        return self.configs_dir / "m13_cloud.yaml"

    @property
    def cloud_results_dir(self) -> Path:
        """results/m13_cloud/: the records of the replay on Cloud Run.

        Copies of the tables the pipeline wrote into its state in the bucket, the
        comparison with the stage-1 records, and one row per execution of the job.
        """
        return self.results_root / "m13_cloud"

    def cloud_table_file(self, table: str) -> Path:
        """results/m13_cloud/{table}.csv, e.g. "executions"."""
        return self.cloud_results_dir / f"{table}.csv"

    # ------------------------------------------------------------ v2 (docs/proposal.md §7)

    @property
    def v2_configs_dir(self) -> Path:
        """configs/v2/: the configuration files of v2."""
        return self.configs_dir / "v2"

    @property
    def v2_runtime_config_file(self) -> Path:
        """configs/v2/runtime.yaml: machine types, memory lines, state folders (v2_runtime)."""
        return self.v2_configs_dir / "runtime.yaml"

    @property
    def v2_cloud_config_file(self) -> Path:
        """configs/v2/cloud.yaml: the prices the cost of a v2 job is computed with."""
        return self.v2_configs_dir / "cloud.yaml"

    @property
    def recall_diagnosis_config_file(self) -> Path:
        """configs/v2/recall_diagnosis.yaml: cutoffs, profiles and slices of v2-s1-m1."""
        return self.v2_configs_dir / "recall_diagnosis.yaml"

    @property
    def gpu_compute_config_file(self) -> Path:
        """configs/v2/gpu_compute.yaml: the device rule and the benchmarks of v2-s1-m2."""
        return self.v2_configs_dir / "gpu_compute.yaml"

    @property
    def r6_chain_manifest_file(self) -> Path:
        """configs/v2/r6_chain_manifest.json: the R6 chain models of the D weeks in the inputs.

        Path below the inputs root, size, sha256 and md5 of each model file
        (the format of configs/data_manifest.json).
        """
        return self.v2_configs_dir / "r6_chain_manifest.json"

    @property
    def recall_search_config_file(self) -> Path:
        """configs/v2/recall_search.yaml: the grids, ladders and quotas of v2-s2-m0."""
        return self.v2_configs_dir / "recall_search.yaml"

    @property
    def recall_selected_file(self) -> Path:
        """configs/v2/recall_selected.yaml: the configurations v2-s2-m0 selected (not a lock)."""
        return self.v2_configs_dir / "recall_selected.yaml"

    @property
    def r6_search_config_file(self) -> Path:
        """configs/v2/r6_search.yaml: the options and rules of the search of R6 (v2-s2-m1)."""
        return self.v2_configs_dir / "r6_search.yaml"

    @property
    def r12_search_config_file(self) -> Path:
        """configs/v2/r12_search.yaml: the options and rules of the search of R12 (v2-s2-m2)."""
        return self.v2_configs_dir / "r12_search.yaml"

    @property
    def union_search_config_file(self) -> Path:
        """configs/v2/union_search.yaml: the union of the twelve channels (v2-s2-m3)."""
        return self.v2_configs_dir / "union_search.yaml"

    @property
    def union_ceiling_config_file(self) -> Path:
        """configs/v2/union_ceiling.yaml: part A again at a uniform ceiling (v2-s2-m3)."""
        return self.v2_configs_dir / "union_ceiling.yaml"

    @property
    def frozen_candidates_config_file(self) -> Path:
        """configs/v2/frozen_candidates.yaml: part C of v2-s2-m3."""
        return self.v2_configs_dir / "frozen_candidates.yaml"

    @property
    def lock_check_config_file(self) -> Path:
        """configs/v2/lock_check.yaml: part B's check of the lock on D1-D4 (v2-s2-m3)."""
        return self.v2_configs_dir / "lock_check.yaml"

    @property
    def preranking_config_file(self) -> Path:
        """configs/v2/preranking.yaml: the table, samples and baselines of v2-s3-m0."""
        return self.v2_configs_dir / "preranking.yaml"

    @property
    def preranking_columns_file(self) -> Path:
        """configs/v2/preranking_columns.yaml: every column of the pre-ranking table."""
        return self.v2_configs_dir / "preranking_columns.yaml"

    @property
    def preranking_search_file(self) -> Path:
        """configs/v2/preranking_search.yaml: the search of v2-s3-m1."""
        return self.v2_configs_dir / "preranking_search.yaml"

    @property
    def prerank_panels_file(self) -> Path:
        """configs/v2/prerank_panels.yaml: the runs of v2-s3-m2 (the lock and the panels)."""
        return self.v2_configs_dir / "prerank_panels.yaml"

    @property
    def prerank_lock_file(self) -> Path:
        """configs/v2/prerank.lock.yaml: the lock of v2's pre-ranker (v2-s3-m2)."""
        return self.v2_configs_dir / "prerank.lock.yaml"

    @property
    def ranking_config_file(self) -> Path:
        """configs/v2/ranking.yaml: v2-s4-m0 (the V panels, the wide table, the samples)."""
        return self.v2_configs_dir / "ranking.yaml"

    @property
    def ranking_search_file(self) -> Path:
        """configs/v2/ranking_search.yaml: the search of the LightGBM ranker (v2-s4-m1)."""
        return self.v2_configs_dir / "ranking_search.yaml"

    @property
    def ranking_dcn_file(self) -> Path:
        """configs/v2/ranking_dcnv2.yaml: phase A of DCNv2 (v2-s4-m2)."""
        return self.v2_configs_dir / "ranking_dcnv2.yaml"

    @property
    def ranking_dcn_search_file(self) -> Path:
        """configs/v2/ranking_dcnv2_search.yaml: phase B of DCNv2, its search (v2-s4-m2)."""
        return self.v2_configs_dir / "ranking_dcnv2_search.yaml"

    @property
    def ranking_final_file(self) -> Path:
        """configs/v2/ranking_final.yaml: the arms side by side and the lock (v2-s4-m3)."""
        return self.v2_configs_dir / "ranking_final.yaml"

    @property
    def final_test_config_file(self) -> Path:
        """configs/v2/final_test.yaml: the stage-5 path, its rehearsal, the frozen predictions."""
        return self.v2_configs_dir / "final_test.yaml"

    @property
    def final_eval_config_file(self) -> Path:
        """configs/v2/final_eval.yaml: the one evaluation of T1-T4 (written and rehearsed in m0)."""
        return self.v2_configs_dir / "final_eval.yaml"

    @property
    def kaggle_config_file(self) -> Path:
        """configs/v2/kaggle.yaml: the full-customer run of the Kaggle week (v2-s5-m2)."""
        return self.v2_configs_dir / "kaggle.yaml"

    @property
    def depth_followup_config_file(self) -> Path:
        """configs/v2/depth_followup.yaml: the depth-1,500 follow-up (v2-s5-m3)."""
        return self.v2_configs_dir / "depth_followup.yaml"

    @property
    def stage5_close_config_file(self) -> Path:
        """configs/v2/stage5_close.yaml: the position, the bill and the storage (v2-s5-m4)."""
        return self.v2_configs_dir / "stage5_close.yaml"

    @property
    def orchestrator_trial_config_file(self) -> Path:
        """configs/v2/orchestrator_trial.yaml: the trial of the orchestrator (v2-s6-m0)."""
        return self.v2_configs_dir / "orchestrator_trial.yaml"

    @property
    def tick_config_file(self) -> Path:
        """configs/v2/tick.yaml: the weekly tick as a pipeline (v2-s6-m1)."""
        return self.v2_configs_dir / "tick.yaml"

    @property
    def quota_probe_config_file(self) -> Path:
        """configs/v2/quota_probe.yaml: the probe for m2's loop (v2-s6-m1)."""
        return self.v2_configs_dir / "quota_probe.yaml"

    @property
    def tick_monitoring_config_file(self) -> Path:
        """configs/v2/tick_monitoring.yaml: the tick's monitoring rules and publish checks."""
        return self.v2_configs_dir / "tick_monitoring.yaml"

    @property
    def score_sources_config_file(self) -> Path:
        """configs/v2/score_sources.yaml: how the score sources are monitored (v2-s6-m3)."""
        return self.v2_configs_dir / "score_sources.yaml"

    @property
    def r12_repeats_config_file(self) -> Path:
        """configs/v2/r12_repeats.yaml: R12's update made again, measured on V4 (v2-s6-m3)."""
        return self.v2_configs_dir / "r12_repeats.yaml"

    @property
    def ranking_columns_file(self) -> Path:
        """configs/v2/ranking_columns.yaml: every column of the ranker's wide table (stage 4)."""
        return self.v2_configs_dir / "ranking_columns.yaml"

    @property
    def recall_lock_file(self) -> Path:
        """configs/v2/recall.lock.yaml: the lock of v2's recall (v2-s2-m3, part B)."""
        return self.v2_configs_dir / "recall.lock.yaml"

    @property
    def r6_v1_arrays_manifest_file(self) -> Path:
        """configs/v2/r6_v1_arrays_manifest.json: v1's base training arrays (v2-s2-m1).

        Path, size, sha256 and md5 of each array of artifacts/twotower/data/base/, written
        on the laptop (scripts/v2_r6_arrays_manifest.py); the cloud's rebuild is compared
        with it file by file.
        """
        return self.v2_configs_dir / "r6_v1_arrays_manifest.json"

    @property
    def article_departments_manifest_file(self) -> Path:
        """configs/v2/article_departments_manifest.json: the departments table in the inputs.

        Its key below the inputs root, size, sha256 and md5 (the format of
        configs/data_manifest.json).
        """
        return self.v2_configs_dir / "article_departments_manifest.json"

    @property
    def local_article_departments_file(self) -> Path:
        """artifacts/v2_inputs/<key>: the departments table built on this machine (not in git)."""
        return self.artifacts_root / V2_LOCAL_INPUTS_DIR / ARTICLE_DEPARTMENTS_KEY

    @property
    def v1_d_week_record_file(self) -> Path:
        """results/m4_union_check_r3_active_pool.csv: v1's D-week record of its locked recall.

        The recall of each channel at its locked quota and the union recall on
        D1-D4, with R3 limited to A(a) as locked (docs/v1/decisions.md, 2026-11-17).
        """
        return self.results_root / "m4_union_check_r3_active_pool.csv"

    def v2_records_dir(self, milestone: str) -> Path:
        """results/{milestone}/: the records of one v2 milestone, e.g. "v2_s1_m0".

        Raises:
            ValueError: If the name is not of the form v2_s<stage>_m<milestone>.
        """
        if V2_MILESTONE_RECORDS.fullmatch(milestone) is None:
            raise ValueError(f"a v2 records folder is named v2_s<n>_m<n>, got {milestone!r}")
        return self.results_root / milestone

    def v2_table_file(self, milestone: str, table: str) -> Path:
        """results/{milestone}/{table}.csv, e.g. ("v2_s1_m0", "jobs")."""
        return self.v2_records_dir(milestone) / f"{table}.csv"

    def v2_state_record_copy(self, milestone: str, state: str, output: str) -> Path:
        """results/{milestone}/state_records/{state}/{output}.json: a copy of an output's record.

        E.g. ("v2_s2_m1", "s2m0-recall", "search/D4/r6v2_model"): the record of a kept model
        folder of the stage-2 state, copied into the repository when its milestone closed.

        Raises:
            ValueError: If the state or the output is not a plain relative name.
        """
        if "/" in state or not state or ".." in output.split("/") or output.startswith("/"):
            raise ValueError(
                f"a record copy needs a state name and a relative output: {state!r}, {output!r}"
            )
        return self.v2_records_dir(milestone) / "state_records" / state / f"{output}.json"

    @property
    def serving_results_dir(self) -> Path:
        """results/m14_serving/: the records of M14 (docs/v1/mlops.md §9, §10).

        What was measured of the recommendation service with synthetic requests,
        the rollback drill, the provoked alerts, and one row per execution of a
        Cloud Run job of the milestone.
        """
        return self.results_root / "m14_serving"

    def serving_table_file(self, table: str) -> Path:
        """results/m14_serving/{table}.csv, e.g. "probe_summary" or "executions"."""
        return self.serving_results_dir / f"{table}.csv"

    @property
    def cloud_state_records_dir(self) -> Path:
        """artifacts/m13_cloud/pipeline/: the SMALL records of the state in the bucket.

        A copy made by `bash infra/operate.sh download-records`: run manifests,
        step records, markers, the tables. It has the layout of the state
        (StateLayout) without the large files, which stay in the bucket.
        """
        return self.artifacts_root / "m13_cloud" / "pipeline"

    @property
    def cloud_calibration_records_dir(self) -> Path:
        """artifacts/m13_cloud/pipeline-calibration/: the same copy of the calibration state."""
        return calibration_state_dir(self.cloud_state_records_dir)

    @property
    def mlflow_dir(self) -> Path:
        """artifacts/mlflow/: the local MLflow store (not in git; rebuilt by `make mlflow-sync`)."""
        return self.artifacts_root / "mlflow"

    @property
    def mlflow_store_file(self) -> Path:
        """artifacts/mlflow/mlflow.db: the SQLite backend of the local MLflow view."""
        return self.mlflow_dir / "mlflow.db"

    @property
    def mlflow_artifacts_dir(self) -> Path:
        """artifacts/mlflow/artifacts/: where the local MLflow store would keep run files."""
        return self.mlflow_dir / "artifacts"


def build_paths(config: BaseConfig, project_root: Path) -> ProjectPaths:
    """Derive ProjectPaths from a BaseConfig.

    This function does not touch the file system; it only builds paths.

    Args:
        config: Parsed base config.
        project_root: Folder that relative roots are resolved against.

    Returns:
        ProjectPaths with absolute roots.
    """
    return ProjectPaths(
        project_root=project_root,
        data_root=resolve_root(config.paths.data_root, project_root),
        artifacts_root=resolve_root(config.paths.artifacts_root, project_root),
        results_root=resolve_root(config.paths.results_root, project_root),
    )


def calibration_output_paths(
    paths: ProjectPaths, platform: str, run: str, tree: str
) -> ProjectPaths:
    """A second ProjectPaths whose artifacts and results lie in the calibration folders.

    The stage-1 functions write where a ProjectPaths tells them. Given this one,
    they write a candidates file to
    artifacts/m10_calibration/{platform}/{run}/{tree}/candidates/{fold}/... instead
    of artifacts/candidates/{fold}/..., and a result table under
    results/m10_calibration/. Inputs (queries, models, features) are still read
    through the first ProjectPaths.

    Args:
        paths: The project paths (the stage-1 locations).
        platform: e.g. "linux-arm64".
        run: "run1" or "run2".
        tree: "main" or "recorded_model" (ProjectPaths.calibration_tree_dir).

    Returns:
        The same project root and data root; artifacts_root and results_root replaced.
    """
    return ProjectPaths(
        project_root=paths.project_root,
        data_root=paths.data_root,
        artifacts_root=paths.calibration_tree_dir(platform, run, tree),
        results_root=paths.calibration_results_dir,
    )


@dataclass(frozen=True)
class EndToEndInputPaths(ProjectPaths):
    """Where calibration item E reads the six channels of a week from (docs/v1/mlops.md §8.3).

    Item E builds the features of a week from the container's OWN candidates. They
    come from two runs: R1-R5 (with R1's bucket score table and R5's vectors) from
    the run that generated them, and R6 (with its vectors) from the run whose R6
    chain is used. This class is a ProjectPaths that answers each of those paths
    from the right tree, so that the locked feature code
    (hmrec.features.build.load_candidates, load_dense_sources) reads them as it
    reads a stage-1 tree. Processed tables and embeddings come from data_root as always.

    Attributes:
        artifacts_root: The tree that holds R6 (its candidates and vectors).
        statistical_artifacts_root: The tree that holds R1-R5.
    """

    statistical_artifacts_root: Path

    @property
    def statistical_paths(self) -> ProjectPaths:
        """A ProjectPaths whose artifacts root is the tree of R1-R5."""
        return ProjectPaths(
            project_root=self.project_root,
            data_root=self.data_root,
            artifacts_root=self.statistical_artifacts_root,
            results_root=self.results_root,
        )

    def candidates_file(self, fold: str, channel: str) -> Path:
        """R6 from artifacts_root; every other channel from the tree of R1-R5."""
        if channel == R6_CHANNEL_NAME:
            return super().candidates_file(fold, channel)
        return self.statistical_paths.candidates_file(fold, channel)

    def r1_bucket_scores_file(self, fold: str) -> Path:
        """R1's bucket score table, from the tree of R1-R5."""
        return self.statistical_paths.r1_bucket_scores_file(fold)

    def wals_vectors_dir(self, fold: str) -> Path:
        """R5's vectors, from the tree of R1-R5."""
        return self.statistical_paths.wals_vectors_dir(fold)


def end_to_end_input_paths(
    paths: ProjectPaths, platform: str, r6_run: str, statistical_run: str
) -> EndToEndInputPaths:
    """The input paths of calibration item E.

    Args:
        paths: The project paths (the stage-1 locations; data_root is kept).
        platform: e.g. "linux-arm64".
        r6_run: The calibration run whose R6 candidates and vectors are used.
        statistical_run: The calibration run whose R1-R5 outputs are used.
    """
    return EndToEndInputPaths(
        project_root=paths.project_root,
        data_root=paths.data_root,
        artifacts_root=paths.calibration_tree_dir(platform, r6_run, CALIBRATION_MAIN_TREE),
        results_root=paths.calibration_results_dir,
        statistical_artifacts_root=paths.calibration_tree_dir(
            platform, statistical_run, CALIBRATION_MAIN_TREE
        ),
    )


# ---------------------------------------------------------------- stage 3: M12 weekly pipeline


@dataclass(frozen=True)
class StateLayout:
    """Where everything of the weekly pipeline's state lies (docs/v1/mlops.md §7.2).

        {root}/state/current.json           pointer to the current prediction set
        {root}/weeks/{anchor}/{step}/       the outputs of one step for one week
        {root}/weeks/{anchor}/.staging/     a step's outputs until its checks passed
        {root}/weeks/{anchor}/.failed/      staging folders of failed attempts (kept)
        {root}/predictions/{anchor}/        one prediction set
        {root}/runs/{run_id}/               manifest.json, logs/, failures/

    A week is named by its anchor (ISO date). On the laptop the root is
    artifacts/pipeline/; in the cloud the same keys lie in a bucket (M13).

    Attributes:
        root: The folder that holds the state.
    """

    root: Path

    @property
    def current_file(self) -> Path:
        """state/current.json: replaced only by step O5."""
        return self.root / "state" / "current.json"

    def week_dir(self, anchor: date) -> Path:
        """weeks/{anchor}/: everything of the week that starts at `anchor`."""
        return self.root / "weeks" / anchor.isoformat()

    def step_dir(self, anchor: date, step_dir: str) -> Path:
        """weeks/{anchor}/{step_dir}/: the finished outputs of one step."""
        return self.week_dir(anchor) / step_dir

    def staging_dir(self, anchor: date, step_dir: str) -> Path:
        """weeks/{anchor}/.staging/{step_dir}/: where a running step writes."""
        return self.week_dir(anchor) / STAGING_DIR / step_dir

    def failed_dir(self, anchor: date) -> Path:
        """weeks/{anchor}/.failed/: staging folders of failed attempts, moved here."""
        return self.week_dir(anchor) / FAILED_DIR

    def published_file(self, anchor: date) -> Path:
        """weeks/{anchor}/published.json: written by O5; the week's predictions are out."""
        return self.week_dir(anchor) / "published.json"

    def closed_file(self, anchor: date) -> Path:
        """weeks/{anchor}/closed.json: written when C2-C4 of the week are done."""
        return self.week_dir(anchor) / "closed.json"

    def monitoring_file(self, anchor: date) -> Path:
        """weeks/{anchor}/monitoring.json: the findings of the tick at `anchor`."""
        return self.week_dir(anchor) / "monitoring.json"

    def prediction_set_dir(self, anchor: date) -> Path:
        """predictions/{anchor}/: the prediction set of the week (Top-K, manifest)."""
        return self.root / "predictions" / anchor.isoformat()

    def prediction_staging_dir(self, anchor: date) -> Path:
        """predictions/.staging/{anchor}/: the prediction set until it is complete."""
        return self.root / "predictions" / STAGING_DIR / anchor.isoformat()

    def prediction_file(self, anchor: date) -> Path:
        """predictions/{anchor}/top.parquet: customer_idx, rank, article_idx."""
        return self.prediction_set_dir(anchor) / PREDICTION_FILE

    def prediction_manifest_file(self, anchor: date) -> Path:
        """predictions/{anchor}/manifest.json: the record of the prediction set."""
        return self.prediction_set_dir(anchor) / PREDICTION_MANIFEST_FILE

    def serving_dir(self, anchor: date) -> Path:
        """predictions/{anchor}/serving/: the form the service loads (hmrec.serving_set)."""
        return self.prediction_set_dir(anchor) / SERVING_DIR

    @property
    def predictions_dir(self) -> Path:
        """predictions/: one folder per prediction set, named by its anchor."""
        return self.root / "predictions"

    @property
    def runs_dir(self) -> Path:
        """runs/: one folder per run of a tick."""
        return self.root / "runs"

    def run_manifest_file(self, run_id: str) -> Path:
        """runs/{run_id}/manifest.json: the record of one run of a tick."""
        return self.runs_dir / run_id / "manifest.json"

    def step_log_file(self, run_id: str, step: str) -> Path:
        """runs/{run_id}/logs/{step}.log: the log of one step's process."""
        return self.runs_dir / run_id / "logs" / f"{step}.log"

    def step_failure_file(self, run_id: str, step: str) -> Path:
        """runs/{run_id}/failures/{step}.txt: why a step's process stopped."""
        return self.runs_dir / run_id / "failures" / f"{step}.txt"


def shard_name(shard: int) -> str:
    """The folder name of a shard, e.g. 7 -> "007"."""
    if shard < 0:
        raise ValueError(f"a shard number must be >= 0, got {shard}")
    return f"{shard:03d}"


def recall_step_dir(channel: str) -> str:
    """The step folder of one recall channel, e.g. "recall_r4_itemcf"."""
    return f"{RECALL_DIR_PREFIX}{channel}"


def shard_step_dir(shard: int, part: str) -> str:
    """The step folder of one part of a shard, e.g. (7, "features") -> "shards/007/features"."""
    return f"{SHARDS_DIR}/{shard_name(shard)}/{part}"


@dataclass(frozen=True)
class PipelinePaths(ProjectPaths):
    """The ProjectPaths one step of a tick of the weekly pipeline works with (M12).

    The stage-1 functions read and write where a ProjectPaths tells them. Given
    this one they work inside the pipeline's state, unchanged:

        artifacts_root     the READ-ONLY bootstrap state (data/bootstrap/). Its
                           layout is the one of artifacts/, so the locked base
                           model, the chain model after F4, the alarm users and the
                           samples of F1-F4 are found where the stage-1 code looks.
        week-keyed paths   a week the pipeline opened (week_anchors) is answered
                           from the state: weeks/{anchor}/{step folder}/...
                           A fold before the first tick keeps the bootstrap path.
        transactions_file  the table step C1 of THIS tick wrote: every purchase
                           line before the tick's anchor and nothing later. This
                           is how the simulated clock is enforced by construction
                           (docs/v1/mlops.md §6.3): a step cannot read a later row,
                           because its input does not hold one.
        staging            the outputs of the step that is running go to
                           weeks/{anchor}/.staging/{step folder}/; the driver
                           renames the folder when the step's checks passed.
        shard              in `serve` mode a week's candidates, vectors and
                           features are cut into shards of customers; with a shard
                           number the same methods answer that shard's files.

    Attributes:
        layout: The state's layout.
        tick_anchor: The anchor of the tick this process belongs to.
        week_anchors: (week name, anchor) of every week the pipeline has opened
            up to this tick, e.g. (("V1", 2020-07-29), ...).
        category_codes: The category code table shared by all weeks
            (artifacts/features/category_codes.json, DVC-tracked; only compared).
        staging: (anchor of the week, step folder) of the running step, or None.
        shard: The shard the paths are answered for, or None (a whole week).
    """

    layout: StateLayout
    tick_anchor: date
    week_anchors: tuple[tuple[str, date], ...]
    category_codes: Path
    staging: tuple[date, str] | None
    shard: int | None

    def for_shard(self, shard: int) -> "PipelinePaths":
        """The same paths, answered for one shard of customers."""
        return replace(self, shard=shard)

    def anchor_of(self, week: str) -> date | None:
        """The anchor of a week the pipeline opened; None for a fold of the bootstrap state."""
        for name, anchor in self.week_anchors:
            if name == week:
                return anchor
        return None

    def require_anchor(self, week: str) -> date:
        """The anchor of a pipeline week; fails for a fold the pipeline never opened."""
        anchor = self.anchor_of(week)
        if anchor is None:
            known = [name for name, _ in self.week_anchors]
            raise ValueError(f"{week!r} is not a week of the pipeline; its weeks are {known}")
        return anchor

    def step_dir(self, anchor: date, step_dir: str) -> Path:
        """The folder of a step: the staging folder for the running step, else the finished one."""
        if self.staging == (anchor, step_dir):
            return self.layout.staging_dir(anchor, step_dir)
        return self.layout.step_dir(anchor, step_dir)

    def week_step_dir(self, week: str, step_dir: str) -> Path:
        """step_dir for a week given by name."""
        return self.step_dir(self.require_anchor(week), step_dir)

    def _recall_dir(self, week: str, channel: str) -> Path:
        """The folder of a channel's candidates and vectors (of the shard, if one is set)."""
        folder = self.week_step_dir(week, recall_step_dir(channel))
        if self.shard is None:
            return folder
        return folder / SHARDS_DIR / shard_name(self.shard)

    # ------------------------------------------------------------ inputs of a tick

    @property
    def transactions_file(self) -> Path:
        """The table C1 of this tick wrote: purchase lines with t_dat before the tick's anchor."""
        return self.step_dir(self.tick_anchor, INGEST_DIR) / "transactions.parquet"

    @property
    def ingest_record_file(self) -> Path:
        """weeks/{tick}/ingest/ingest.json: row counts per week and the checked date range."""
        return self.step_dir(self.tick_anchor, INGEST_DIR) / "ingest.json"

    @property
    def category_codes_file(self) -> Path:
        """The category code table shared by all weeks (compared, never written here)."""
        return self.category_codes

    # ------------------------------------------------------------ week-keyed stage-1 paths

    def queries_file(self, fold: str) -> Path:
        """weeks/{anchor}/queries/queries.parquet."""
        return self.week_step_dir(fold, QUERIES_DIR) / "queries.parquet"

    def labels_file(self, fold: str) -> Path:
        """weeks/{anchor}/evaluation/labels.parquet: written by C2 when the week is closed."""
        return self.week_step_dir(fold, EVALUATION_DIR) / "labels.parquet"

    def candidates_file(self, fold: str, channel: str) -> Path:
        """weeks/{anchor}/recall_{channel}/[shards/{k}/]candidates.parquet."""
        return self._recall_dir(fold, channel) / "candidates.parquet"

    def r1_bucket_scores_file(self, fold: str) -> Path:
        """R1's S(g, i) table: one per week, also in `serve` mode (the same for every shard)."""
        folder = self.week_step_dir(fold, recall_step_dir(R1_CHANNEL_NAME))
        return folder / "r1_bucket_scores.parquet"

    def wals_vectors_dir(self, fold: str) -> Path:
        """weeks/{anchor}/recall_r5_wals/[shards/{k}/]vectors/."""
        return self._recall_dir(fold, R5_CHANNEL_NAME) / "vectors"

    def twotower_vectors_dir(self, fold: str) -> Path:
        """weeks/{anchor}/recall_r6_twotower/[shards/{k}/]vectors/."""
        return self._recall_dir(fold, R6_CHANNEL_NAME) / "vectors"

    def features_dir(self, fold: str) -> Path:
        """weeks/{anchor}/features/, or weeks/{anchor}/shards/{k}/features/ for a shard."""
        if self.shard is None:
            return self.week_step_dir(fold, FEATURES_DIR)
        return self.week_step_dir(fold, shard_step_dir(self.shard, FEATURES_DIR))

    def twotower_locked_chain_checkpoint_file(self, fold: str) -> Path:
        """The chain model after the fine-tune on a week.

        A pipeline week: weeks/{anchor}/twotower/{fold}.pt (written by step C4 of the
        next tick). A fold before the first tick: the bootstrap state's file.
        """
        if self.anchor_of(fold) is None:
            return super().twotower_locked_chain_checkpoint_file(fold)
        return self.week_step_dir(fold, TWOTOWER_DIR) / f"{fold}.pt"

    def chain_record_file(self, fold: str) -> Path:
        """weeks/{anchor}/twotower/chain_record.csv: the row of the week's fine-tune."""
        return self.week_step_dir(fold, TWOTOWER_DIR) / "chain_record.csv"

    def ranker_sample_file(self, experiment: str, fold: str, ratio: int) -> Path:
        """The training sample of a week: the state's for a pipeline week, else the bootstrap's."""
        if self.anchor_of(fold) is None:
            return super().ranker_sample_file(experiment, fold, ratio)
        return self.week_step_dir(fold, SAMPLE_DIR) / f"r{ratio}.parquet"

    def ranker_dataset_dir(self, experiment: str, target_fold: str, ratio: int) -> Path:
        """weeks/{anchor}/ranker_dataset/: the Dataset of the model that predicts the week."""
        return self.week_step_dir(target_fold, DATASET_DIR)

    def ranker_model_file(self, area: str, experiment: str, config_id: str, fold: str) -> Path:
        """weeks/{anchor}/ranker_model/model.txt: the Ranker that predicts the week."""
        return self.week_step_dir(fold, MODEL_DIR) / "model.txt"

    # ------------------------------------------------------------ files only the pipeline has

    def feature_stats_file(self, fold: str) -> Path:
        """The per-feature statistics next to a week's (or a shard's) features."""
        return self.features_dir(fold) / "feature_stats.csv"

    def item_table_file(self, fold: str) -> Path:
        """`serve` mode: the article table of the week, computed once for all shards."""
        return self.week_step_dir(fold, FEATURES_SHARED_DIR) / "item_table.parquet"

    def type_share_file(self, fold: str) -> Path:
        """`serve` mode: the global product-type shares of the week, computed once."""
        return self.week_step_dir(fold, FEATURES_SHARED_DIR) / "global_type_share.parquet"

    def top_file(self, fold: str) -> Path:
        """The Top-K of a week (scores/top.parquet) or of one shard (shards/{k}/top/top.parquet)."""
        if self.shard is None:
            return self.week_step_dir(fold, SCORES_DIR) / "top.parquet"
        return self.week_step_dir(fold, shard_step_dir(self.shard, SHARD_TOP_DIR)) / "top.parquet"

    def signals_file(self, fold: str) -> Path:
        """weeks/{anchor}/scores/signals.json: the output signals of the week (mlops §10)."""
        return self.week_step_dir(fold, SCORES_DIR) / "signals.json"

    def evaluation_file(self, fold: str) -> Path:
        """weeks/{anchor}/evaluation/metrics.json: what C2 measured for the closed week."""
        return self.week_step_dir(fold, EVALUATION_DIR) / "metrics.json"

    def model_record_file(self, fold: str) -> Path:
        """weeks/{anchor}/ranker_model/model.json: sha256 and training facts of the Ranker."""
        return self.week_step_dir(fold, MODEL_DIR) / "model.json"


def pipeline_paths(
    paths: ProjectPaths,
    layout: StateLayout,
    tick_anchor: date,
    week_anchors: tuple[tuple[str, date], ...],
    staging: tuple[date, str] | None,
) -> PipelinePaths:
    """The paths of one step of a tick (see PipelinePaths).

    Args:
        paths: The project paths (data/processed/, data/bootstrap/, configs/).
        layout: The state's layout.
        tick_anchor: The anchor of the tick.
        week_anchors: (name, anchor) of every week the pipeline opened up to this tick.
        staging: (anchor of the week, step folder) of the running step, or None
            for a process that only reads the state.

    Returns:
        A PipelinePaths whose artifacts root is the bootstrap state and whose
        result tables go to results/m12_replay/.
    """
    return PipelinePaths(
        project_root=paths.project_root,
        data_root=paths.data_root,
        artifacts_root=paths.bootstrap_dir,
        results_root=paths.replay_results_dir,
        layout=layout,
        tick_anchor=tick_anchor,
        week_anchors=week_anchors,
        category_codes=paths.category_codes_file,
        staging=staging,
        shard=None,
    )


# ---------------------------------------------------------------- stage 3: M13 roots of a tick


@dataclass(frozen=True)
class TickRootPaths(ProjectPaths):
    """The ProjectPaths of a tick whose state is not artifacts/pipeline/ of the repository.

    Two cases (docs/v1/mlops.md §6.4, §8.3):

        a state root from the environment   the state of the pipeline lies where
                                            HMREC_PIPELINE_STATE_ROOT says, e.g. a
                                            folder of a mounted bucket;
        a calibration tick                  everything is written under a SEPARATE
                                            state, next to the state and named
                                            "{state folder}-calibration".

    In both cases the pipeline's result tables lie INSIDE the state
    ({state_root}/results/): the repository's results/m12_replay/ holds the
    replay of M12 and is not written by another run.

    Attributes:
        state_root: The folder that holds this tick's state (already the
            calibration folder for a calibration tick).
        calibration: True for a calibration tick.
    """

    state_root: Path
    calibration: bool

    @property
    def pipeline_state_dir(self) -> Path:
        """The state of this tick: `state_root`."""
        return self.state_root

    @property
    def replay_results_dir(self) -> Path:
        """{state_root}/results/: the pipeline's result tables of this state."""
        return self.state_root / STATE_TABLES_DIR


def calibration_state_dir(state_dir: Path) -> Path:
    """The state folder of calibration ticks: next to `state_dir`, e.g. pipeline-calibration/."""
    return state_dir.with_name(state_dir.name + CALIBRATION_STATE_SUFFIX)


def absolute_root(variable: str, value: str) -> Path:
    """A root folder given in the environment.

    Raises:
        ValueError: If it is not an absolute path. A relative path would depend
            on the working directory of the process.
    """
    root = Path(value)
    if not root.is_absolute():
        raise ValueError(f"{variable} must be an absolute path, got {value!r}")
    return root


def tick_root_paths(
    paths: ProjectPaths, environment: Mapping[str, str], calibration: bool
) -> ProjectPaths:
    """The project paths of a tick, with the roots the environment gives (M13).

        HMREC_PIPELINE_INPUTS_ROOT   a folder that holds the pipeline's inputs in
                                     their plain layout: data/processed/,
                                     data/bootstrap/ and
                                     artifacts/features/category_codes.json.
        HMREC_PIPELINE_STATE_ROOT    the folder that holds the state (the layout
                                     of StateLayout) and the result tables.

    Neither is set on the laptop: the paths of configs/base.yaml are used, the
    state is artifacts/pipeline/ and the tables are results/m12_replay/, as in M12.

    Args:
        paths: The project paths of configs/base.yaml.
        environment: The environment of the process (os.environ).
        calibration: True for a calibration tick: the state is the folder next
            to the state, see calibration_state_dir.

    Returns:
        `paths` itself if no root is given and the tick is not a calibration
        tick; else a TickRootPaths.

    Raises:
        ValueError: If a root is not an absolute path, or an inputs root is
            given without a state root (the state would then be written among
            the inputs).
    """
    inputs_value = environment.get(PIPELINE_INPUTS_ROOT_VARIABLE, "")
    state_value = environment.get(PIPELINE_STATE_ROOT_VARIABLE, "")
    if inputs_value == "" and state_value == "" and not calibration:
        return paths
    if inputs_value != "" and state_value == "":
        raise ValueError(
            f"{PIPELINE_INPUTS_ROOT_VARIABLE} is set but {PIPELINE_STATE_ROOT_VARIABLE} is not: "
            "the state would be written among the inputs"
        )
    data_root, artifacts_root = paths.data_root, paths.artifacts_root
    if inputs_value != "":
        inputs_root = absolute_root(PIPELINE_INPUTS_ROOT_VARIABLE, inputs_value)
        data_root, artifacts_root = inputs_root / "data", inputs_root / "artifacts"
    state_root = paths.pipeline_state_dir
    if state_value != "":
        state_root = absolute_root(PIPELINE_STATE_ROOT_VARIABLE, state_value)
    if calibration:
        state_root = calibration_state_dir(state_root)
    return TickRootPaths(
        project_root=paths.project_root,
        data_root=data_root,
        artifacts_root=artifacts_root,
        results_root=paths.results_root,
        state_root=state_root,
        calibration=calibration,
    )


# ---------------------------------------------------------------- v2-s1-m1: the recall diagnosis

RECALL_DIAGNOSIS_DIR = "recall"
# The benchmarks of v2-s1-m2: {state}/gpu_bench/<output>/ (hmrec.gpu_compute).
GPU_BENCH_DIR = "gpu_bench"
# The records of the v2 jobs that ran on a state (v2-s1-m2): {state}/jobs/ (hmrec.job_once).
JOB_RECORDS_DIR = "jobs"
# The recall search of stage 2 (v2-s2-m0): {state}/search/{fold}/<name>.parquet.
RECALL_SEARCH_DIR = "search"
R6_VECTORS_DIR = "r6_vectors"
R6_SEARCH_DIR = "r6_search"
R12_SEARCH_DIR = "r12_search"


@dataclass(frozen=True)
class RecallDiagnosisPaths(ProjectPaths):
    """The ProjectPaths of the recall diagnosis of v2-s1-m1 (docs/proposal.md §5).

    D weeks are generated by a batch path, not by ticks. The roots come from the
    environment, as for a tick (HMREC_PIPELINE_INPUTS_ROOT, HMREC_PIPELINE_STATE_ROOT):

        data_root       {inputs}/data: data/processed/ of the inputs
        artifacts_root  {inputs}/data/bootstrap: the layout of artifacts/, so the
                        locked base model of R6 (models/twotower/base/) is found
                        where the stage-1 code looks for it
        inputs_root     {inputs}: also holds the R6 chain models of the D weeks
                        (configs/v2/r6_chain_manifest.json)
        state_root      the v2 state root: recall/{fold}/ and results/

    results_root stays the repository's results/ (git_state needs it); the
    diagnosis writes its tables into {state}/results/ (diagnosis_table_file).

    Attributes:
        inputs_root: The folder of the inputs.
        state_root: The v2 state root of the diagnosis.
    """

    inputs_root: Path
    state_root: Path

    def diagnosis_week_dir(self, fold: str) -> Path:
        """{state}/recall/{fold}/: the query list, candidates and records of one D week."""
        return self.state_root / RECALL_DIAGNOSIS_DIR / fold

    def diagnosis_queries_file(self, fold: str) -> Path:
        """{state}/recall/{fold}/queries.parquet: who buys in the week (no label set)."""
        return self.diagnosis_week_dir(fold) / "queries.parquet"

    def diagnosis_candidates_file(self, fold: str, channel: str) -> Path:
        """{state}/recall/{fold}/{channel}.parquet: the channel at its maximum cutoff."""
        return self.diagnosis_week_dir(fold) / f"{channel}.parquet"

    def diagnosis_record_file(self, fold: str, step: str) -> Path:
        """{state}/recall/{fold}/{step}.json: written last; the output is complete only with it."""
        return self.diagnosis_week_dir(fold) / f"{step}.json"

    def diagnosis_staging_dir(self, run_id: str) -> Path:
        """{state}/recall/.staging/{run_id}/: files being written by one run (moved when done)."""
        return self.state_root / RECALL_DIAGNOSIS_DIR / STAGING_DIR / run_id

    def diagnosis_table_file(self, table: str) -> Path:
        """{state}/results/{table}.csv: the tables of the diagnosis."""
        return self.state_root / STATE_TABLES_DIR / f"{table}.csv"

    def inputs_file(self, key: str) -> Path:
        """A file below the inputs root, by its key (e.g. "v1_r6_chain/835ef201ee4d/D1.pt").

        Raises:
            ValueError: If the key is absolute or climbs out of the inputs root.
        """
        relative = Path(key)
        if relative.is_absolute() or ".." in relative.parts:
            raise ValueError(f"an inputs key is relative and stays below the root, got {key!r}")
        return self.inputs_root / relative

    def bench_output_dir(self, name: str) -> Path:
        """{state}/gpu_bench/{name}/: one output of a benchmark step of v2-s1-m2."""
        if "/" in name or name in ("", ".", "..") or name.startswith("."):
            raise ValueError(f"a benchmark output is one plain folder name, got {name!r}")
        return self.state_root / GPU_BENCH_DIR / name

    def bench_staging_dir(self, run_id: str) -> Path:
        """{state}/gpu_bench/.staging/{run_id}/: outputs of a run until they are complete."""
        return self.state_root / GPU_BENCH_DIR / STAGING_DIR / run_id

    @property
    def job_records_dir(self) -> Path:
        """{state}/jobs/: when each v2 job's work started and ended (hmrec.job_once)."""
        return self.state_root / JOB_RECORDS_DIR

    def search_week_dir(self, fold: str) -> Path:
        """{state}/search/{fold}/: the outputs of the recall search of one D week (v2-s2-m0)."""
        return self.state_root / RECALL_SEARCH_DIR / fold

    def search_output_file(self, fold: str, name: str) -> Path:
        """{state}/search/{fold}/{name}.parquet: one configuration at its maximum cutoff.

        Raises:
            ValueError: If the name is not one plain file name.
        """
        if "/" in name or name in ("", ".", "..") or name.startswith("."):
            raise ValueError(f"a search output is one plain name, got {name!r}")
        return self.search_week_dir(fold) / f"{name}.parquet"

    def search_record_file(self, fold: str, name: str) -> Path:
        """{state}/search/{fold}/{name}.json: written last; the output is complete only with it."""
        return self.search_output_file(fold, name).with_suffix(".json")

    def search_vectors_dir(self, fold: str) -> Path:
        """{state}/search/{fold}/r6_vectors/: R6's vectors of the week over the whole catalog."""
        return self.search_week_dir(fold) / R6_VECTORS_DIR

    def search_staging_dir(self, run_id: str) -> Path:
        """{state}/search/.staging/{run_id}/: files being written by one run (moved when done)."""
        return self.state_root / RECALL_SEARCH_DIR / STAGING_DIR / run_id

    def search_week_table_file(self, table: str, fold: str) -> Path:
        """{state}/results/{table}_{fold}.csv: a table one week's job writes alone.

        Up to three jobs of different weeks run side by side on the state (docs/decisions.md
        2026-12-03, decision 7), so no job appends to a table another job writes.
        """
        return self.state_root / STATE_TABLES_DIR / f"{table}_{fold}.csv"

    def r6_search_dir(self) -> Path:
        """{state}/r6_search/: everything the search of R6 writes (v2-s2-m1)."""
        return self.state_root / R6_SEARCH_DIR

    def r6_arrays_dir(self, key: str) -> Path:
        """{state}/r6_search/arrays/{key}/: one set of base training arrays, e.g. w182_h20."""
        return self.r6_search_dir() / "arrays" / _plain_name(key)

    def r6_model_dir(self, option: str) -> Path:
        """{state}/r6_search/models/{option}/: the checkpoint of every epoch of one training."""
        return self.r6_search_dir() / "models" / _plain_name(option)

    def r6_vectors_dir(self, option: str, epoch: int, fold: str) -> Path:
        """{state}/r6_search/vectors/{option}/epoch_{epoch}/{fold}/: R6's vectors of a week."""
        return self.r6_search_dir() / "vectors" / _plain_name(option) / f"epoch_{epoch}" / fold

    def r6_update_dir(self, option: str) -> Path:
        """{state}/r6_search/updates/{option}/: the model after each weekly fine-tune."""
        return self.r6_search_dir() / "updates" / _plain_name(option)

    def r6_update_vectors_dir(self, option: str, fold: str) -> Path:
        """{state}/r6_search/update_vectors/{option}/{fold}/: the vectors predicting `fold`."""
        return self.r6_search_dir() / "update_vectors" / _plain_name(option) / fold

    def r6_staging_dir(self, run_id: str) -> Path:
        """{state}/r6_search/.staging/{run_id}/: files of one run until they are complete."""
        return self.r6_search_dir() / STAGING_DIR / _plain_name(run_id)

    def r12_search_dir(self) -> Path:
        """{state}/r12_search/: everything the search of R12 writes (v2-s2-m2)."""
        return self.state_root / R12_SEARCH_DIR

    def r12_model_dir(self, option: str) -> Path:
        """{state}/r12_search/models/{option}/: the checkpoint of every epoch of one training."""
        return self.r12_search_dir() / "models" / _plain_name(option)

    def r12_vectors_dir(self, option: str, epoch: int, fold: str) -> Path:
        """{state}/r12_search/vectors/{option}/epoch_{epoch}/{fold}/: R12's vectors of a week."""
        return self.r12_search_dir() / "vectors" / _plain_name(option) / f"epoch_{epoch}" / fold

    def r12_update_dir(self, option: str) -> Path:
        """{state}/r12_search/updates/{option}/: the model after each weekly update."""
        return self.r12_search_dir() / "updates" / _plain_name(option)

    def r12_update_vectors_dir(self, option: str, fold: str) -> Path:
        """{state}/r12_search/update_vectors/{option}/{fold}/: the vectors predicting `fold`."""
        return self.r12_search_dir() / "update_vectors" / _plain_name(option) / fold

    def r12_staging_dir(self, run_id: str) -> Path:
        """{state}/r12_search/.staging/{run_id}/: files of one run until they are complete."""
        return self.r12_search_dir() / STAGING_DIR / _plain_name(run_id)

    def ceiling_week_dir(self, fold: str) -> Path:
        """{state}/ceiling/{fold}/: the second run of part A for one D week (v2-s2-m3)."""
        return self.state_root / "ceiling" / _plain_name(fold)

    def ceiling_channel_dir(self, fold: str, channel: str) -> Path:
        """{state}/ceiling/{fold}/{channel}/: a channel at the ceiling, one part per chunk."""
        return self.ceiling_week_dir(fold) / _plain_name(channel)

    def ceiling_material_dir(self, fold: str) -> Path:
        """{state}/ceiling/{fold}/material/: the week's signatures and labels' bands."""
        return self.ceiling_week_dir(fold) / "material"

    def ceiling_staging_dir(self, run_id: str) -> Path:
        """{state}/ceiling/.staging/{run_id}/: a run's outputs until they are committed."""
        return self.state_root / "ceiling" / STAGING_DIR / _plain_name(run_id)

    def chain_model_dir(self, chain: str, week: str) -> Path:
        """{state}/chains/{chain}/{week}/: a chain's model after its update on `week`."""
        return self.state_root / "chains" / _plain_name(chain) / _plain_name(week)

    def chains_staging_dir(self, run_id: str) -> Path:
        """{state}/chains/.staging/{run_id}/: a chain job's models until they are committed."""
        return self.state_root / "chains" / STAGING_DIR / _plain_name(run_id)

    def prerank_week_dir(self, fold: str) -> Path:
        """{state}/prerank/{fold}/: the pre-ranking outputs of one week (v2-s3-m0)."""
        return self.state_root / "prerank" / _plain_name(fold)

    def prerank_output_dir(self, fold: str, name: str) -> Path:
        """{state}/prerank/{fold}/{name}/: one output folder of a week, its record next to it."""
        return self.prerank_week_dir(fold) / _plain_name(name)

    def prerank_staging_dir(self, run_id: str) -> Path:
        """{state}/prerank/.staging/{run_id}/: a run's outputs until they are committed."""
        return self.state_root / "prerank" / STAGING_DIR / _plain_name(run_id)

    def prerank_search_dir(self, run: str, name: str) -> Path:
        """{state}/prerank_search/{run}/{name}/: one output folder of a run of v2-s3-m1."""
        return self.state_root / "prerank_search" / _plain_name(run) / _plain_name(name)

    def prerank_search_staging_dir(self, run_id: str) -> Path:
        """{state}/prerank_search/.staging/{run_id}/: a run's outputs until they are committed."""
        return self.state_root / "prerank_search" / STAGING_DIR / _plain_name(run_id)

    def ranking_output_dir(self, fold: str, name: str) -> Path:
        """{state}/ranking/{fold}/{name}/: one output of a panel week of stage 4 (v2-s4-m0)."""
        return self.state_root / "ranking" / _plain_name(fold) / _plain_name(name)

    def ranking_search_dir(self, run: str, target: str) -> Path:
        """{state}/ranking_search/{run}/{target}/: one target of a run of v2-s4-m1's search."""
        return self.state_root / "ranking_search" / _plain_name(run) / _plain_name(target)

    def ranking_search_staging_dir(self, run_id: str) -> Path:
        """{state}/ranking_search/.staging/{run_id}/: a job's outputs until they are committed."""
        return self.state_root / "ranking_search" / STAGING_DIR / _plain_name(run_id)

    def ranking_dcn_dir(self, run: str, target: str) -> Path:
        """{state}/ranking_dcn/{run}/{target}/: one target of a run of v2-s4-m2 (DCNv2)."""
        return self.state_root / "ranking_dcn" / _plain_name(run) / _plain_name(target)

    def ranking_dcn_staging_dir(self, run_id: str) -> Path:
        """{state}/ranking_dcn/.staging/{run_id}/: a job's outputs until they are committed."""
        return self.state_root / "ranking_dcn" / STAGING_DIR / _plain_name(run_id)

    def ranking_dcn_search_dir(self, run: str, target: str) -> Path:
        """{state}/ranking_dcn_search/{run}/{target}/: one target of a training of phase B."""
        return self.state_root / "ranking_dcn_search" / _plain_name(run) / _plain_name(target)

    def ranking_dcn_search_staging_dir(self, run_id: str) -> Path:
        """{state}/ranking_dcn_search/.staging/{run_id}/: phase B's outputs until committed."""
        return self.state_root / "ranking_dcn_search" / STAGING_DIR / _plain_name(run_id)

    def ranking_final_dir(self, name: str, target: str) -> Path:
        """{state}/ranking_final/{name}/{target}/: one target of an output of v2-s4-m3."""
        return self.state_root / "ranking_final" / _plain_name(name) / _plain_name(target)

    def ranking_final_staging_dir(self, run_id: str) -> Path:
        """{state}/ranking_final/.staging/{run_id}/: m3's outputs until they are committed."""
        return self.state_root / "ranking_final" / STAGING_DIR / _plain_name(run_id)

    def final_test_dir(self, kind: str, week: str) -> Path:
        """{state}/final_test/{kind}/{week}/: one week of an output of stage 5 (v2-s5-m0)."""
        return self.state_root / "final_test" / _plain_name(kind) / _plain_name(week)

    def final_test_staging_dir(self, run_id: str) -> Path:
        """{state}/final_test/.staging/{run_id}/: stage 5's outputs until they are committed."""
        return self.state_root / "final_test" / STAGING_DIR / _plain_name(run_id)

    def kaggle_submission_dir(self, folder: str) -> Path:
        """{state}/{folder}/: the two submission files of the Kaggle week (v2-s5-m2)."""
        return self.state_root / _plain_name(folder)

    def kaggle_staging_dir(self, run_id: str) -> Path:
        """{state}/kaggle/.staging/{run_id}/: m2's own outputs until they are committed."""
        return self.state_root / "kaggle" / STAGING_DIR / _plain_name(run_id)

    def ranking_staging_dir(self, run_id: str) -> Path:
        """{state}/ranking/.staging/{run_id}/: a run's outputs until they are committed."""
        return self.state_root / "ranking" / STAGING_DIR / _plain_name(run_id)

    @staticmethod
    def r6_record_file(output: Path) -> Path:
        """The record of an output folder: {folder}.json next to it, written last."""
        return output.with_name(f"{output.name}.json")

    def other_state_root(self, key: str) -> Path:
        """Another state root of the same bucket, e.g. "scratch/s1m2-cpu" (read only).

        A benchmark of the GPU profile reads the vectors the CPU profile wrote, so
        that every scoring arm scores the same vectors.

        Raises:
            ValueError: If the key is not "<folder>/<name>" with plain names.
        """
        parts = Path(key).parts
        if len(parts) != 2 or any(part in ("", ".", "..") for part in parts):
            raise ValueError(f"a state root is <folder>/<name>, got {key!r}")
        return self.state_root.parent.parent / key


def _plain_name(name: str) -> str:
    """A name that is one plain folder name.

    Raises:
        ValueError: If it holds "/", is empty, "." or "..", or starts with ".".
    """
    if "/" in name or name in ("", ".", "..") or name.startswith("."):
        raise ValueError(f"expected one plain name, got {name!r}")
    return name


def with_inputs_root(paths: RecallDiagnosisPaths, inputs_root: Path) -> RecallDiagnosisPaths:
    """The same paths with the inputs read from another folder (the local copy, v2-s1-m2).

    data_root and artifacts_root move with the inputs root, as in recall_diagnosis_paths.
    """
    data_root = inputs_root / "data"
    return replace(
        paths, inputs_root=inputs_root, data_root=data_root, artifacts_root=data_root / "bootstrap"
    )


def recall_diagnosis_paths(
    paths: ProjectPaths, environment: Mapping[str, str]
) -> RecallDiagnosisPaths:
    """The paths of the recall diagnosis, with the roots the environment gives.

    Args:
        paths: The project paths of configs/base.yaml (configs/, results/).
        environment: The environment of the process (os.environ).

    Raises:
        ValueError: If either root is missing or not an absolute path: the
            diagnosis has no default location in the repository.
    """
    roots: dict[str, Path] = {}
    for variable in (PIPELINE_INPUTS_ROOT_VARIABLE, PIPELINE_STATE_ROOT_VARIABLE):
        value = environment.get(variable, "")
        if value == "":
            raise ValueError(f"the recall diagnosis needs {variable}; it is not set")
        roots[variable] = absolute_root(variable, value)
    inputs_root = roots[PIPELINE_INPUTS_ROOT_VARIABLE]
    data_root = inputs_root / "data"
    return RecallDiagnosisPaths(
        project_root=paths.project_root,
        data_root=data_root,
        artifacts_root=data_root / "bootstrap",
        results_root=paths.results_root,
        inputs_root=inputs_root,
        state_root=roots[PIPELINE_STATE_ROOT_VARIABLE],
    )


def get_paths(base_config_file: Path = BASE_CONFIG_FILE) -> ProjectPaths:
    """Read base.yaml and return the project paths.

    Args:
        base_config_file: Path to base.yaml. Defaults to configs/base.yaml.
            Its grandparent folder (the folder that holds configs/) is used as
            the project root for resolving relative roots.

    Returns:
        ProjectPaths with absolute roots.
    """
    config = load_base_config(base_config_file)
    project_root = base_config_file.resolve().parent.parent
    return build_paths(config, project_root)
