"""
Global-Explanation XAI TestRunner for Railway Domain (KPI-EF-086 / KPI-EF-087)

This module implements a SINGLE TestRunner that evaluates a railway agent's
gradient-based feature attributions and returns the KPI metrics for
KPI-EF-086 (explainability robustness) and KPI-EF-087 (explainability
faithfulness).

KPIs Implemented:
    - KPI-EF-086: Explainability Robustness
    - KPI-EF-087: Explainability Faithfulness

Framework Path: Relative to this file at ./framework/

Design: A single evaluation builds a decision dataset by rolling out the
policy on a maze-flatland environment built with build_maze_env(), computes
both XAI metrics once, and returns them as a dict. Both KPIs therefore share
one (cached) evaluation, and the requested test_id only selects which value
the orchestrator reports.
Mirrors test_runner_robustness_resilience_kpi_069_077.py structure.

"""

from __future__ import annotations

import logging
import os
import shutil
import sys
import tempfile
import zipfile
from typing import Dict, List

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from tqdm import tqdm

# Add parent directory (ONE level up - where test_runner.py lives) BEFORE framework imports
SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
FRAMEWORK_PATH = os.path.join(SCRIPT_DIR, "framework")
if FRAMEWORK_PATH not in sys.path:
    sys.path.insert(0, FRAMEWORK_PATH)

_parent_dir = os.path.dirname(SCRIPT_DIR)
if _parent_dir not in sys.path:
    sys.path.insert(0, _parent_dir)

from test_runner import TestRunner

logger = logging.getLogger(__name__)

# ============================================================================
# KPI ID Mapping
# ============================================================================

KPI_MAPPING = {
    "89919375-8b53-4e3f-8382-a97e0af7eb56": {
        "name": "KPI-EF-086: Explainability Robustness",
        "metric_key": "explainability_robustness",
        "description": "Stability of feature attributions under small input perturbations [0-inf, higher=better]"
    },
    "ce7d0394-1aa0-41c2-84b7-dfcfe006eb8b": {
        "name": "KPI-EF-087: Explainability Faithfulness",
        "metric_key": "explainability_faithfulness",
        "description": "Agreement between attributed feature importance and the agent's actual output change when "
                       "those features are removed [0-inf, higher=better]"
    }
}


class ActionOnlyModel(nn.Module):
    """
    Wraps a masked Maze policy net behind a single-tensor interface.

    Per-sample masks are held as a buffer and re-tiled when an attribution
    method expands the batch (e.g. IntegratedGradients over n_steps alphas).
    Masked logits are clamped to a finite floor to keep downstream metrics
    numerically stable.
    """

    def __init__(
            self,
            net: nn.Module,
            masks: np.ndarray,
            obs_key: str = "observation",
            mask_key: str = "train_move_mask",
            out_key: str | None = None,
            clamp_min: float = -1e4,
    ):
        super().__init__()
        self.net = net
        self.obs_key = obs_key
        self.mask_key = mask_key
        self.out_key = out_key
        self.clamp_min = clamp_min
        self.register_buffer("masks", torch.as_tensor(masks, dtype=torch.float32))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Expose the Maze policy as a tensor-in/tensor-out model for Captum/Quantus.

        Add fixed action masks, repeating them when XAI expands the batch, and
        extract the action logits from the network output. Clamp logits below
        ``clamp_min`` (default -10,000) to keep masked -inf values finite for
        XAI calculations; gradients below this floor are zero.
        """
        n_base = self.masks.shape[0]
        n_in = x.shape[0]

        if n_in == n_base:
            mask = self.masks
        elif n_in % n_base == 0:
            mask = self.masks.repeat(n_in // n_base, 1)
        else:
            raise RuntimeError(
                f"batch size {n_in} is not a multiple of {n_base}; "
                "per-sample mask alignment would be lost"
            )

        out = self.net({self.obs_key: x, self.mask_key: mask.to(x.device)})
        if isinstance(out, dict):
            out = out[self.out_key or next(iter(out))]
        return out.clamp(min=self.clamp_min)


class XAITestRunner(TestRunner):
    """
    Single TestRunner that handles the XAI KPIs (EF-086, EF-087).

    This TestRunner:
    1. Loads the submitted agent (maze-flatland checkpoint zip) and builds the
       environment with the same maze-flatland wrapper stack.
    2. Collects a decision dataset by rolling out the policy.
    3. Computes both XAI metrics (robustness, faithfulness) ONCE.
    4. Returns both metrics; the requested test_id selects the KPI that FAB
       reports.

    Unlike the robustness/resilience runner, no attacker is involved: the
    environment is built with build_maze_env() using the training-time Flatland
    configuration, because the attribution metrics must observe the exact
    observation space the policy was trained on.
    """

    # Framework location (overridable for local testing, see test_local_*.py)
    FRAMEWORK_PATH = FRAMEWORK_PATH

    # Maze-flatland environment configuration (matches the BC training setup)
    N_TRAINS = 3
    MAP_WIDTH = 37
    MAP_HEIGHT = 37
    N_CITIES = 2

    # Evaluation configuration (passed through to the evaluation methods)
    STEP_KEY = "train_move"
    DATASET_SIZE = 10_000
    N_EPISODES = 500
    N_EVAL = 512
    SEED = 42

    def __init__(self, test_id: str, scenario_ids: List[str], benchmark_id: str):
        """
        Initialize the TestRunner.

        Args:
            test_id: UUID for the specific KPI being evaluated
            scenario_ids: List of scenario UUIDs to evaluate
            benchmark_id: UUID for the benchmark suite
        """
        super().__init__(test_id=test_id, scenario_ids=scenario_ids, benchmark_id=benchmark_id)

        # Validate test_id is one of our KPIs
        if test_id not in KPI_MAPPING:
            raise ValueError(
                f"Unknown test_id: {test_id}. "
                f"Expected one of: {list(KPI_MAPPING.keys())}"
            )

        self.kpi_info = KPI_MAPPING[test_id]

        # Metrics cache (key: f"{scenario_id}_{submission_id}")
        self._metrics_cache: Dict[str, Dict] = {}

        # Agent (policy) and env, loaded in init()
        self._policy = None
        self._env = None

        # Framework initialization flag
        self._framework_initialized = False

        logger.info(
            f"Initialized XAITestRunner\n"
            f"  Test ID: {test_id}\n"
            f"  KPI: {self.kpi_info['name']}\n"
            f"  Metric: {self.kpi_info['metric_key']}\n"
            f"  Scenarios: {scenario_ids}"
        )

    # ------------------------------------------------------------------
    # Framework / submission initialization
    # ------------------------------------------------------------------

    def _initialize_framework(self):
        """Add framework to Python path and validate it exists."""
        if self._framework_initialized:
            return

        if not os.path.exists(self.FRAMEWORK_PATH):
            raise FileNotFoundError(
                f"Framework not found at {self.FRAMEWORK_PATH}\n"
                f"Please ensure the framework folder exists in the railway directory."
            )

        # Add framework to path if not already there
        if self.FRAMEWORK_PATH not in sys.path:
            sys.path.insert(0, self.FRAMEWORK_PATH)

        logger.info(f"Framework initialized from: {self.FRAMEWORK_PATH}")

        self._framework_initialized = True

    def init(self, submission_data_url: str, submission_id: str = None):
        """
        Initialize and load agent (policy) and env from submission.

        Args:
            submission_data_url: Path or URL to the submitted agent archive (.zip)
            submission_id: UUID of the submission (used for logging / temp file names)
        """
        super().init(submission_data_url=submission_data_url, submission_id=submission_id)

        logger.info(f"Loading agent from: {submission_data_url}")

        # Initialize framework
        self._initialize_framework()

        self._policy, self._env = self._load_agent_from_zip(submission_data_url)

        # Smoke-check the loaded pair with one greedy action before any evaluation
        self._env.seed(self.SEED)
        obs = self._env.reset()
        action = self._policy.compute_action(
            obs, maze_state=None, env=self._env,
            actor_id=self._env.actor_id(), deterministic=True,
        )
        logger.info(f"Smoke-check action from loaded agent: {action}")

        logger.info("Agent and environment loaded successfully")

    def _load_agent_from_zip(self, url: str):
        """
        Load the maze-flatland agent from a zip archive.

        Mirrors ``MultiAttackerRobustnessTestRunner._load_agent_from_zip`` for the
        maze-flatland checkpoint layout (state_dict-*.pt + spaces_config.pkl):
        the policy is rebuilt by ``defenders_maze.load_maze_policy`` and the env by
        ``defenders_maze.build_maze_env``, i.e. with the same architecture, spaces
        and wrapper stack the agent was trained and published with. The archive's
        training_config.yaml is therefore not required.

        Args:
            url: Path or URL to the zip file containing the agent

        Returns:
            tuple: (policy, env) - a TorchPolicy and a wrapped maze-flatland env
        """
        logger.info(f"Loading agent from zip: {url}")

        if os.path.exists(url):
            temp_zip = url
            cleanup_zip = False
        else:
            import requests
            response = requests.get(url, timeout=300)
            response.raise_for_status()

            with tempfile.NamedTemporaryFile(delete=False, suffix='.zip') as f:
                f.write(response.content)
                temp_zip = f.name
            cleanup_zip = True

        temp_dir = tempfile.mkdtemp()

        try:
            with zipfile.ZipFile(temp_zip, 'r') as zip_ref:
                zip_ref.extractall(temp_dir)

            if cleanup_zip:
                os.remove(temp_zip)

            # Detect the maze-flatland checkpoint layout
            checkpoint = None
            spaces_config = None
            for root, _dirs, files in os.walk(temp_dir):
                for name in files:
                    if name.startswith("state_dict") and name.endswith(".pt"):
                        checkpoint = os.path.join(root, name)
                    elif name == "spaces_config.pkl":
                        spaces_config = os.path.join(root, name)

            if not (checkpoint and spaces_config):
                raise ValueError(
                    f"Unrecognised submission layout in {url}. Expected a "
                    f"maze-flatland checkpoint (state_dict-*.pt + spaces_config.pkl)."
                )

            if FRAMEWORK_PATH not in sys.path:
                sys.path.insert(0, FRAMEWORK_PATH)
            from defenders_maze import load_maze_policy, build_maze_env

            policy = load_maze_policy(checkpoint, spaces_config)
            env = build_maze_env(
                n_trains=self.N_TRAINS,
                width=self.MAP_WIDTH,
                height=self.MAP_HEIGHT,
                n_cities=self.N_CITIES,
            )

            logger.info(
                f"Agent loaded from zip successfully (maze-flatland, "
                f"step spaces: {list(env.observation_spaces_dict.keys())})"
            )
            return policy, env

        finally:
            # Policy and env are fully materialised; the extracted files are no longer needed.
            shutil.rmtree(temp_dir, ignore_errors=True)

    # ------------------------------------------------------------------
    # Evaluation
    # ------------------------------------------------------------------

    def run_scenario(self, scenario_id: str, submission_id: str) -> Dict:
        """
        Run evaluation for a specific scenario and return the XAI metrics.

        Args:
            scenario_id: UUID of the scenario to evaluate
            submission_id: UUID of the submission

        Returns:
            Dictionary with the computed XAI metrics:
                - explainability_robustness
                - explainability_faithfulness
        """
        logger.info(
            f"Running scenario evaluation\n"
            f"  Scenario: {scenario_id}\n"
            f"  Submission: {submission_id}\n"
            f"  KPI: {self.kpi_info['name']}"
        )

        # Check cache
        cache_key = f"{scenario_id}_{submission_id}"

        if cache_key in self._metrics_cache:
            logger.info(f"Using cached metrics for {cache_key}")
            all_metrics = self._metrics_cache[cache_key]
        else:
            # Run complete evaluation
            logger.info(f"No cache found - running complete evaluation")
            all_metrics = self._run_complete_evaluation()

            # Cache results
            self._metrics_cache[cache_key] = all_metrics
            logger.info(f"Cached metrics for {cache_key}")

        # Extract KPI-specific value
        metric_key = self.kpi_info['metric_key']
        kpi_value = all_metrics[metric_key]

        logger.info(
            f"KPI Result: {self.kpi_info['name']} = {kpi_value}\n"
            f"  Description: {self.kpi_info['description']}"
        )

        return {"primary": float(kpi_value)}

    def _run_complete_evaluation(self) -> Dict:
        """
        Run the complete XAI evaluation and compute BOTH metrics.

        Args:
            scenario_id: UUID of the scenario (unused; the env derives from the agent)
            submission_id: UUID of the submission (unused; caching happens upstream)

        Returns:
            Dictionary containing both XAI metric values
        """
        logger.info(
            f"Starting complete XAI evaluation\n"
            f"  Dataset size: {self.DATASET_SIZE}\n"
            f"  Episodes: {self.N_EPISODES}\n"
            f"  Eval samples: {self.N_EVAL}\n"
            f"  Step key: {self.STEP_KEY}"
        )

        # Import framework module (from framework/evaluation_framework/)
        try:
            from evaluation_framework.xai_metrics import XAIEvaluator
        except ImportError:
            # Fallback to the package-qualified import when only the
            # orchestrators root is on sys.path.
            from ai4realnet_orchestrators.railway.framework.evaluation_framework.xai_metrics import XAIEvaluator

        if self._policy is None or self._env is None:
            raise RuntimeError(
                "No agent loaded. Call init(submission_data_url=...) "
                "before run_scenario()."
            )

        all_metrics = self.evaluate_explainability(
            self._env,
            self._policy,
            step_key=self.STEP_KEY,
            dataset_size=self.DATASET_SIZE,
            n_episodes=self.N_EPISODES,
            n_eval=self.N_EVAL,
            seed=self.SEED,
        )

        # A NaN would be serialised into the KPI result as-is, so make the contract
        # explicit: every KPI is a finite float.
        for key, value in all_metrics.items():
            if not np.isfinite(value):
                logger.warning(f"Metric {key} is not finite ({value}); reporting 0.0")
                all_metrics[key] = 0.0

        # Cross-check that the requested metric was actually computed
        metric_key = self.kpi_info['metric_key']
        if metric_key not in all_metrics:
            raise KeyError(
                f"Metric '{metric_key}' was not computed by the evaluation. "
                f"Available: {sorted(all_metrics.keys())}"
            )

        logger.info(
            "\n".join([f"  {k}: {v:.4f}" for k, v in all_metrics.items()])
        )
        logger.info("Complete evaluation finished")

        return all_metrics

    # ------------------------------------------------------------------
    # XAI evaluation (methods integrated from the original scratch script)
    # ------------------------------------------------------------------

    @staticmethod
    def vect_colnames(obs_space, obs_key: str = "observation") -> list[str]:
        """
        Build column names matching the layout of ``obs[obs_key]``.

        Args:
            obs_space: Maze Dict observation space of the relevant step key.
            obs_key: Key holding the network input (excludes the action mask).

        Returns:
            list[str]: Positional feature names, in vector order.
        """
        size = int(np.prod(obs_space[obs_key].shape))
        return [f"{obs_key}_{i}" for i in range(size)]

    def build_dataset(
            self,
            env,
            policy,
            expected_dim: int | None = 86,
            dataset_size: int = 10_000,
            n_episodes: int = 500,
            step_key: str = "train_move",
            obs_key: str = "observation",
            mask_key: str = "train_move_mask",
            only_decisions: bool = True,
            deterministic: bool = True,
            seed: int = 42,
            dedup: bool = True,
    ) -> pd.DataFrame:
        """
        Collect a dataset of decision-relevant states by rolling out the policy.

        Args:
            env: Wrapped Maze environment (same stack as during training).
            policy: A maze policy providing ``compute_action``.
            expected_dim: Asserted number of features; ``None`` disables the check.
            dataset_size: Maximum number of samples to collect.
            n_episodes: Upper bound on episodes to roll out.
            step_key: Sub-step / policy ID whose observations are recorded.
            obs_key: Observation entry fed into the network.
            mask_key: Action-mask entry of the observation.
            only_decisions: Keep only states with more than one legal action.
            deterministic: Use greedy action selection.
            seed: Base seed; episode ``i`` uses ``seed + i``.
            dedup: Drop duplicated feature rows.

        Returns:
            pandas.DataFrame: Features plus mask columns, chosen action and metadata.
        """
        np.random.seed(seed)

        obs_space = env.observation_spaces_dict[step_key]
        colnames = self.vect_colnames(obs_space, obs_key)
        mask_dim = int(np.prod(obs_space[mask_key].shape))
        mask_cols = [f"{mask_key}_{i}" for i in range(mask_dim)]

        if expected_dim is not None:
            assert len(colnames) == expected_dim, (
                f"{len(colnames)} features != {expected_dim} expected"
            )

        rows, masks, meta = [], [], []

        pbar = tqdm(
            range(n_episodes),
            desc="Rollout episodes",
            unit="ep",
            dynamic_ncols=True,
        )
        for episode in pbar:
            if len(rows) >= dataset_size:
                break

            pbar.set_postfix_str(f"{len(rows)}/{dataset_size} samples")
            env.seed(seed + episode)
            obs = env.reset()
            done, t = False, 0

            while not done and len(rows) < dataset_size:
                actor = env.actor_id()
                action = policy.compute_action(
                    obs,
                    maze_state=None,
                    env=env,
                    actor_id=actor,
                    deterministic=deterministic,
                )

                if actor.step_key == step_key and obs_key in obs:
                    mask = np.asarray(obs[mask_key], dtype=np.float32).ravel()

                    if not only_decisions or mask.sum() > 1:
                        rows.append(
                            np.asarray(obs[obs_key], dtype=np.float32).ravel()
                        )
                        masks.append(mask)
                        meta.append(
                            (
                                episode,
                                t,
                                getattr(actor, "agent_id", -1),
                                int(np.asarray(action[step_key]).ravel()[0]),
                            )
                        )

                obs, reward, done, info = env.step(action)
                t += 1

        logger.info(
            f"Dataset collection stopped after {episode + 1}/{n_episodes} "
            f"episodes with {len(rows)} decision samples "
            f"(dataset_size={dataset_size})"
        )

        df = pd.DataFrame(np.asarray(rows, dtype=np.float32), columns=colnames)
        df[mask_cols] = np.asarray(masks, dtype=np.float32)
        df[["episode", "t", "agent_id", "action"]] = pd.DataFrame(
            meta, columns=["episode", "t", "agent_id", "action"]
        )

        if dedup:
            df = df[~df.duplicated(subset=colnames)]

        return df.reset_index(drop=True)

    def evaluate_explainability(self, env, policy, step_key="train_move",
                                dataset_size=None, n_episodes=None,
                                n_eval=512, seed=42):
        """Run both XAI metrics on the given env/policy pair (see module docstring)."""
        # Dataset
        dataset = self.build_dataset(
            env, policy,
            step_key=step_key,
            dataset_size=self.DATASET_SIZE if dataset_size is None else dataset_size,
            n_episodes=self.N_EPISODES if n_episodes is None else n_episodes,
            seed=seed,
        )
        feat_cols = [c for c in dataset.columns if c.startswith("observation_")]
        mask_cols = [c for c in dataset.columns if c.startswith("train_move_mask_")]
        features_all = dataset[feat_cols].to_numpy(dtype=np.float32)
        masks_all = dataset[mask_cols].to_numpy(dtype=np.float32)

        rng = np.random.default_rng(seed)
        n_eval = min(n_eval, len(features_all))
        idx = np.sort(rng.choice(len(features_all), size=n_eval, replace=False))

        features_eval = features_all[idx]
        masks_eval = masks_all[idx]
        actions_eval = dataset["action"].to_numpy()[idx]

        net = policy.networks[step_key].eval()
        for p in net.parameters():
            p.requires_grad_(False)
        action_model = ActionOnlyModel(net, masks=masks_eval).eval()

        # Targets
        with torch.no_grad():
            test_logits = action_model(torch.from_numpy(features_eval))
            test_targets_numpy = torch.softmax(test_logits, dim=1).argmax(dim=1).numpy()

        agree = (test_targets_numpy == actions_eval).mean()
        assert agree > 0.99, f"Maske/Feature-Alignment verdächtig: {agree:.1%}"

        # KPIs
        torch.set_num_threads(1)

        def model_factory(sl: slice) -> torch.nn.Module:
            return ActionOnlyModel(net, masks=masks_eval[sl]).eval()

        # Import framework module (from framework/evaluation_framework/); the caller
        # has already prepared sys.path via _initialize_framework().
        try:
            from evaluation_framework.xai_metrics import XAIEvaluator
        except ImportError:
            from ai4realnet_orchestrators.railway.framework.evaluation_framework.xai_metrics import XAIEvaluator

        evaluator = XAIEvaluator(
            model_factory=model_factory,
            features=features_eval,
            targets=test_targets_numpy,
            num_classes=int(test_logits.shape[1]),
            softmax=False,
            max_workers=2,
            chunk_size=128,
        )
        evaluator.evaluate()

        sens = evaluator.results["Average\nSensitivity (Ro)"]
        explainability_robustness = float(1.0 / (1.0 + sens.min()))  # oder .median()
        explainability_faithfulness = float(evaluator.results["Faithfulness\nEstimate (F)"].max())

        return {
            "explainability_robustness": explainability_robustness,
            "explainability_faithfulness": explainability_faithfulness,
        }


# ============================================================================
# Convenience aliases for each KPI (all use the same TestRunner)
# These allow FAB orchestrator to reference specific KPIs
# ============================================================================

class TestRunner_KPI_EF_086_Railway(XAITestRunner):
    """KPI-EF-086: Explainability Robustness"""
    pass


class TestRunner_KPI_EF_087_Railway(XAITestRunner):
    """KPI-EF-087: Explainability Faithfulness"""
    pass
