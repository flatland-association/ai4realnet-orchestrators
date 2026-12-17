"""
Local Test Script for the XAI Framework (Railway, KPI-EF-086 / KPI-EF-087)
=========================================================================

Runs the XAI evaluation framework LOCALLY without the FAB orchestrator.
Use for development, debugging, and testing agents before submission.

Usage:
    python test_local_xai_kpis_086_087.py

    # or pick a KPI:
    python test_local_xai_kpis_086_087.py --kpi KPI-EF-087

    # or evaluate a different submission instead of the bundled test agent:
    python test_local_xai_kpis_086_087.py --agent path/to/agent.zip

    # quick smoke test with fewer rollouts/attribution samples:
    python test_local_xai_kpis_086_087.py --n-episodes 40 --n-eval 64

Agent format accepted by --agent:
    *.zip  a maze-flatland checkpoint export (state_dict-*.pt +
           spaces_config.pkl)

Note:
    This bypasses Celery/RabbitMQ orchestration. For production, use FAB.

"""

import argparse
import logging
import os
import sys
import warnings

warnings.filterwarnings("ignore", category=FutureWarning)
warnings.filterwarnings("ignore")
os.environ["KMP_WARNINGS"] = "0"

# ============================================================
# PATH SETUP - Must be done BEFORE any framework imports
# ============================================================

# Get the directory where this script lives (railway folder)
SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
RAILWAY_DIR = SCRIPT_DIR
FRAMEWORK_DIR = os.path.join(SCRIPT_DIR, "framework")
ORCHESTRATORS_DIR = os.path.dirname(SCRIPT_DIR)   # ai4realnet_orchestrators
PARENT_DIR = os.path.dirname(ORCHESTRATORS_DIR)   # ai4realnet-orchestrators

# Add paths for imports
sys.path.insert(0, PARENT_DIR)          # For ai4realnet_orchestrators package
sys.path.insert(0, ORCHESTRATORS_DIR)   # For base test_runner
sys.path.insert(0, RAILWAY_DIR)         # For the test runner module
sys.path.insert(0, FRAMEWORK_DIR)       # For evaluation_framework, etc.

INVOCATION_DIR = os.getcwd()

# Change working directory to framework so relative paths work
os.chdir(FRAMEWORK_DIR)

# ============================================================
# NOW we can import (paths are set up)
# ============================================================

from test_runner_xai_kpis_086_087 import (  # noqa: E402
    KPI_MAPPING,
    XAITestRunner,
)

# KPI label -> (test_id, scenario_id, benchmark_id)
#
# There is no FAB benchmark config for the XAI KPIs in this repo yet, so the
# scenario_id / benchmark_id entries are placeholders. They only flow through
# caching/logging here; the XAI evaluation derives env and policy from the
# agent itself.
PLACEHOLDER_BENCHMARK = "00000000-0000-0000-0000-000000000000"

KPI_SCENARIOS = {
    "KPI-EF-086": ("89919375-8b53-4e3f-8382-a97e0af7eb56",
                   "ef-086-local-scenario", PLACEHOLDER_BENCHMARK),
    "KPI-EF-087": ("ce7d0394-1aa0-41c2-84b7-dfcfe006eb8b",
                   "ef-087-local-scenario", PLACEHOLDER_BENCHMARK),
}

DEFAULT_AGENT = os.path.join(FRAMEWORK_DIR, "agent.zip")


def main():
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--kpi", default="KPI-EF-086", choices=sorted(KPI_SCENARIOS),
                        help="Which KPI to report (default: KPI-EF-086)")
    parser.add_argument("--agent", default=DEFAULT_AGENT,
                        help=f"Path to a .zip submission (default: the bundled test agent)")
    parser.add_argument("--n-episodes", type=int, default=None,
                        help="Episodes for the rollout dataset "
                             "(default: runner's N_EPISODES; production scale)")
    parser.add_argument("--dataset-size", type=int, default=None,
                        help="Maximum rollout samples to collect "
                             "(default: runner's DATASET_SIZE)")
    parser.add_argument("--n-eval", type=int, default=None,
                        help="Attribution samples subset (default: runner's N_EVAL)")
    parser.add_argument("--seed", type=int, default=None,
                        help="Base seed (default: runner's SEED)")
    args = parser.parse_args()

    logging.basicConfig(
        level=logging.INFO,
        format="%(levelname)s %(name)s: %(message)s",
    )

    test_id, scenario_id, benchmark_id = KPI_SCENARIOS[args.kpi]

    print("=" * 60)
    print("LOCAL TEST - FAB TestRunner (Railway, XAI KPIs)")
    print("=" * 60)
    print(f"Working directory: {os.getcwd()}")
    print(f"Framework directory: {FRAMEWORK_DIR}")

    runner = XAITestRunner(
        test_id=test_id,
        scenario_ids=[scenario_id],
        benchmark_id=benchmark_id,
    )

    # OVERRIDE framework path for local testing
    runner.FRAMEWORK_PATH = FRAMEWORK_DIR
    # Optional overrides for a quicker local run
    if args.n_episodes is not None:
        runner.N_EPISODES = args.n_episodes
    if args.dataset_size is not None:
        runner.DATASET_SIZE = args.dataset_size
    if args.n_eval is not None:
        runner.N_EVAL = args.n_eval
    if args.seed is not None:
        runner.SEED = args.seed

    print(f"[OK] TestRunner initialized")
    print(f"   KPI: {runner.kpi_info['name']}")
    print(f"   Framework: {runner.FRAMEWORK_PATH}")
    print(f"   Dataset size / episodes: {runner.DATASET_SIZE} / {runner.N_EPISODES}")
    print(f"   Eval samples: {runner.N_EVAL}  Seed: {runner.SEED}")

    agent_path = args.agent
    if agent_path is not None:
        agent_path = (agent_path if os.path.isabs(agent_path)
                      else os.path.join(INVOCATION_DIR, agent_path))
        agent_path = os.path.normpath(agent_path)
        if not os.path.exists(agent_path):
            fallback = os.path.normpath(os.path.join(FRAMEWORK_DIR, args.agent))
            if os.path.exists(fallback):
                agent_path = fallback
        print(f"\n[AGENT] {agent_path}")
        print(f"   Exists: {os.path.exists(agent_path)}")
        if not os.path.exists(agent_path):
            print("   -> file not found, aborting")
            return 1

    try:
        print(f"\n[..] Initializing framework...")
        runner._initialize_framework()
        print("[OK] Framework initialized!")

        print(f"\n[..] Loading agent (policy + env from agent.zip)...")
        runner.init(submission_data_url=agent_path, submission_id="local-test-001")
        print("[OK] Agent and env loaded!")

        print("\n[..] Running evaluation (this may take a while)...")
        result = runner.run_scenario(
            scenario_id=scenario_id,
            submission_id="local-test-001",
        )

        print("\n" + "=" * 60)
        print("[OK] EVALUATION COMPLETE!")
        print("=" * 60)
        print("-" * 60)
        all_metrics = runner._metrics_cache[f"{scenario_id}_local-test-001"]
        for uuid, info in KPI_MAPPING.items():
            value = all_metrics[info["metric_key"]]
            print(f"  {info['name']:<52} {value:>10.4f}")
        print("-" * 60)

        return 0

    except Exception as e:
        print(f"\n[FAIL] Error: {e}")
        import traceback
        traceback.print_exc()
        return 1


if __name__ == "__main__":
    sys.exit(main())
