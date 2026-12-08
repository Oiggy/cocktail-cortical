"""Reading the regularization study's results in the notebooks, from the cluster, into memory only.

- In the cluster's JupyterHub: straight from the cluster's disk.
- On the Mac (VS Code): over the SSH connection that cluster/connect.sh opens (one Duo login), the same connection
  the main notebooks use. Nothing is written to the Mac.
"""
from __future__ import annotations

import pickle
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import reg_parameters as P  # noqa: E402
from analysis_paths import import_analysis  # noqa: E402

ex, A = import_analysis()  # parameters.py also configures the cluster connection settings

# the results folder, relative to the home folder on the cluster (from parameters.CLUSTER_RESULTS)
CLUSTER_FOLDER = A.CLUSTER_RESULTS.replace('/bids/derivatives/results', f'/bids_unfreeze/derivatives/{P.RESULTS_FOLDER}')


def load_summary(stage: str) -> dict:
    """The summary of one stage ('simulations' or 'real'), written by summarize.py on the cluster: a dict of pandas
    tables ('fits', 'summary', and for 'real' also 'reliability' and 'tests')."""
    name = f'{stage}_summary.pickle'
    local = Path.home() / CLUSTER_FOLDER / name
    if local.exists():  # on the cluster
        return pickle.loads(local.read_bytes())
    proc = ex._cluster(f"cat {CLUSTER_FOLDER}/{name}")
    if proc.returncode:
        raise FileNotFoundError(f"No {name} on the cluster yet ({CLUSTER_FOLDER}): run regularization/cluster/launch.sh "
                                f"{stage} there, and wait for its summary job. {proc.stderr.decode().strip()}")
    return pickle.loads(proc.stdout)


def jobs() -> str:
    "This study's jobs on the cluster (names reg-*), as squeue lists them"
    return ex._cluster("squeue -u $USER --name=reg-sim,reg-summary,reg-real").stdout.decode()
