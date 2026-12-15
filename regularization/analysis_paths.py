"""Where the cocktail dataset is, for the parts of the study that still use it (the simulations' predictors, until they
move to the Alice dataset; the Alice dataset itself: alice.py). Worked out from the repo's location as the rest of the repo does
(analysis/experiment.py DATA_ROOT): the dataset sits in ../dataset/cocktail next to the repo.

- predictors: read from the main dataset (bids/derivatives/predictors), never written.
- everything written goes into the side-experiment copy of the dataset (bids_unfreeze, made by
  cluster/make_unfreeze_root.sh), under derivatives/<reg_parameters.RESULTS_FOLDER>, so the main analysis is never touched.
"""
import os
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent.parent
MAIN_ROOT = REPO_ROOT.parent / 'dataset' / 'cocktail' / 'bids'


def predictor_dir() -> Path:
    return MAIN_ROOT / 'derivatives' / 'predictors'


def dataset_copy() -> Path:
    return Path(os.environ.get('REG_ROOT', f'{MAIN_ROOT}_unfreeze'))


def import_analysis():
    """analysis/experiment.py and analysis/parameters.py, imported from inside analysis/ (experiment.py reads its
    electrode layout, biosemi64mod.txt, from the current folder when it is imported). Returns (experiment, parameters)."""
    import contextlib
    import sys
    folder = REPO_ROOT / 'analysis'
    if str(folder) not in sys.path:
        sys.path.insert(0, str(folder))
    os.environ.setdefault('COCKTAIL_RESULTS', 'remote')  # read-only: experiment.py builds no pipeline of its own
    with contextlib.chdir(folder):
        import experiment
        import parameters
    return experiment, parameters
