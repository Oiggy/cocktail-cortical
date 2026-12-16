"""Running the regularization study on the cluster from a notebook (or a terminal) on the Mac, and reading its
results, the way the notebooks in analysis/ do. Nothing is computed or saved on the Mac.

- On the Mac (VS Code): everything goes over the SSH connection that cluster/connect.sh opens (one Duo login), the
  same connection the analysis notebooks use. Before submitting, the cluster's copy of the repo is updated from
  GitHub's main branch, so commit and push changes first (it refuses otherwise).
- In the cluster's JupyterHub: the same functions run there directly, with the cluster's copy of the repo as it is.

In a notebook:
    check_results('simulations')    # all there: carries on. Missing: submits the jobs, waits, carries on.
    d = load_summary('simulations')

From a terminal on the Mac, in the repo root (after bash cluster/connect.sh):
    python regularization/reg_results.py check               # set up the cluster side and check it; submits nothing
    python regularization/reg_results.py run simulations     # as check_results('simulations'), waiting
    python regularization/reg_results.py run real
    python regularization/reg_results.py status              # progress of both stages and the jobs
    python regularization/reg_results.py log [JOB]           # end of the latest (or a given) job's log
    python regularization/reg_results.py language            # make sure the cohort predictors are current; report
"""
from __future__ import annotations

import json
import pickle
import re
import shlex
import subprocess
import sys
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import reg_parameters as P  # noqa: E402
from analysis_paths import import_analysis  # noqa: E402

ex, A = import_analysis()  # parameters.py also configures the cluster connection settings
if A.ON_CLUSTER:  # the cluster's own copy of the repo (JupyterHub there): run commands there directly, not over SSH
    ex.configure_analysis(results_mode='cluster')
ResultsNotReady = ex.ResultsNotReady

# On the cluster, relative to the home folder (from analysis/parameters.py CLUSTER_RESULTS and CLUSTER_REPO)
MAIN_DATASET = A.CLUSTER_RESULTS.replace('/derivatives/results', '')
# The Alice dataset sits next to the cocktail one on the cluster (dataset/alice; regularization/alice.py)
ALICE_DATASET = MAIN_DATASET.rsplit('/cocktail', 1)[0] + '/alice'
CLUSTER_FOLDER = f"{ALICE_DATASET}/derivatives/{P.RESULTS_FOLDER}"
STAGES = ('simulations', 'real')
JOB_NAMES = 'reg-sim,reg-summary,reg-real,reg-pred,reg-lang'
MAX_ROUNDS = 5  # resubmissions within one check_results() while each round saves more results (e.g. after a TIMEOUT)


# --- Talking to the cluster ---

def _run(command: str) -> subprocess.CompletedProcess:
    "A shell command on the cluster (a login shell, so sbatch and squeue are found)"
    return ex._cluster(f"bash -lc {shlex.quote(command)}")


def _text(proc: subprocess.CompletedProcess) -> str:
    return (proc.stdout.decode() + proc.stderr.decode()).rstrip()


def _in_repo(command: str, update: bool) -> subprocess.CompletedProcess:
    "Run `command` in the cluster's copy of the repo, first updating it from GitHub when called from the Mac"
    pull = 'git pull --no-rebase --no-edit origin main && ' if update and not ex._on_cluster() else ''
    return _run(f"cd {shlex.quote(A.CLUSTER_REPO)} && {pull}{command}")


def _unpushed_changes() -> str | None:
    "Changes on this computer to the code the cluster would run, that are not on GitHub"
    if ex._on_cluster():
        return None
    repo = HERE.parent
    try:
        status = subprocess.run(['git', '-C', str(repo), 'status', '--porcelain', '--', 'regularization', 'analysis/experiment.py',
                                 'analysis/parameters.py', 'predictors', 'cluster'], capture_output=True, text=True, timeout=30)
        ahead = subprocess.run(['git', '-C', str(repo), 'rev-list', '--count', '@{u}..HEAD'],
                               capture_output=True, text=True, timeout=30)
    except (OSError, subprocess.SubprocessError):
        return None
    problems = []
    changed = sorted({line[3:] for line in status.stdout.splitlines() if not line[3:].endswith('.ipynb')})
    if status.returncode == 0 and changed:
        problems.append(f"uncommitted changes to {', '.join(changed)}")
    if ahead.returncode == 0 and ahead.stdout.strip() not in ('', '0'):
        problems.append(f"{ahead.stdout.strip()} commit(s) not pushed to GitHub")
    return ' and '.join(problems) or None


# --- Progress of a stage ---

def _expected(stage: str, n_subjects: int, n_levels: int) -> int:
    """How many saved results a complete stage has. For the real data: the model levels x strategies x subjects."""
    if stage == 'simulations':
        from run_simulations import cases
        return sum(case['n_subjects'] for case in cases().values()) * len(P.STRATEGIES)
    return n_levels * len(P.STRATEGIES) * n_subjects


def _state(stage: str) -> dict:
    "Saved results of a stage on the cluster, how many a complete stage has, and whether its summary is up to date"
    folder = shlex.quote(CLUSTER_FOLDER)
    summary = f"{folder}/{stage}_summary.pickle"
    parts = f"{folder}/real" if stage == 'real' else f"{folder}/simulations"
    command = (
        f"n=$(find {parts} -name '*.pickle' 2>/dev/null | wc -l); "
        # the subjects in the Alice dataset, and the real-data levels whose predictors are made
        f"s=$(ls -d {shlex.quote(ALICE_DATASET)}/eeg/S* 2>/dev/null | wc -l); "
        f"l={len(P.LEVELS)}; "
        f"if [ -f {summary} ] && [ -z \"$(find {parts} -name '*.pickle' -newer {summary} 2>/dev/null | head -1)\" ]; "
        f"then f=1; else f=0; fi; echo $n $s $f $l")
    out = _run(command).stdout.decode().split()
    saved, n_subjects, fresh, n_levels = (int(x) for x in out[-4:])
    return {'saved': saved, 'expected': _expected(stage, n_subjects, n_levels), 'summary_fresh': bool(fresh)}


def status() -> None:
    "Progress of both stages, and this study's jobs on the cluster"
    for stage in STAGES:
        s = _state(stage)
        summary = 'up to date' if s['summary_fresh'] else 'not made yet, or older than some results'
        print(f"{stage:12s} {s['saved']} of {s['expected']} results saved; summary {summary}")
    print(jobs())


def jobs() -> str:
    "This study's jobs on the cluster (PD = waiting, R = running); none listed = none running"
    return _text(_run(f"squeue -u $USER --name={JOB_NAMES}")) or 'No jobs.'


def log(job: int | str | None = None, lines: int = 40) -> str:
    "The end of a job's log in cluster/runs/ (reg-*), the latest one's by default"
    pattern = f"reg-*{int(job)}*.out" if job else "reg-*.out"
    command = (f"cd {shlex.quote(A.CLUSTER_REPO)}/cluster/runs && f=$(ls -t {pattern} 2>/dev/null | head -1); "
               f"if [ -n \"$f\" ]; then echo \"== $f\"; tail -n {int(lines)} \"$f\"; else echo 'No job log found.'; fi")
    return _text(_run(command))


# --- Requests: which jobs were submitted for a stage, and how far it was then ---

def _record(stage: str, write: dict | None = None) -> dict | None:
    path = shlex.quote(f"{CLUSTER_FOLDER}/requests/{stage}.json")
    if write is not None:
        _run(f"mkdir -p \"$(dirname {path})\" && printf %s {shlex.quote(json.dumps(write))} > {path}")
        return None
    out = _run(f"cat {path} 2>/dev/null; true").stdout.decode().strip()
    return json.loads(out) if out else None


def _active(job_ids: list[str]) -> list[tuple[str, str]]:
    "(ID, state) of those jobs still waiting or running"
    if not job_ids:
        return []
    out = _run(f"squeue -h -j {','.join(job_ids)} -o '%i %T' 2>/dev/null; true").stdout.decode()
    return [tuple(line.split()[:2]) for line in out.splitlines() if len(line.split()) >= 2]


def _job_states(job_ids: list[str]) -> str:
    out = _run(f"sacct -n -X -j {','.join(job_ids)} -o JobID,State 2>/dev/null; true").stdout.decode()
    return ', '.join(' '.join(line.split()) for line in out.splitlines() if line.strip()) or 'unknown'


# --- Submitting and waiting ---

def check(update: bool = True) -> None:
    """Set up and check the cluster side of the study without submitting anything: the environment with the
    eelbrain build (made if missing, a few minutes), the predictors, the dataset copy, the ROI and the pipeline."""
    _refuse_unpushed('check the cluster side')
    print("Checking on the cluster (the first time this also builds the environment, a few minutes) ...")
    proc = _in_repo('bash regularization/cluster/launch.sh check', update)
    print(_text(proc)[-3000:])
    if proc.returncode:
        raise ResultsNotReady("The check failed on the cluster (above). Send this to Claude.")
    print("Cluster side ready.")


def submit(stage: str, update: bool = True) -> list[str]:
    """Submit the jobs of a stage ('simulations', 'real', 'language' to remake the cohort model and the predictors
    from it, or 'summary-<stage>' for the summary alone). From the Mac,
    first updates the cluster's copy of the repo from GitHub. Returns the job IDs."""
    _refuse_unpushed(f'submit {stage}')
    proc = _in_repo(f'bash regularization/cluster/launch.sh {shlex.quote(stage)}', update)
    out = _text(proc)
    ids = re.findall(r'Submitted [^:]*: job (\d+)', out)
    if proc.returncode or not ids:
        raise ResultsNotReady(f"Submitting {stage} on the cluster failed:\n{out[-3000:]}\n\nSend this to Claude.")
    for line in out.splitlines():
        if line.startswith(('Submitted', 'check OK')):
            print(line)
    return ids


def _refuse_unpushed(what: str) -> None:
    unpushed = _unpushed_changes()
    if unpushed:
        raise ResultsNotReady(
            f"Not able to {what}: this computer has {unpushed}. The cluster runs the code on GitHub, so it would use "
            f"the old version. Commit and push them (GitHub Desktop), then run this again.")


PY = '../micromamba/envs/cocktail-cortical-unfreeze/bin/python'  # on the cluster, relative to its copy of the repo


def language_report(update: bool = False) -> None:
    """How the cohort predictors came out (regularization/alice_language.py report): the MFA alignment against the
    dataset's word onsets, the first-token approximation against exact GPT-2, GPT-2 surprisal against the dataset's
    surprisal columns and word frequency, and the words the alignment places far from the dataset"""
    print(_text(_in_repo(f'{PY} regularization/alice_language.py report', update)))


def check_language(update: bool = True, wait: bool = True, poll: int = 60) -> None:
    """Make sure the cohort predictors (phoneme timings, cohort model, GPT-2 word surprisal) are made with the current
    code: if they are missing, or regularization/alice_language.py changed after they were made, submits the language
    job (rebuilding its environment on the login node first if needed, 10-20 min) and waits for it. Then prints the
    language report. check_results() runs this first, so the simulations and real fits always use current predictors."""
    _refuse_unpushed('check the cohort predictors')
    table = f'$HOME/{ALICE_DATASET}/derivatives/alignment/cohort.csv'
    proc = _in_repo(f'if [ ! -f "{table}" ] || [ regularization/alice_language.py -nt "{table}" ]; then echo remake; '
                    f'else echo current; fi', update)
    if proc.stdout.decode().split()[-1:] != ['current']:
        running = _text(_run("squeue -h -u $USER --name=reg-lang -o %i")).split()
        if running:
            ids = running
            print(f"Cohort predictors: being made again by language job {', '.join(ids)}.")
        else:
            print("Cohort predictors: missing, or their code changed since they were made; making them again (the "
                  "first time this also rebuilds the language environment on the login node, 10-20 min) ...")
            ids = submit('language', update=False)
        if not wait:
            raise ResultsNotReady(f"Language job {ids[0]} is on the cluster. Run this again once it has finished.")
        _wait(ids, poll)
        for _ in range(6):  # the job record can lag a few seconds behind the job's end
            states = _job_states(ids)
            if any(word in states for word in ('COMPLETED', 'FAILED', 'CANCELLED', 'TIMEOUT', 'OUT_OF_ME')):
                break
            time.sleep(10)
        if 'COMPLETED' not in states:
            raise ResultsNotReady(f"The language job ended as {states}. End of its log:\n\n{log(ids[0], 40)}\n\n"
                                  f"Send this to Claude.")
        print(f"Language job {ids[0]} finished.")
    else:
        print("Cohort predictors: made with the current code.")
    language_report()


def remove_stale(stage: str) -> None:
    "Remove a stage's saved fits made with older predictors (regularization/alice.py remove-stale), to be fitted again"
    proc = _in_repo(f'{PY} regularization/alice.py remove-stale {shlex.quote(stage)} 2>&1 | grep -v -i warning', False)
    print(_text(proc).splitlines()[-1] if _text(proc) else f"{stage}: could not check for stale fits")


def quota() -> None:
    "The project folder's use of space and number of files on the cluster (the file limit stopped jobs once)"
    print(_text(_run("diskusage_report 2>/dev/null | grep -E 'Description|project'")))


def check_results(stage: str, wait: bool = True, poll: int = 120) -> None:
    """Make sure a stage's results ('simulations' or 'real') are complete on the cluster with an up-to-date summary,
    computing what is missing; the notebook then reads them with load_summary(stage).

    First the cohort predictors are checked (check_language: remade and waited for if their code changed), and fits
    made with older predictors are removed so they are fitted again (remove_stale).

    All there: says so. Otherwise submits the jobs (or joins the ones already running), and with wait=True waits,
    printing a line whenever their state changes, until the summary is ready. If a round of jobs ends with results
    still missing but more saved than before (e.g. it hit its time limit), it submits again, up to MAX_ROUNDS times.
    If a round saves nothing new, it stops with the end of the log. With wait=False it submits and stops; run it
    again later (the laptop can be closed meanwhile; the cluster emails when jobs end)."""
    if stage not in STAGES:
        raise ValueError(f"stage={stage!r}; use one of {STAGES}")
    check_language(wait=wait)  # the cohort predictors first, made again if their code changed
    remove_stale(stage)        # fits made with older predictors are fitted again
    for _ in range(MAX_ROUNDS):
        state = _state(stage)
        if state['saved'] >= state['expected'] and state['summary_fresh']:
            print(f"{stage}: all {state['expected']} results and the summary are on the cluster.")
            return
        record = _record(stage) or {}
        running = _active(record.get('jobs', []))
        if running:
            print(f"{stage}: {state['saved']} of {state['expected']} results saved; jobs "
                  f"{', '.join(j for j, _ in running)} are already working on it.")
        else:
            if record.get('jobs') and state['saved'] <= record.get('saved', -1):
                raise ResultsNotReady(
                    f"{stage}: the last jobs ({_job_states(record['jobs'])}) ended without saving anything new "
                    f"({state['saved']} of {state['expected']} results), so nothing more was submitted. End of the "
                    f"latest log:\n\n{log(lines=30)}\n\nSend this to Claude. Once fixed and pushed, run "
                    f"submit('{stage}') and then this again.")
            complete = state['saved'] >= state['expected']
            print(f"{stage}: {state['saved']} of {state['expected']} results saved"
                  f"{'; making the summary' if complete else '; asking the cluster for the rest'}.")
            ids = submit(f'summary-{stage}' if complete else stage)
            _record(stage, {'jobs': ids, 'saved': state['saved'], 'time': time.strftime('%F %T')})
            running = [(i, 'PENDING') for i in ids]
        if not wait:
            raise ResultsNotReady(
                f"{stage}: jobs {', '.join(j for j, _ in running)} are on the cluster. Run this again later to "
                f"pick them up (the laptop can be closed meanwhile; the cluster emails when they end).")
        _wait([j for j, _ in running], poll)
    raise ResultsNotReady(f"{stage}: still incomplete after {MAX_ROUNDS} rounds of jobs. {status()}")


def _wait(job_ids: list[str], poll: int) -> None:
    started, last = time.time(), None
    print(f"Waiting for jobs {', '.join(job_ids)} (checked every {poll // 60} min; the cluster also emails when they "
          f"end). Interrupting only stops the waiting; the jobs keep running, and running this again picks them up.")
    try:
        while True:
            active = _active(job_ids)
            if not active:
                return
            line = ', '.join(f'{j} {s}' for j, s in active)
            if line != last:
                print(f"  {time.strftime('%H:%M')}  {line}  ({(time.time() - started) / 60:.0f} min so far)")
                last = line
            time.sleep(poll)
    except ex.ClusterConnectionError:
        raise ex.ClusterConnectionError(
            "The connection to the cluster closed while waiting (the laptop slept?). The jobs keep running. Run "
            "bash cluster/connect.sh in a Mac terminal, then run this again: it picks them up.") from None
    except KeyboardInterrupt:
        raise ResultsNotReady("Stopped waiting. The jobs keep running on the cluster; run this again to wait for "
                              "them, or once they have finished.") from None


# --- Reading results ---

def load_summary(stage: str) -> dict:
    """The summary of one stage ('simulations' or 'real'), written by summarize.py on the cluster, read into memory:
    a dict of pandas tables ('fits', 'summary', and for 'real' also 'reliability' and 'tests')."""
    name = f'{stage}_summary.pickle'
    local = Path.home() / CLUSTER_FOLDER / name
    if ex._on_cluster() and local.exists():
        return pickle.loads(local.read_bytes())
    proc = ex._cluster(f"cat {shlex.quote(f'{CLUSTER_FOLDER}/{name}')}")
    if proc.returncode:
        raise ResultsNotReady(f"No {name} on the cluster yet: run check_results('{stage}') first.")
    return pickle.loads(proc.stdout)


def load_fit(stage: str, case: str, strategy: str, subject: int | str) -> dict:
    "One saved fit (all its measures, and for real data the ROI TRFs and r map), read into memory"
    sub = f'{int(subject):02d}' if str(subject).isdigit() else subject
    proc = ex._cluster(f"cat {shlex.quote(f'{CLUSTER_FOLDER}/{stage}/{case}/{strategy}/sub-{sub}.pickle')}")
    if proc.returncode:
        raise ResultsNotReady(f"No saved fit {stage}/{case}/{strategy}/sub-{sub} on the cluster.")
    return pickle.loads(proc.stdout)


if __name__ == '__main__':
    command = sys.argv[1] if len(sys.argv) > 1 else 'status'
    try:
        if command == 'check':
            check()
        elif command == 'run':
            check_results(sys.argv[2], wait='--no-wait' not in sys.argv)
        elif command == 'language':
            check_language()
        elif command == 'status':
            status()
        elif command == 'log':
            print(log(sys.argv[2] if len(sys.argv) > 2 else None))
        else:
            sys.exit(__doc__)
    except (ResultsNotReady, ex.ClusterConnectionError) as error:
        sys.exit(str(error))
