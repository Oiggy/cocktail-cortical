"""The Alice EEG dataset for the regularization study: where it is, its predictors and loading its EEG.

The dataset is the Eelbrain version (UMD DRUM, handle 1903/27591; Brodbeck et al. 2023 eLife) of the Alice in
Wonderland EEG dataset (Brennan & Hale 2019 PLoS ONE): each subject listened to chapter one of Alice in Wonderland in
12 segments (stimuli/1.wav ... 12.wav). On the cluster it sits next to the repo, in ../dataset/alice:

    eeg/S15/S15_alice-raw.fif ...          one EEG file per subject (22 subjects)
    stimuli/1.wav ... 12.wav               the audio of the 12 segments
    stimuli/AliceChapterOne-EEG.csv        one row per word: segment, onset, offset, surprisal (NGRAM, RNN, CFG), ...
    derivatives/predictors/<segment>~<code>.pickle   made here (`python regularization/alice.py predictors`)

Predictors (codes, as reg_parameters.LEVELS uses them):
    gammatone-1        broadband acoustic envelope (log gammatone spectrogram summed over frequency)
    gammatone-8        the same in 8 frequency bands
    gammatone-on-8     acoustic onsets in 8 bands (edge detector on the log spectrogram)
    phoneme            an impulse at each phoneme onset (MFA alignment)
    phoneme-surprisal  an impulse at each phoneme onset, scaled by its surprisal in the context-based cohort model
    cohort-entropy     an impulse at each phoneme onset, scaled by the cohort entropy after it
                       (the three cohort predictors come from regularization/alice_language.py)
    word               an impulse at each word onset
    word-surprisal     an impulse at each word onset, scaled by its GPT-2 surprisal (regularization/alice_language.py)

The acoustic predictors are made as the main analysis makes them (predictors/gammatone_predictors.py), and filtered
with the same band as the EEG when loaded, as in the Eelbrain Alice tutorial. The word and phoneme predictors are
impulses at the analysis rate and are not filtered.

    python regularization/alice.py predictors   # make the predictors that are missing (login node is fine)
    python regularization/alice.py check        # one subject's EEG loads, with the predictors made so far
    python regularization/alice.py subjects     # the subjects, space-separated
    python regularization/alice.py remove-stale simulations   # remove fits made with older predictors (or: real)
"""
from __future__ import annotations

import os
import sys
from functools import cache
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import reg_parameters as P

REPO_ROOT = HERE.parent
ROOT = Path(os.environ.get('REG_ALICE_ROOT', REPO_ROOT.parent / 'dataset' / 'alice'))
STIMULUS_DIR = ROOT / 'stimuli'
EEG_DIR = ROOT / 'eeg'
PREDICTOR_DIR = ROOT / 'derivatives' / 'predictors'
ALIGNMENT_DIR = ROOT / 'derivatives' / 'alignment'  # phoneme alignment (TextGrids), for the cohort predictors
SEGMENTS = list(range(1, 13))
ACOUSTIC = ('gammatone-1', 'gammatone-8', 'gammatone-on-8')
WORD = ('word', 'word-surprisal')
COHORT = ('phoneme', 'phoneme-surprisal', 'cohort-entropy')


def results_dir() -> Path:
    "Where the study's results go: <Alice dataset>/derivatives/<RESULTS_FOLDER>"
    return ROOT / 'derivatives' / P.RESULTS_FOLDER


def subjects() -> list[str]:
    return sorted(p.name for p in EEG_DIR.glob('S*') if (p / f'{p.name}_alice-raw.fif').exists())


@cache
def word_table():
    "Brennan & Hale's word table: one row per word (Word, Segment, onset, offset, ..., NGRAM, RNN, CFG)"
    import pandas as pd
    return pd.read_csv(STIMULUS_DIR / 'AliceChapterOne-EEG.csv')


@cache
def duration(segment: int) -> float:
    "Length of a segment's audio, in seconds"
    from eelbrain import load
    wav = load.wav(STIMULUS_DIR / f'{segment}.wav')
    return len(wav.time) * wav.time.tstep


def _path(segment: int, code: str) -> Path:
    return PREDICTOR_DIR / f'{segment}~{code}.pickle'


# --- Making the predictors ---

def make_acoustic(segment: int) -> None:
    "gammatone-1, gammatone-8 and gammatone-on-8 at 1000 Hz, as predictors/gammatone_predictors.py makes them"
    from eelbrain import edge_detector, gammatone_bank, load, save
    if all(_path(segment, code).exists() for code in ACOUSTIC):
        return
    wav = load.wav(STIMULUS_DIR / f'{segment}.wav')
    if wav.ndim == 2:  # stereo: both channels averaged
        wav = wav.mean('channel')
    gt = gammatone_bank(wav, 80, 8000, 128, location='left', tstep=0.001)
    gt_log = (gt + 1).log()
    onsets = edge_detector(gt_log, c=30)
    save.pickle(gt_log.sum('frequency'), _path(segment, 'gammatone-1'))
    save.pickle(gt_log.bin(nbins=8, func='sum', dim='frequency'), _path(segment, 'gammatone-8'))
    save.pickle(onsets.bin(nbins=8, func='sum', dim='frequency'), _path(segment, 'gammatone-on-8'))


def _impulses(segment: int, times, values, name: str):
    "An NDVar at the analysis rate, as long as the segment's audio, with `values` added at `times` (s)"
    from eelbrain import NDVar, UTS
    n = int(round(duration(segment) * P.FS))
    x = np.zeros(n)
    index = np.round(np.asarray(times, float) * P.FS).astype(int)
    keep = (index >= 0) & (index < n)
    np.add.at(x, index[keep], np.asarray(values, float)[keep])
    return NDVar(x, (UTS(0, 1 / P.FS, n),), name)


def make_words(segment: int) -> None:
    """word: 1 at each word onset (the word table's onsets); word-surprisal: the word's GPT-2 surprisal at its onset
    (ALIGNMENT_DIR/words.csv, made with the cohort model by regularization/alice_language.py; the second piece of a
    contraction, e.g. "ll" of "I'll", gets the surprisal of that piece). word-surprisal waits for words.csv."""
    from eelbrain import save
    rows = word_table()[word_table()['Segment'] == segment]
    if not _newer(_path(segment, 'word'), STIMULUS_DIR / 'AliceChapterOne-EEG.csv'):
        save.pickle(_impulses(segment, rows['onset'], np.ones(len(rows)), 'word'), _path(segment, 'word'))
    table = ALIGNMENT_DIR / 'words.csv'
    if not table.exists() or _newer(_path(segment, 'word-surprisal'), table):
        return
    import pandas as pd
    lm = pd.read_csv(table).set_index('row')['lm_surprisal']
    surprisal = lm.reindex(rows.index)
    if surprisal.isna().any():
        raise ValueError(f"segment {segment}: {int(surprisal.isna().sum())} words without GPT-2 surprisal in {table}")
    save.pickle(_impulses(segment, rows['onset'], surprisal, 'word-surprisal'), _path(segment, 'word-surprisal'))


def _newer(path: Path, source: Path) -> bool:
    "`path` exists and was made after `source` changed (so it need not be made again)"
    return path.exists() and path.stat().st_mtime >= source.stat().st_mtime


def make_cohort(segment: int) -> bool:
    """phoneme: 1 at each phoneme onset; phoneme-surprisal and cohort-entropy: the context-based cohort model's
    values at each phoneme onset (regularization/alice_language.py makes the table they come from). Returns False
    if that table is not made yet."""
    from eelbrain import save
    table = ALIGNMENT_DIR / 'cohort.csv'
    if not table.exists():
        return False
    import pandas as pd
    if all(_newer(_path(segment, code), table) for code in COHORT):
        return True
    rows = pd.read_csv(table)
    rows = rows[rows['segment'] == segment]
    for code, values in [('phoneme', np.ones(len(rows))), ('phoneme-surprisal', rows['surprisal']),
                         ('cohort-entropy', rows['entropy'])]:
        save.pickle(_impulses(segment, rows['onset'], values, code), _path(segment, code))
    return True


def make_predictors() -> None:
    "Every predictor that can be made now (the cohort predictors need the phoneme alignment and cohort model first)"
    PREDICTOR_DIR.mkdir(parents=True, exist_ok=True)
    cohort = True
    for segment in SEGMENTS:
        make_acoustic(segment)
        make_words(segment)
        cohort = make_cohort(segment) and cohort
        print(f"segment {segment}: acoustic, word{' and cohort' if cohort else ''} predictors ready")
    if not cohort:
        print(f"Cohort predictors not made yet: they need {ALIGNMENT_DIR / 'cohort.csv'} "
              f"(regularization/cluster/reg_alice_language.sbatch)")


# --- Loading ---

def load_predictor(segment: int, code: str):
    "One predictor at the analysis rate (reg_parameters.FS); acoustic ones filtered with the EEG band"
    from eelbrain import filter_data, load, resample
    x = load.unpickle(_path(segment, code))
    if code in ACOUSTIC:
        x = filter_data(x, *P.ALICE_BAND, pad='reflect')
        x = resample(x, P.FS)
    x.name = code
    return x


def missing_predictors(codes) -> list[str]:
    "Those of `codes` whose predictors are not made yet (for every segment)"
    return [code for code in codes if not all(_path(s, code).exists() for s in SEGMENTS)]


def load_subject(subject: str, codes: list[str]):
    """One subject's EEG and predictors, the 12 segments concatenated in the order presented (as the main analysis
    concatenates its data before the cross-validation split). Each segment is cut to the shorter of its EEG and its
    predictors; segments without a marker are left out (eeg.info['segments'] lists those used). Returns (eeg NDVar
    (sensor, time), list of predictor NDVars)."""
    import mne
    from eelbrain import Var, concatenate, load
    raw = mne.io.read_raw(EEG_DIR / subject / f'{subject}_alice-raw.fif', preload=True, verbose='error')
    raw.filter(*P.ALICE_BAND, n_jobs=1, verbose='error')
    raw.interpolate_bads(verbose='error')  # so every subject has every sensor
    decim = raw.info['sfreq'] / P.FS
    if abs(decim - round(decim)) > 1e-6:
        raise ValueError(f"{subject}: sampling rate {raw.info['sfreq']} Hz is not a multiple of {P.FS} Hz")
    events = load.mne.events(raw)
    # the segment number: 'event' when the file stores events as annotations (as the Alice files do, see the
    # Eelbrain tutorial), 'trigger' when they come from a trigger channel
    key = 'event' if 'event' in events else 'trigger'
    ids = [int(v) if str(v).strip().isdigit() else None for v in events[key]]
    keep = [i for i, v in enumerate(ids) if v in SEGMENTS]
    events = events[keep]
    events['segment'] = Var([ids[i] for i in keep])
    # Some subjects have no marker for a segment (S26, S34, S35 and S36 start at segment 2): use the segments they
    # have. Every strategy is fitted to the same data of a subject, so the strategy comparison stays paired.
    found = list(events['segment'])
    if len(set(found)) != len(found) or len(found) < P.ALICE_MIN_SEGMENTS:
        raise ValueError(f"{subject}: segments {found}; need at least {P.ALICE_MIN_SEGMENTS} of {SEGMENTS}, "
                         f"each once")
    events['duration'] = Var([duration(int(s)) for s in events['segment']])
    epochs = load.mne.variable_length_epochs(events, 0, tstop='duration', decim=int(round(decim)), adjacency='auto',
                                             allow_truncation=True)
    eeg, xs = [], {code: [] for code in codes}
    for segment, epoch in zip(events['segment'], epochs):
        parts = [load_predictor(int(segment), code) for code in codes]
        n = min([len(epoch.time)] + [len(x.time) for x in parts])
        eeg.append(epoch.sub(time=(0, n / P.FS)))
        for code, x in zip(codes, parts):
            xs[code].append(x.sub(time=(0, n / P.FS)))
    eeg = concatenate(eeg, 'time')
    eeg.name = 'eeg'
    eeg.info['segments'] = [int(s) for s in events['segment']]
    out = []
    for code in codes:
        x = concatenate(xs[code], 'time')
        x.name = code
        out.append(x)
    return eeg, out


def remove_stale(stage: str) -> None:
    """Remove saved fits of a stage ('simulations' or 'real') that are older than a predictor they used (made before
    that predictor was last changed), so they are fitted again with the current predictors. If any are removed, the
    stage's summary and its record of submitted jobs go too (both describe the old fits)."""
    folder = results_dir() / stage
    if stage == 'simulations':
        from run_simulations import cases
        codes = {name: P.SIM_MODELS[case['model']] for name, case in cases().items()}
    else:
        codes = dict(P.LEVELS)
    newest = {}
    for case, case_codes in codes.items():
        times = [p.stat().st_mtime for code in case_codes for p in PREDICTOR_DIR.glob(f'*~{code}.pickle')]
        newest[case] = max(times) if times else 0
    removed = {}
    for path in folder.glob('*/*/sub-*.pickle'):
        case = path.parts[-3]
        if case in newest and path.stat().st_mtime < newest[case]:
            path.unlink()
            removed[case] = removed.get(case, 0) + 1
    if removed:
        for path in (results_dir() / f'{stage}_summary.pickle', results_dir() / 'requests' / f'{stage}.json'):
            path.unlink(missing_ok=True)
        print(f"{stage}: removed {sum(removed.values())} fits made with older predictors, to be fitted again "
              f"({', '.join(f'{c} {n}' for c, n in sorted(removed.items()))})")
    else:
        print(f"{stage}: every saved fit uses the current predictors")


def check() -> None:
    "One subject's EEG loads, with whichever predictors are made (the job makes the missing ones first)"
    subs = subjects()
    if not subs:
        sys.exit(f"No Alice EEG in {EEG_DIR}")
    print(f"Alice dataset: {ROOT}; {len(subs)} subjects: {' '.join(subs)}")
    missing = missing_predictors(ACOUSTIC + WORD)
    if missing:
        print(f"predictors not made yet (the real-data job makes them first): {', '.join(missing)}")
    codes = [code for code in ACOUSTIC + WORD if code not in missing]
    eeg, xs = load_subject(subs[0], codes)
    print(f"check OK: {subs[0]} EEG {eeg.x.shape} ({len(eeg.time) / P.FS / 60:.1f} min at {P.FS} Hz), "
          f"{len(xs)} predictors{': ' if xs else ''}{', '.join(f'{x.name} {x.x.shape}' for x in xs)}")
    cohort = missing_predictors(COHORT)
    print("cohort predictors: " + ('ready' if not cohort else f"not made yet ({', '.join(cohort)})"))


if __name__ == '__main__':
    command = sys.argv[1] if len(sys.argv) > 1 else 'check'
    if command == 'remove-stale':
        remove_stale(sys.argv[2])
    else:
        {'predictors': make_predictors, 'check': check, 'subjects': lambda: print(' '.join(subjects()))}[command]()
