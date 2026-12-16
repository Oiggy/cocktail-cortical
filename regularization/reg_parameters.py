"""Every setting of the regularization study (regularization/README.md): the boosting strategies compared, the
simulated test cases, the real-data test cases and where results go. Nothing is hard-coded in the scripts or
notebooks; change it here.

The study follows the research plan (Google Doc: "Regularization Study: Research Plan").
"""
# --- Fit window and rate ---
# 100 Hz as in the Eelbrain Alice tutorial (Brodbeck et al. 2023 eLife). The TRF window reaches 1 s because
# responses to linguistic predictors (cohort, word surprisal) last longer than acoustic ones; every model level uses
# the same window so the levels can be compared.
FS = 100                       # Hz
TSTART, TSTOP = -0.100, 1.000  # s, TRF lags

# --- Boosting strategies ---
# Full factorial design (Montgomery, Design and Analysis of Experiments): 3 x 2 x 2 = 12 strategies, every
# combination of three regularization controls, agreed with Christian Brodbeck on 2026-12-14.
#   Stopping: global (all predictors stop together) / selective (each predictor stops on its own) /
#             selective + unfreeze (stopped predictors may start again; needs selective stopping)
#   Error:    L2 (squared) / L1 (absolute)
#   Basis:    off / 50 ms Hamming (temporal smoothing of the kernel)
# Each control is switched on and off with the others held the same, so its effect can be read on its own
# (one change from the reference) and averaged over the others (main effect), and interactions can be tested.
# Step size is fixed (delta=0.005, no halving) for every strategy. All strategies use the same eelbrain build
# (boosting/unfreeze branch, environment cocktail-cortical-unfreeze) so no difference comes from versions.
BASE_STRATEGY = dict(
    basis=0, basis_window='hamming', error='l2', delta=0.005, mindelta=None,
    selective_stopping=0, unfreeze=0,
)
STOPPING = {
    'global':   dict(selective_stopping=0, unfreeze=0),
    'ss':       dict(selective_stopping=1, unfreeze=0),
    'unfreeze': dict(selective_stopping=1, unfreeze=-1),
}
ERROR = {'l2': dict(error='l2'), 'l1': dict(error='l1')}
BASIS = {'': dict(basis=0), '-basis': dict(basis=0.050)}
# name: the settings that differ from BASE_STRATEGY, e.g. 'ss-l1-basis'
STRATEGIES = {
    f'{stopping}-{error}{basis}': {**STOPPING[stopping], **ERROR[error], **BASIS[basis]}
    for stopping in STOPPING for error in ERROR for basis in BASIS
}
# The reference strategy: default boosting as the research plan defines it (global stopping, L2, no basis).
# Every paired comparison and "difference from reference" is against it.
BASE_NAME = 'global-l2'
# The factor levels of each strategy, for the factorial analysis (main effects and interactions)
STRATEGY_FACTORS = {
    f'{stopping}-{error}{basis}': dict(stopping=stopping, error=error, basis='on' if basis else 'off')
    for stopping in STOPPING for error in ERROR for basis in BASIS
}

# Cross-validation, the same for every strategy: 5 contiguous folds, one held out as the test set that no
# fitting or stopping decision sees (the outcome measures use it only).
SIM_SPLIT = dict(partitions=5, split='time', test=1)

# --- Real data: the Alice EEG dataset ---
# Brennan & Hale (2019, PLoS ONE), the Eelbrain version (UMD DRUM 1903/27591; Brodbeck et al. 2023 eLife), 22
# subjects, chapter one of Alice in Wonderland in 12 segments. Loading and predictors: regularization/alice.py.
ALICE_BAND = (0.5, 20)  # Hz: EEG and acoustic predictors filtered alike (Eelbrain Alice tutorial)
ALICE_MIN_SEGMENTS = 10  # of 12: a subject missing more segment markers is not used
# Model levels, least to most complex (agreed with Christian Brodbeck, 2026-12-15). Nested: each level holds the
# level below it plus new predictors, so a linguistic predictor is always fitted alongside the acoustics.
_ACOUSTIC = ['gammatone-8', 'gammatone-on-8']
_COHORT = ['phoneme', 'phoneme-surprisal', 'cohort-entropy']  # cohort model (Brodbeck et al. 2018, 2022)
_WORD = ['word', 'word-surprisal']  # word onsets and GPT-2 word surprisal (Heilbron et al. 2022 PNAS); chosen over
# the dataset's NGRAM column on 2026-12-16, which showed no relation to word frequency (r = 0.00) and r = 0.15 with GPT-2
LEVELS = {
    'envelope': ['gammatone-1'],           # 1: broadband acoustic envelope
    'acoustic': _ACOUSTIC,                 # 2: 8-band envelope + 8-band onsets
    'cohort':   _ACOUSTIC + _COHORT,       # 3: + phoneme onsets, phoneme surprisal, cohort entropy
    'word':     _ACOUSTIC + _COHORT + _WORD,  # 4: + word onsets, word surprisal
}
# Level 3's cohort model (regularization/alice_language.py): phonemes aligned with the Montreal Forced Aligner
# (english_us_arpa models); each cohort word weighted by its probability in context from GPT-2 XL, as in Heilbron
# et al. (2022 PNAS), who weighted the cohort the same way for EEG and MEG of audiobook listening (Brodbeck et al.
# 2022 eLife weighted it with a 5-gram model).
COHORT_MFA_MODEL = 'english_us_arpa'
COHORT_LM = 'openai-community/gpt2-xl'
COHORT_LM_CONTEXT = 1024  # tokens (GPT-2's longest context)
ACOUSTIC_CODES = ['gammatone-1', *_ACOUSTIC]
LINGUISTIC_CODES = _COHORT + _WORD
REAL_CASES = list(LEVELS)  # each level is one real-data test case
# Cross-validation as in the simulations: the 12 segments concatenated, 5 contiguous folds, one held out for testing
REAL_SPLIT = SIM_SPLIT
# ROI for the ROI measures: the sensors with the highest group-mean prediction accuracy at the acoustic level,
# averaged over all 12 strategies (so no strategy is favoured); the top ROI_FRACTION of sensors. Made in summarize.py.
ROI_LEVEL = 'acoustic'
ROI_FRACTION = 0.25
REAL_SPLIT_HALVES = 200  # random splits of the subjects for the split-half reliability of the group TRFs

# --- Simulated test cases ---
# Semi-synthetic EEG: the Alice predictors (the 12 segments in a random order per simulated subject) convolved with
# known TRFs, plus noise with controllable SNR and type (regularization/simulate.py). Cases span the four axes named
# in the research plan, each changing one property of SIM_BASE:
#   (1) Noise level (moderate / heavy / extreme) and type (pink / heavy-tailed / real EEG)
#   (2) Model complexity (the four model levels; the most complex, 'word', is the base)
#   (3) TRF shape (cortical / sharp / broad / mixed / from real fits)
#   (4) Predictor structure (null predictors correlated with responding ones or unrelated to them; weak linguistic
#       responses; one dominant frequency band)
SIM_BASE = dict(
    minutes=12,           # data per simulated subject: the whole story (a real Alice subject has about 12 min)
    n_subjects=22,        # simulated subjects (noise, topography, segment order and TRF jitter differ), as in the
                          # real data
    n_sensors=16,
    target_r=0.05,        # noise ceiling (moderate noise): correlation of each sensor with its noiseless signal
    model='word',         # predictors in the fitted model (SIM_MODELS): the most complex level
    truth='all',          # which predictors carry a true response (SIM_TRUTHS); the others are null predictors
    linguistic_gain=1.0,  # size of each linguistic predictor's part of the signal, relative to each acoustic one's
    active_bands=8,       # frequency bands with a true response, per 8-band predictor (balanced across bands)
    kernel='cortical',    # TRF shapes (SIM_KERNELS)
    noise='pink',         # 'pink': 1/f noise with a shared component across sensors; 'heavy': the same from
                          # heavy-tailed (Student t) innovations; 'real': real Alice EEG, time-reversed
                          # (Das et al. 2020 NeuroImage, "Dataset III" recipe; simulate._build_real_noise_pool)
    unrelated=(),         # predictors taken from another segment than the one heard (no relation to its timing)
)
SIM_MODELS = LEVELS
SIM_TRUTHS = {'all': ACOUSTIC_CODES + LINGUISTIC_CODES, 'acoustic': ACOUSTIC_CODES}
# Sweeps along the plan's first three axes (one change at a time from SIM_BASE).
SIM_SWEEPS = {
    # Axis 1: noise level. Base = moderate (target_r=0.05); heavy=0.02; extreme=0.01.
    'target_r': [0.02, 0.01],
    # Axis 2: model complexity. Base = the word level (7 predictors); the three simpler levels.
    'model': ['envelope', 'acoustic', 'cohort'],
    # Axis 3: TRF shape. Base = cortical; sharp; broad; mixed (broad sustained responses, sharp onset responses);
    # 'real': the acoustic TRFs from the real-data fits (Das et al. 2020 Dataset III), linguistic ones cortical.
    'kernel': ['sharp', 'broad', 'mixed', 'real'],
    # Noise type: heavy-tailed innovations; real Alice EEG, time-reversed.
    'noise': ['heavy', 'real'],
}
# Axis 4: predictor structure.
SIM_EXTRA_CASES = {
    # null predictors correlated with responding ones: only the acoustics respond; the linguistic predictors (whose
    # phoneme and word onsets come with acoustic onsets) are null
    'null=correlated': dict(truth='acoustic'),
    # null predictors unrelated to the responding ones: as above, but the linguistic predictors come from another
    # segment than the one heard
    'null=unrelated': dict(truth='acoustic', unrelated=tuple(LINGUISTIC_CODES)),
    # weak linguistic responses (as in real EEG): each linguistic predictor's part of the signal 0.3 times an
    # acoustic one's
    'linguistic=weak': dict(linguistic_gain=0.3),
    # one dominant frequency band: the 8-band acoustic responses concentrated in a single band
    'dominant=1band': dict(active_bands=1),
}
# TRF shapes: components (latency s, width s, amplitude) summed as Gaussians in time, one set per kind of predictor
# (simulate.KINDS). 'cortical': acoustic as the P1-N1-P2 of speech TRFs; phoneme onsets, phoneme surprisal and cohort
# entropy with early peaks about 100 to 150 ms (Brodbeck et al. 2018 Curr Biol; Gillis et al. 2021 J Neurosci);
# word onsets a small early response; word surprisal an N400-like negativity at about 400 ms (Heilbron et al. 2022
# PNAS; Broderick et al. 2018 Curr Biol).
SIM_KERNELS = {
    'envelope':          [(0.060, 0.030, 0.6), (0.150, 0.040, -0.4)],
    'onset':             [(0.050, 0.015, 0.8), (0.100, 0.020, -1.0), (0.180, 0.030, 0.6)],
    'phoneme':           [(0.080, 0.025, 0.6), (0.160, 0.040, -0.4)],
    'phoneme-surprisal': [(0.115, 0.035, 1.0), (0.250, 0.060, -0.4)],
    'cohort-entropy':    [(0.125, 0.040, 0.8), (0.300, 0.080, -0.3)],
    'word':              [(0.100, 0.030, 0.5), (0.200, 0.050, -0.3)],
    'word-surprisal':    [(0.150, 0.040, 0.3), (0.400, 0.080, -1.0)],
}
SIM_KERNEL_WIDTH = {'cortical': 1, 'sharp': 0.4, 'broad': 2.2}  # widths of the 'cortical' components times this
SIM_SUSTAINED = ('envelope', 'cohort-entropy', 'word-surprisal')  # broad in 'mixed'; the others sharp
SIM_JITTER = dict(latency=0.008, amplitude=0.2)  # per-subject variation of the TRFs (s, relative SD)

# --- Where things go (on the cluster; nothing is saved on a local computer) ---
RESULTS_FOLDER = 'results_regularization_factorial'  # under <Alice dataset>/derivatives/ (alice.results_dir)
