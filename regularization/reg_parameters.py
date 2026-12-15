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

# --- Simulated test cases ---
# Semi-synthetic EEG: real cocktail-party predictors convolved with known TRFs plus 1/f noise with
# controllable SNR and tail weight. Cases span the four axes named in the research plan:
#   (1) Noise level (moderate / heavy / extreme)
#   (2) Model complexity (envelope-only vs. multi-predictor)
#   (3) TRF shape (sharp onset / broad sustained / mixed)
#   (4) Predictor structure (balanced vs. one dominant; independent vs. correlated nulls)
# Each case changes one property of SIM_BASE; SIM_EXTRA_CASES hold the predictor-structure contrasts.
SIM_BASE = dict(
    minutes=8,            # data per simulated subject (a cocktail two-talker condition has about 8 min)
    n_subjects=13,        # simulated subjects (noise, topography and TRF jitter differ)
    n_sensors=16,
    target_r=0.05,        # noise ceiling (moderate noise): correlation of each sensor with its noiseless signal
    model='two-talker',   # predictors in the fitted model (SIM_MODELS); multi-predictor by default
    truth='attend+mix',   # roles whose predictors carry a true response; the rest are null predictors
    active_bands=8,       # frequency bands with a true response, per responding predictor (balanced across bands)
    kernel='cortical',    # TRF shapes (SIM_KERNELS)
    noise='pink',         # 'pink': 1/f noise with a shared component across sensors; 'heavy': the same from
                          # heavy-tailed (Student t) innovations; 'real': real cocktail-cortical EEG, time-reversed
                          # (Das et al. 2020 NeuroImage, "Dataset III" recipe) -- see simulate._build_real_noise_pool
    noise_epoch='clean',  # which epoch's EEG to draw the real-noise pool from (used only when noise='real')
)
SIM_MODELS = {  # role, predictor code
    'envelope-1': [('attend', 'gammatone-1')],
    'attended-8': [('attend', 'gammatone-8'), ('attend', 'gammatone-on-8')],
    'two-talker': [(role, code) for role in ('attend', 'ignore', 'mix') for code in ('gammatone-8', 'gammatone-on-8')],
    'overt-masked': [
        ('attend', 'gammatone-log-8'), ('attend', 'gammatone-log-on-overt-8'), ('attend', 'gammatone-log-on-masked-8'),
        ('ignore', 'gammatone-log-8'), ('ignore', 'gammatone-log-on-overt-8'), ('ignore', 'gammatone-log-on-masked-8'),
        ('mix', 'gammatone-log-8'), ('mix', 'gammatone-log-on-8'),
    ],
    'attended-8+unrelated': [
        ('attend', 'gammatone-8'), ('attend', 'gammatone-on-8'),
        ('unrelated', 'gammatone-8'), ('unrelated', 'gammatone-on-8'),
    ],
}
SIM_TRUTHS = {'attend': ('attend',), 'attend+mix': ('attend', 'mix'), 'all': ('attend', 'ignore', 'mix')}
# Sweeps along the plan's first three axes (one change at a time from SIM_BASE).
SIM_SWEEPS = {
    # Axis 1: noise level. Base = moderate (target_r=0.05); heavy=0.02; extreme=0.01.
    'target_r': [0.02, 0.01],
    # Axis 2: model complexity. Base = multi-predictor two-talker (6 predictors); add envelope-only and
    # intermediate attended-only, plus the most complex overt/masked model.
    'model': ['envelope-1', 'attended-8', 'overt-masked'],
    # Axis 3: TRF shape. Base = cortical (P1-N1-P2); sharp onset; broad sustained; mixed (broad envelope + sharp onset);
    # 'real' uses a template fit on real EEG (Das et al. 2020 Dataset III) instead of hand-designed Gaussians -- only
    # available after phase 2 (02_real_data.ipynb) has produced the real-data reference-strategy (BASE_NAME) fits it reads.
    'kernel': ['sharp', 'broad', 'mixed', 'real'],
    # Additional: noise type (pink vs. heavy-tailed innovations vs. real EEG as noise).
    # 'real' uses real cocktail-cortical EEG, time-reversed, as additive noise instead of a synthetic
    # process -- preserves real EEG artifacts (blinks, muscle, drift, line noise, cross-sensor
    # correlations) that the synthetic noise models miss. See simulate._build_real_noise_pool.
    'noise': ['heavy', 'real'],
}
# Axis 4: predictor structure (balanced vs. dominant; independent vs. correlated nulls).
SIM_EXTRA_CASES = {
    # correlated nulls present (ignored talker and mixture are null but correlated with the attended talker)
    'null=correlated':  dict(model='two-talker', truth='attend'),
    # independent nulls present (unrelated speech-like predictors, no correlation with the responding one)
    'null=unrelated':   dict(model='attended-8+unrelated', truth='attend'),
    # one dominant band response (response concentrated in a single frequency band) on correlated predictors
    'dominant=correlated': dict(model='two-talker', truth='attend', active_bands=1),
    # one dominant band response on independent predictors
    'dominant=unrelated':  dict(model='attended-8+unrelated', truth='attend', active_bands=1),
}
# TRF shapes: components (latency s, width s, amplitude) summed as Gaussians in time; envelope and onset
# predictors get their own. 'cortical' resembles the P1-N1-P2 of speech TRFs; 'mixed' combines a broad
# sustained envelope response with a sharp onset response.
SIM_KERNELS = {
    'cortical': {'envelope': [(0.060, 0.030, 0.6), (0.150, 0.040, -0.4)],
                 'onset':    [(0.050, 0.015, 0.8), (0.100, 0.020, -1.0), (0.180, 0.030, 0.6)]},
    'sharp':    {'envelope': [(0.050, 0.010, 0.8), (0.090, 0.010, -0.8)],
                 'onset':    [(0.050, 0.008, 1.0), (0.090, 0.010, -1.0)]},
    'broad':    {'envelope': [(0.120, 0.080, 0.8), (0.300, 0.060, -0.3)],
                 'onset':    [(0.100, 0.060, 0.8), (0.250, 0.070, -0.5)]},
    'mixed':    {'envelope': [(0.120, 0.080, 0.8), (0.300, 0.060, -0.3)],  # broad sustained envelope
                 'onset':    [(0.050, 0.008, 1.0), (0.090, 0.010, -1.0)]},  # sharp onset
}
SIM_ROLE_GAIN = {'attend': 1.0, 'ignore': 0.4, 'mix': 0.6, 'unrelated': 1.0}  # relative size of each role's TRF
SIM_JITTER = dict(latency=0.008, amplitude=0.2)  # per-subject variation of the TRFs (s, relative SD)

# --- Real data: the Alice EEG dataset ---
# Brennan & Hale (2019, PLoS ONE), the Eelbrain version (UMD DRUM 1903/27591; Brodbeck et al. 2023 eLife), 22
# subjects, chapter one of Alice in Wonderland in 12 segments. Loading and predictors: regularization/alice.py.
ALICE_BAND = (0.5, 20)  # Hz: EEG and acoustic predictors filtered alike (Eelbrain Alice tutorial)
ALICE_MIN_SEGMENTS = 10  # of 12: a subject missing more segment markers is not used
# Model levels, least to most complex (agreed with Christian Brodbeck, 2026-12-15). Nested: each level holds the
# level below it plus new predictors, so a linguistic predictor is always fitted alongside the acoustics.
_ACOUSTIC = ['gammatone-8', 'gammatone-on-8']
_COHORT = ['phoneme', 'phoneme-surprisal', 'cohort-entropy']  # cohort model (Brodbeck et al. 2018, 2022)
_WORD = ['word', 'word-surprisal']  # word onsets and n-gram surprisal (Brennan & Hale 2019)
LEVELS = {
    'envelope': ['gammatone-1'],           # 1: broadband acoustic envelope
    'acoustic': _ACOUSTIC,                 # 2: 8-band envelope + 8-band onsets
    'cohort':   _ACOUSTIC + _COHORT,       # 3: + phoneme onsets, phoneme surprisal, cohort entropy
    'word':     _ACOUSTIC + _COHORT + _WORD,  # 4: + word onsets, word surprisal
}
REAL_CASES = list(LEVELS)  # each level is one real-data test case
# Cross-validation as in the simulations: the 12 segments concatenated, 5 contiguous folds, one held out for testing
REAL_SPLIT = SIM_SPLIT
# ROI for the ROI measures: the sensors with the highest group-mean prediction accuracy at the acoustic level,
# averaged over all 12 strategies (so no strategy is favoured); the top ROI_FRACTION of sensors. Made in summarize.py.
ROI_LEVEL = 'acoustic'
ROI_FRACTION = 0.25
REAL_SPLIT_HALVES = 200  # random splits of the subjects for the split-half reliability of the group TRFs

# --- Where things go (on the cluster; nothing is saved on a local computer) ---
RESULTS_FOLDER = 'results_regularization_factorial'  # under <Alice dataset>/derivatives/ (alice.results_dir)
