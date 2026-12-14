"""Every setting of the regularization study (regularization/README.md): the boosting strategies compared, the
simulated test cases, the real-data test cases and where results go. Nothing is hard-coded in the scripts or
notebooks; change it here.

The study follows the research plan (Google Doc: "Regularization Study: Research Plan").
"""
# --- Fit window and rate (as the main analysis, analysis/parameters.py) ---
FS = 64                      # Hz
TSTART, TSTOP = -0.100, 0.400  # s, TRF lags

# --- Boosting strategies ---
# The reference ("base") is DEFAULT boosting as the research plan defines it: global stopping, L2 error,
# delta=0.005, no basis. Each strategy isolates or combines one of boosting's regularization controls, so a
# difference in outcome can be traced to that one change. The unfreeze family uses the boosting/unfreeze
# branch (environment cocktail-cortical-unfreeze); all others share that same eelbrain build so no difference
# comes from versions.
BASE_STRATEGY = dict(
    basis=0, basis_window='hamming', error='l2', delta=0.005, mindelta=None,
    selective_stopping=0, unfreeze=0,
)
STRATEGIES = {
    'base': {},  # default boosting (global stopping, L2, delta=0.005, no basis)
    # Basis: 50 ms Hamming temporal smoothing of the kernel
    'basis50': dict(basis=0.050),
    # Selective stopping: each predictor stops independently
    'ss': dict(selective_stopping=1),
    'ss-basis50': dict(selective_stopping=1, basis=0.050),
    # L1 error (absolute error instead of squared)
    'l1': dict(error='l1'),
    'l1-ss': dict(error='l1', selective_stopping=1),
    # Step size
    'delta1': dict(delta=0.001),       # smaller steps, finer-grained fits
    'delta10': dict(delta=0.010),      # larger steps, faster/coarser
    'delta-halving': dict(mindelta=0.0005),  # adaptive step size, halves over iterations
    # Unfreeze family: selective stopping + unfreezing stopped predictors (boosting/unfreeze branch)
    'unfreeze': dict(selective_stopping=1, unfreeze=-1),
    'unfreeze-basis50': dict(selective_stopping=1, unfreeze=-1, basis=0.050),
    'unfreeze-l1': dict(selective_stopping=1, unfreeze=-1, error='l1'),
    'unfreeze-delta1': dict(selective_stopping=1, unfreeze=-1, delta=0.001),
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
    # available after phase 2 (02_real_data.ipynb) has produced the real-data base-strategy fits it reads.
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

# --- Real-data test cases (the cocktail EEG) ---
# Reduced to the three most complex model configurations from the plan's five, to produce results faster
# (the simpler cases can be added later). All three use the main analysis's model definitions.
#   - diotic / FULL_BASE          : attended + ignored + mixture envelopes and onsets, single channel
#   - dichotic / FULL_BASE        : same model, ear-specific channels
#   - diotic-overt-masked / FULL_MASKED : overt vs. masked onsets, most complex
REAL_CASES = {
    'diotic':              ('diotic',  'FULL_BASE'),
    'dichotic':            ('dichotic', 'FULL_BASE'),
    'diotic-overt-masked': ('diotic',  'FULL_MASKED'),
}  # name: (epoch, model name in analysis/parameters.py)
REAL_PARTITIONS = -5  # as the main analysis (PARTITIONS): data concatenated, then 5 folds

# --- Where things go (on the cluster; nothing is saved on a local computer) ---
RESULTS_FOLDER = 'results_regularization'  # under <dataset copy>/derivatives/

# Predictor tests repeated with every strategy on the real data: does the choice of strategy change the
# scientific conclusion? Each is the unique contribution of one predictor to the case's model (as the main
# notebooks test it), in the ROI with TFCE. (kind, role): kind is 'envelope', 'onset', 'overt' or 'masked'.
REAL_TESTS = {
    'FULL_BASE':   [('onset', 'attend'), ('onset', 'ignore'), ('envelope', 'attend'), ('envelope', 'ignore')],
    'FULL_MASKED': [('overt', 'attend'), ('masked', 'attend'), ('overt', 'ignore'), ('masked', 'ignore')],
}
REAL_SPLIT_HALVES = 200  # random splits of the subjects for the split-half reliability of the group TRFs
