"""Every setting of the regularization study (regularization/README.md): the boosting strategies compared, the
simulated test cases, the real-data test cases and where results go. Nothing is hard-coded in the scripts or
notebooks; change it here.
"""
# --- Fit window and rate (as the main analysis, analysis/parameters.py) ---
FS = 64                      # Hz
TSTART, TSTOP = -0.100, 0.400  # s, TRF lags

# --- Boosting strategies ---
# The reference is the main analysis' setting (analysis/experiment.py BOOSTING_SETTINGS). Each strategy changes one
# thing from it, so a difference in outcome can be traced to that one change. All are fitted with the same eelbrain
# build (the boosting/unfreeze branch, environment cocktail-cortical-unfreeze), so no difference comes from versions.
BASE_STRATEGY = dict(
    basis=0.050, basis_window='hamming', error='l1', delta=0.005, mindelta=None,
    selective_stopping=1, unfreeze=0,
)
STRATEGIES = {
    'base': {},
    # when to stop: all predictors together (0), each after 1-3 steps that raise the validation error,
    # and starting again once all have stopped (unfreeze)
    'ss0': dict(selective_stopping=0),
    'ss2': dict(selective_stopping=2),
    'ss3': dict(selective_stopping=3),
    'unfreeze': dict(unfreeze=-1),
    'ss2-unfreeze': dict(selective_stopping=2, unfreeze=-1),
    # smoothness of the TRF: width of the basis functions (s)
    'basis0': dict(basis=0),
    'basis25': dict(basis=0.025),
    'basis100': dict(basis=0.100),
    # error function
    'l2': dict(error='l2'),
    # step size: fixed smaller or larger steps, or halving the step down to mindelta when no step helps
    'delta2': dict(delta=0.002),
    'delta10': dict(delta=0.010),
    'delta-halving': dict(mindelta=0.0005),
}

# Cross-validation, the same for every strategy: 5 contiguous folds, one held out as the test set that no fitting or
# stopping decision sees (the outcome measures use it only).
SIM_SPLIT = dict(partitions=5, split='time', test=1)

# --- Simulated test cases ---
# Simulated EEG: real cocktail-party predictors (or, for testing elsewhere, generated ones) convolved with known TRFs,
# plus noise. Each case changes one property of the data from SIM_BASE; SIM_EXTRA_CASES contrast correlated and
# unrelated null predictors.
SIM_BASE = dict(
    minutes=8,            # data per simulated subject (a cocktail two-talker condition has about 8 min)
    n_subjects=13,        # simulated subjects (noise, topography and TRF jitter differ)
    n_sensors=16,
    target_r=0.05,        # noise ceiling: correlation of each sensor with its noiseless signal
    model='two-talker',   # predictors in the fitted model (SIM_MODELS)
    truth='attend+mix',   # roles whose predictors carry a true response; the rest are null predictors
    active_bands=8,       # frequency bands with a true response, per responding predictor
    kernel='cortical',    # TRF shapes (SIM_KERNELS)
    noise='pink',         # 'pink': 1/f noise with a shared component across sensors; 'heavy': the same from
)                         # heavy-tailed (Student t) innovations, i.e. with occasional large deflections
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
SIM_SWEEPS = {
    'target_r': [0.02, 0.1, 0.2],
    'minutes': [2, 4, 16],
    'model': ['envelope-1', 'attended-8', 'overt-masked'],
    'truth': ['attend', 'all'],
    'active_bands': [1, 4],
    'kernel': ['sharp', 'broad'],
    'noise': ['heavy'],
}
SIM_EXTRA_CASES = {
    'null=correlated': dict(model='two-talker', truth='attend'),
    'null=unrelated': dict(model='attended-8+unrelated', truth='attend'),
}
# TRF shapes: components (latency s, width s, amplitude) summed as Gaussians in time; envelope and onset predictors
# get their own. 'cortical' resembles the P1-N1-P2 of speech TRFs.
SIM_KERNELS = {
    'cortical': {'envelope': [(0.060, 0.030, 0.6), (0.150, 0.040, -0.4)],
                 'onset': [(0.050, 0.015, 0.8), (0.100, 0.020, -1.0), (0.180, 0.030, 0.6)]},
    'sharp': {'envelope': [(0.050, 0.010, 0.8), (0.090, 0.010, -0.8)],
              'onset': [(0.050, 0.008, 1.0), (0.090, 0.010, -1.0)]},
    'broad': {'envelope': [(0.120, 0.080, 0.8), (0.300, 0.060, -0.3)],
              'onset': [(0.100, 0.060, 0.8), (0.250, 0.070, -0.5)]},
}
SIM_ROLE_GAIN = {'attend': 1.0, 'ignore': 0.4, 'mix': 0.6, 'unrelated': 1.0}  # relative size of each role's TRF
SIM_JITTER = dict(latency=0.008, amplitude=0.2)  # per-subject variation of the TRFs (s, relative SD)

# --- Real-data test cases (the cocktail EEG) ---
# Conditions that differ in the properties the simulations vary: clean speech (high SNR, few predictors), two-talker
# conditions (lower SNR, correlated predictors), and the overt/masked model (more, collinear predictors).
REAL_CASES = {
    'clean': ('clean', 'FULL_CLEAN'),
    'diotic': ('diotic', 'FULL_BASE'),
    'dichotic': ('dichotic', 'FULL_BASE'),
    'binaural': ('binaural', 'FULL_BASE'),
    'diotic-overt-masked': ('diotic', 'FULL_MASKED'),
}  # name: (epoch, model name in analysis/parameters.py)
REAL_PARTITIONS = -5  # as the main analysis (PARTITIONS): data concatenated, then 5 folds

# --- Where things go (on the cluster; nothing is saved on a local computer) ---
RESULTS_FOLDER = 'results_regularization'  # under <dataset copy>/derivatives/

# Predictor tests repeated with every strategy on the real data: does the choice of strategy change the scientific
# conclusion? Each is the unique contribution of one predictor to the case's model (as the main notebooks test it),
# in the ROI with TFCE. (kind, role): kind is 'envelope', 'onset', 'overt' or 'masked'.
REAL_TESTS = {
    'FULL_CLEAN': [('onset', 'attend'), ('envelope', 'attend')],
    'FULL_BASE': [('onset', 'attend'), ('onset', 'ignore'), ('envelope', 'attend'), ('envelope', 'ignore')],
    'FULL_MASKED': [('overt', 'attend'), ('masked', 'attend'), ('overt', 'ignore'), ('masked', 'ignore')],
}
REAL_SPLIT_HALVES = 200  # random splits of the subjects for the split-half reliability of the group TRFs
