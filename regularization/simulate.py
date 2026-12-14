"""Simulated EEG with known TRFs, for comparing boosting strategies where the true answer is known.

The predictors are the cocktail-party predictors the main analysis uses (read from the dataset's
derivatives/predictors on the cluster), or, with `generated_predictors`, synthetic ones of the same shape for testing
anywhere. Each predictor is convolved with a known TRF; the sum, spread over sensors with a per-subject topography,
gets noise scaled so that each sensor's correlation with its noiseless signal is `target_r` (the noise ceiling).
"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
from eelbrain import NDVar, Scalar, UTS, concatenate, load

sys.path.insert(0, str(Path(__file__).resolve().parent))
import reg_parameters as P

ROLES = ('attend', 'ignore', 'mix', 'unrelated')


# --- Predictors ---

def cocktail_segments() -> list[dict[str, str]]:
    """The two-talker segments of the cocktail experiment: stimulus name per role, from analysis/experiment.py's design.
    'unrelated' is a speaker stimulus from another segment, so it shares the statistics of speech but not the timing."""
    from analysis_paths import import_analysis
    experiment, _ = import_analysis()  # the design tables only; nothing is fitted or loaded
    SPEAKER, SPATIAL = experiment.SPEAKER, experiment.SPATIAL
    two_talker = [i for i in range(1, 13) if SPATIAL[i - 1] != 'clean']
    segments = []
    for list_id in (1, 2):
        for k, i in enumerate(two_talker):
            other = two_talker[(k + 1) % len(two_talker)]
            segments.append({
                'attend': f"{SPEAKER[list_id - 1][i - 1]}_{i}",
                'ignore': f"{SPEAKER[2 - list_id][i - 1]}_{i}",
                'mix': f"List_{list_id}_stim_{i}",
                'unrelated': f"{SPEAKER[list_id - 1][other - 1]}_{other}",
            })
    return segments


def load_predictor(predictor_dir: Path, stimulus: str, code: str) -> NDVar:
    "One predictor at the analysis rate, binned as the pipeline's UTSPredictor(resample='bin') does"
    x = load.unpickle(predictor_dir / f"{stimulus}~{code}.pickle")
    return x.bin(1 / P.FS, label='start')


def cocktail_predictors(predictor_dir: Path, model: list[tuple[str, str]], minutes: float, rng: np.random.Generator) -> dict:
    """Predictors for one simulated subject: two-talker segments in random order, concatenated until `minutes` of data,
    each predictor cut to the shortest of a segment's predictors. Returns {(role, code): NDVar}."""
    segments = cocktail_segments()
    rng.shuffle(segments)
    parts = {key: [] for key in model}
    total = 0
    for segment in segments:
        xs = {(role, code): load_predictor(predictor_dir, segment[role], code) for role, code in model}
        n = min(len(x.time) for x in xs.values())
        n = min(n, int(round((minutes * 60 - total) * P.FS)))
        for key, x in xs.items():
            data = x.get_data('time') if x.ndim == 1 else x.get_data(('frequency', 'time'))
            parts[key].append(data[..., :n])
        total += n / P.FS
        if total >= minutes * 60 - 1 / P.FS:
            break
    return _as_ndvars(parts, predictor_dir)


def generated_predictors(model: list[tuple[str, str]], minutes: float, rng: np.random.Generator) -> dict:
    """Synthetic speech-like predictors with the same codes and shapes, for testing without the dataset: log envelopes
    with syllable-rate modulation and their positive derivative as onsets; the mixture is the sum of the two talkers
    before the log, so it is correlated with them but not a linear combination of them, as in real two-talker data."""
    n = int(round(minutes * 60 * P.FS))
    linear = {role: _speechlike(n, rng) for role in ('attend', 'ignore', 'unrelated')}
    linear['mix'] = linear['attend'] + linear['ignore']  # sounds add before the log, as in real audio
    base = {role: np.log1p(x) for role, x in linear.items()}
    parts = {}
    for role, code in model:
        env = base[role]  # (8, n)
        if '-on' in code:
            x = np.clip(np.diff(env, axis=1, prepend=env[:, :1]), 0, None)
            if 'overt' in code or 'masked' in code:  # split by whether the other talker's onset is larger
                other = base['ignore' if role == 'attend' else 'attend']
                other_on = np.clip(np.diff(other, axis=1, prepend=other[:, :1]), 0, None)
                x = x * (x >= other_on) if 'overt' in code else x * (x < other_on)
        else:
            x = env
        if code.endswith('-1'):
            x = x.sum(0)
        parts[(role, code)] = [x]
    return _as_ndvars(parts, None)


def _speechlike(n: int, rng: np.random.Generator) -> np.ndarray:
    "8-band positive envelope with syllable-rate (2-8 Hz) modulation"
    t = np.arange(n) / P.FS
    out = np.empty((8, n))
    slow = np.convolve(rng.standard_normal(n), np.hanning(int(P.FS * 0.25)), 'same')
    for band in range(8):
        fast = np.convolve(rng.standard_normal(n), np.hanning(int(P.FS * 0.08)), 'same')
        out[band] = np.abs(slow + 0.5 * fast + 0.3 * np.sin(2 * np.pi * 4 * t + band))
    return out  # linear amplitude; generated_predictors takes the log


def _as_ndvars(parts: dict, predictor_dir: Path | None) -> dict:
    out = {}
    for (role, code), arrays in parts.items():
        x = np.concatenate(arrays, axis=-1)
        time = UTS(0, 1 / P.FS, x.shape[-1])
        name = f"{role}~{code}"
        if x.ndim == 1:
            out[(role, code)] = NDVar(x, (time,), name)
        else:
            frequency = Scalar('frequency', np.arange(x.shape[0]))
            out[(role, code)] = NDVar(x, (frequency, time), name)
    return out


# --- TRFs ---

def lags() -> UTS:
    "The true TRFs' lags: whole samples, as the convolution below uses them (TSTART to TSTOP, rounded to samples)"
    i0 = int(round(P.TSTART * P.FS))
    return UTS(i0 / P.FS, 1 / P.FS, int(round(P.TSTOP * P.FS)) - i0)


def true_trf(role: str, code: str, case: dict, n_bands: int, rng: np.random.Generator) -> np.ndarray:
    """The true TRF of one predictor, (bands, lags); zero for null predictors and for inactive bands. Jittered per
    subject in latency and amplitude. case['kernel']='real' uses a template derived from a real-EEG fit (Das et
    al. 2020 NeuroImage, Dataset III) instead of hand-designed Gaussians."""
    time = lags().times
    kernel = np.zeros((n_bands, len(time)))
    if role not in P.SIM_TRUTHS[case['truth']]:
        return kernel
    kind = 'onset' if '-on' in code else 'envelope'
    jitter_t = rng.normal(0, P.SIM_JITTER['latency'])
    if case['kernel'] == 'real':
        template = _real_trf_templates().get(kind)  # (bands_tpl, lags)
        if template is None:
            raise RuntimeError(f"no real-fit TRF template for kind={kind!r}; see simulate._real_trf_templates")
        # Latency jitter via linear interpolation along the lag axis.
        shaped = np.vstack([np.interp(time, time + jitter_t, template[b]) for b in range(template.shape[0])])
        shaped *= P.SIM_ROLE_GAIN[role] * (1 + rng.normal(0, P.SIM_JITTER['amplitude']))
        shape = shaped.mean(0)  # band-averaged time course, fed through the usual banding logic
    else:
        shape = np.zeros(len(time))
        for latency, width, amplitude in P.SIM_KERNELS[case['kernel']][kind]:
            shape += amplitude * np.exp(-0.5 * ((time - latency - jitter_t) / width) ** 2)
        shape *= P.SIM_ROLE_GAIN[role] * (1 + rng.normal(0, P.SIM_JITTER['amplitude']))
    if n_bands == 1:
        return shape[None, :]
    active = case['active_bands']
    weights = np.zeros(n_bands)
    centre = n_bands // 2
    order = np.argsort(np.abs(np.arange(n_bands) - centre + 0.5))  # bands nearest the middle first
    weights[order[:active]] = np.hanning(active + 2)[1:-1] if active > 1 else 1
    return weights[:, None] * shape[None, :]


# --- Real-fit TRF template (Das et al. 2020 NeuroImage, "Dataset III" recipe, step 2) ---
#
# Instead of hand-designed Gaussian components, derive the true TRF from a real-EEG fit:
# group-average the ROI-mean TRF across subjects from the diotic / reference-strategy (P.BASE_NAME) results
# that phase 2 already produced. Cached per process.
_REAL_TRF_TEMPLATES_CACHE: dict[str, np.ndarray] = {}


def _real_trf_templates() -> dict[str, np.ndarray]:
    """Group-average the ROI-mean TRF from the real-data reference-strategy (P.BASE_NAME) fits (diotic case,
    FULL_BASE model: attended gammatone-8 envelope and onset) and return a dict
    {'envelope': (bands, lags), 'onset': (bands, lags)} aligned to the simulation's lag grid
    and peak-normalised to 1."""
    global _REAL_TRF_TEMPLATES_CACHE
    if _REAL_TRF_TEMPLATES_CACHE:
        return _REAL_TRF_TEMPLATES_CACHE
    import pickle
    from analysis_paths import dataset_copy
    folder = dataset_copy() / 'derivatives' / P.RESULTS_FOLDER / 'real' / 'diotic' / P.BASE_NAME
    paths = sorted(folder.glob('sub-*.pickle'))
    if not paths:
        raise RuntimeError(
            f"no real-data fits at {folder}: run 02_real_data.ipynb first, or change the source case")
    fits = [pickle.loads(p.read_bytes()) for p in paths]
    out = {}
    for kind, predictor in [('envelope', 'gammatone_8'), ('onset', 'gammatone_on_8')]:
        trfs = np.stack([f['trf_roi'][predictor] for f in fits])  # (subjects, bands, lags) or (subjects, lags)
        mean = trfs.mean(axis=0)                                  # (bands, lags) or (lags,)
        times = fits[0]['trf_time'][predictor]                    # lag axis used by the fit
        sim_time = lags().times
        if mean.ndim == 1:
            resampled = np.interp(sim_time, times, mean)[None, :]
        else:
            resampled = np.vstack([np.interp(sim_time, times, mean[b]) for b in range(mean.shape[0])])
        resampled /= np.abs(resampled).max() + 1e-12              # peak-normalise to 1
        out[kind] = resampled
    _REAL_TRF_TEMPLATES_CACHE = out
    return out


# --- EEG ---

def simulate_subject(case: dict, subject: int, predictor_dir: Path | None, seed: int = 0) -> dict:
    """One simulated subject. Returns the EEG `y` (sensor, time), the predictors `xs` (list, model order), the true
    TRFs `h_true` (list, same order, in the units of y per unit of x) and the noiseless signal."""
    rng = np.random.default_rng([seed, subject])
    model = P.SIM_MODELS[case['model']]
    if predictor_dir is None:
        xs = generated_predictors(model, case['minutes'], rng)
    else:
        xs = cocktail_predictors(predictor_dir, model, case['minutes'], rng)
    n_time = min(len(x.time) for x in xs.values())
    signal = np.zeros(n_time)
    h_true = []
    for key in model:
        x = xs[key].get_data('time') if xs[key].ndim == 1 else xs[key].get_data(('frequency', 'time'))
        x = x[..., :n_time]
        x2 = x if x.ndim == 2 else x[None, :]
        h = true_trf(key[0], key[1], case, x2.shape[0], rng)
        h_true.append(h if x.ndim == 2 else h[0])
        signal += _convolve(x2, h)
    xs = [xs[key].sub(time=(0, n_time / P.FS)) for key in model]
    # spread over sensors: one source with a positive, smooth topography
    topography = 1 + 0.3 * rng.standard_normal(case['n_sensors'])
    clean = topography[:, None] * signal[None, :]
    noise = _noise(case, n_time, rng)
    noise *= clean.std(1, keepdims=True) / noise.std(1, keepdims=True) * np.sqrt(1 / case['target_r'] ** 2 - 1)
    sensor = Scalar('sensor', np.arange(case['n_sensors']))
    time = UTS(0, 1 / P.FS, n_time)
    y = NDVar(clean + noise, (sensor, time), 'eeg')
    h_true = [topography[:, None, None] * h[None] if h.ndim == 2 else topography[:, None] * h[None] for h in h_true]
    return {'y': y, 'xs': xs, 'h_true': h_true, 'clean': NDVar(clean, (sensor, time), 'clean')}


def _convolve(x: np.ndarray, h: np.ndarray) -> np.ndarray:
    "Sum over bands of x (bands, time) convolved with h (bands, lags), lags starting at TSTART"
    n = x.shape[1]
    i0 = int(round(P.TSTART * P.FS))
    out = np.zeros(n)
    for band in range(x.shape[0]):
        full = np.convolve(x[band], h[band])  # out[t] = sum_k x[t - k] h[k], k = 0 .. n_lags-1 -> lag i0 + k
        if i0 < 0:
            out += full[-i0:-i0 + n] if -i0 + n <= len(full) else np.pad(full[-i0:], (0, n - len(full) + i0))
        else:
            out[i0:] += full[:n - i0]
    return out


def _noise(case: dict, n_time: int, rng: np.random.Generator) -> np.ndarray:
    n_sensors = case['n_sensors']
    if case['noise'] == 'real':  # real cocktail EEG, time-reversed (Das et al. 2020 NeuroImage, Dataset III)
        return _real_noise(case, n_time, rng)
    if case['noise'] == 'pink':
        white = rng.standard_normal((n_sensors + 1, n_time))
    elif case['noise'] == 'heavy':  # occasional large deflections, as from artifacts (Student t, 3 df)
        white = rng.standard_t(3, (n_sensors + 1, n_time))
    else:
        raise ValueError(f"noise={case['noise']!r}")
    spectrum = np.fft.rfft(white, axis=1)
    freqs = np.fft.rfftfreq(n_time, 1 / P.FS)
    freqs[0] = freqs[1]
    pink = np.fft.irfft(spectrum / np.sqrt(freqs), n_time, axis=1)
    return pink[:-1] + 0.5 * pink[-1:]  # independent per sensor plus a shared component


# --- Real-EEG-as-noise (Das et al. 2020 NeuroImage, "Dataset III" recipe) ---
#
# Instead of a synthetic noise process (pink or heavy-tailed), use real cocktail-cortical EEG
# as the additive noise, reversed in time so that any real response to the stimulus it was
# recorded with cannot align with the simulated predictors. The pool is built once per process
# (cached); each simulated subject gets a different random slice and a different random subset
# of real sensors, so no two simulated subjects share the same noise.
#
# Which epoch's EEG is used is set by case.get('noise_epoch', 'clean'). 'clean' (single clean
# speech, not the two-talker stimuli our predictors are built from) is the safest default --
# its response structure is least likely to align with the simulated two-talker predictors
# even before the time-reversal.
_REAL_NOISE_POOL: dict[str, np.ndarray] = {}


def _build_real_noise_pool(epoch: str) -> np.ndarray:
    """Load preprocessed EEG from every subject for one epoch, concatenate, reverse in time,
    z-score per sensor. Returns an array (sensor, total_time) ready to be sliced."""
    from analysis_paths import dataset_copy, import_analysis
    ex, A = import_analysis()
    root = dataset_copy()
    # Build a bare BinauralCocktail pipeline at the dataset copy, like run_real.py does.
    e = ex.BinauralCocktail(str(root))
    # Subjects may have different sensors kept after bad-channel rejection, so we load each
    # subject's EEG first, then restrict every subject to the sensors present in all of them.
    per_subject: list[NDVar] = []
    sensor_sets: list[set[str]] = []
    for subject in e.iter('subject'):
        ds = e.load_epochs(subject=subject, epoch=epoch, samplingrate=P.FS)
        y = ds['eeg']  # NDVar with 'case' dim, or a Datalist of per-trial NDVars
        if isinstance(y, NDVar):
            if y.has_case:
                y = concatenate(y)
        else:  # Datalist (one NDVar per trial): concatenate the list
            y = concatenate(list(y))
        per_subject.append(y)
        sensor_sets.append(set(y.sensor.names))
    common = sorted(set.intersection(*sensor_sets))
    if not common:
        raise RuntimeError(f"no sensors are common to every subject's epoch={epoch!r}")
    chunks = [y.sub(sensor=common).get_data(('sensor', 'time')) for y in per_subject]
    pool = np.concatenate(chunks, axis=1)       # (n_common_sensors, total_time)
    pool = pool[:, ::-1].copy()                 # time-reverse: decorrelates with our predictors
    pool -= pool.mean(axis=1, keepdims=True)    # per-sensor centering
    pool /= pool.std(axis=1, keepdims=True) + 1e-12  # per-sensor z-score
    return np.ascontiguousarray(pool, dtype=np.float32)


def _real_noise(case: dict, n_time: int, rng: np.random.Generator) -> np.ndarray:
    """A noise block of shape (case['n_sensors'], n_time), drawn as a random contiguous slice
    from the real-EEG pool, reduced to a random subset of real sensors."""
    epoch = case.get('noise_epoch', 'clean')
    if epoch not in _REAL_NOISE_POOL:
        _REAL_NOISE_POOL[epoch] = _build_real_noise_pool(epoch)
    pool = _REAL_NOISE_POOL[epoch]
    n_real_sensors, total = pool.shape
    n_sensors = case['n_sensors']
    if n_time > total:
        raise ValueError(
            f"real-EEG noise pool for epoch={epoch!r} has {total} samples ({total / P.FS:.1f} s);"
            f" need {n_time} samples ({n_time / P.FS:.1f} s). Use a longer epoch or fewer minutes.")
    if n_sensors > n_real_sensors:
        raise ValueError(
            f"case needs {n_sensors} sensors, but the real EEG has only {n_real_sensors}")
    start = int(rng.integers(0, total - n_time + 1))
    sensors = rng.choice(n_real_sensors, size=n_sensors, replace=False)
    return pool[np.sort(sensors)][:, start:start + n_time].astype(np.float64, copy=True)
