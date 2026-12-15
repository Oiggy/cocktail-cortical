"""Simulated EEG with known TRFs, for comparing boosting strategies where the true answer is known.

The predictors are the Alice predictors the real-data fits use (regularization/alice.py: acoustic, cohort and word
predictors of the 12 segments, loaded and filtered the same way), or, with `generated_predictors`, synthetic ones of
the same shape for testing anywhere. Each simulated subject hears the 12 segments in a random order. Each predictor
is convolved with a known TRF; the sum, spread over sensors with a per-subject topography, gets noise scaled so that
each sensor's correlation with its noiseless signal is `target_r` (the noise ceiling).

Predictors that respond (reg_parameters.SIM_TRUTHS) contribute equal shares of the signal by default: each one's TRF
is scaled so that its part of the noiseless signal has the same standard deviation, times its gain (1 for acoustic
predictors, case['linguistic_gain'] for linguistic ones). Without this, the predictors' very different units (a log
spectrogram, impulses of 1, surprisal in bits) would decide which predictor dominates.
"""
from __future__ import annotations

import sys
from functools import cache
from pathlib import Path

import numpy as np
from eelbrain import NDVar, Scalar, UTS

sys.path.insert(0, str(Path(__file__).resolve().parent))
import reg_parameters as P

# The TRF shape (SIM_KERNELS) each predictor gets
KINDS = {
    'gammatone-1': 'envelope', 'gammatone-8': 'envelope', 'gammatone-on-8': 'onset',
    'phoneme': 'phoneme', 'phoneme-surprisal': 'phoneme-surprisal', 'cohort-entropy': 'cohort-entropy',
    'word': 'word', 'word-surprisal': 'word-surprisal',
}


# --- Predictors ---

@cache
def _alice_predictor(segment: int, code: str) -> np.ndarray:
    "One segment's predictor as the real-data fits load it, (bands, time) or (time,)"
    import alice
    x = alice.load_predictor(segment, code)
    return x.get_data(('frequency', 'time')) if x.has_dim('frequency') else x.get_data('time')


def alice_predictors(codes: list[str], minutes: float, rng: np.random.Generator, unrelated=()) -> dict:
    """Predictors for one simulated subject: the 12 Alice segments in random order, concatenated until `minutes` of
    data, each segment cut to the shortest of its predictors. Predictors in `unrelated` come from the next segment
    in that order instead (so they have the statistics of the story but not its timing). Returns {code: NDVar}."""
    import alice
    order = list(rng.permutation(alice.SEGMENTS))
    source = {code: order[1:] + order[:1] if code in unrelated else order for code in codes}
    parts = {code: [] for code in codes}
    total = 0
    for k in range(len(order)):
        xs = {code: _alice_predictor(int(source[code][k]), code) for code in codes}
        n = min(x.shape[-1] for x in xs.values())
        n = min(n, int(round((minutes * 60 - total) * P.FS)))
        for code, x in xs.items():
            parts[code].append(x[..., :n])
        total += n / P.FS
        if total >= minutes * 60 - 1 / P.FS:
            break
    return _as_ndvars(parts)


def generated_predictors(codes: list[str], minutes: float, rng: np.random.Generator, unrelated=()) -> dict:
    """Synthetic predictors with the same codes and shapes, for testing without the dataset: a log envelope with
    syllable-rate modulation (8 bands; gammatone-1 their sum) and its positive derivative as onsets; phonemes about
    every 80 ms and words about every 300 ms, at acoustic onsets, with random surprisal and entropy values."""
    n = int(round(minutes * 60 * P.FS))
    out = {}
    for group in ('related', 'unrelated'):
        env = np.log1p(_speechlike(n, rng))
        onset = np.clip(np.diff(env, axis=1, prepend=env[:, :1]), 0, None)
        strength = onset.sum(0)
        phonemes = _events(strength, 0.080, rng)
        words = np.sort(rng.choice(phonemes, len(phonemes) // 4, replace=False))
        values = {
            'gammatone-1': env.sum(0), 'gammatone-8': env, 'gammatone-on-8': onset,
            'phoneme': _impulses(n, phonemes, 1), 'phoneme-surprisal': _impulses(n, phonemes, rng.gamma(2, 1.5, len(phonemes))),
            'cohort-entropy': _impulses(n, phonemes, rng.gamma(2, 1, len(phonemes))),
            'word': _impulses(n, words, 1), 'word-surprisal': _impulses(n, words, rng.gamma(3, 2.5, len(words))),
        }
        for code in codes:
            if (code in unrelated) == (group == 'unrelated'):
                out[code] = [values[code]]
    return _as_ndvars(out)


def _speechlike(n: int, rng: np.random.Generator) -> np.ndarray:
    "8-band positive envelope with syllable-rate (2-8 Hz) modulation"
    t = np.arange(n) / P.FS
    out = np.empty((8, n))
    slow = np.convolve(rng.standard_normal(n), np.hanning(int(P.FS * 0.25)), 'same')
    for band in range(8):
        fast = np.convolve(rng.standard_normal(n), np.hanning(int(P.FS * 0.08)), 'same')
        out[band] = np.abs(slow + 0.5 * fast + 0.3 * np.sin(2 * np.pi * 4 * t + band))
    return out


def _events(strength: np.ndarray, interval: float, rng: np.random.Generator) -> np.ndarray:
    "Sample indices about `interval` s apart, each at the strongest point of its stretch"
    step = int(interval * P.FS)
    starts = np.arange(0, len(strength) - step, step)
    return np.array([s + int(np.argmax(strength[s:s + step])) for s in starts])


def _impulses(n: int, index: np.ndarray, values) -> np.ndarray:
    x = np.zeros(n)
    np.add.at(x, index, values)
    return x


def _as_ndvars(parts: dict) -> dict:
    out = {}
    for code, arrays in parts.items():
        x = np.concatenate(arrays, axis=-1)
        time = UTS(0, 1 / P.FS, x.shape[-1])
        if x.ndim == 1:
            out[code] = NDVar(x, (time,), code)
        else:
            out[code] = NDVar(x, (Scalar('frequency', np.arange(x.shape[0])), time), code)
    return out


# --- TRFs ---

def lags() -> UTS:
    "The true TRFs' lags: whole samples, as the convolution below uses them (TSTART to TSTOP, rounded to samples)"
    i0 = int(round(P.TSTART * P.FS))
    return UTS(i0 / P.FS, 1 / P.FS, int(round(P.TSTOP * P.FS)) - i0)


def kernel_shape(kind: str, kernel: str) -> list[tuple[float, float, float]]:
    """The components (latency s, width s, amplitude) of one kind of TRF. 'cortical' is SIM_KERNELS; 'sharp' and
    'broad' scale its widths (SIM_KERNEL_WIDTH); 'mixed' is broad for the sustained kinds and sharp for the others."""
    components = P.SIM_KERNELS[kind]
    if kernel == 'mixed':
        kernel = 'broad' if kind in P.SIM_SUSTAINED else 'sharp'
    scale = P.SIM_KERNEL_WIDTH.get(kernel, 1)
    return [(latency, width * scale, amplitude) for latency, width, amplitude in components]


def true_trf(code: str, case: dict, n_bands: int, rng: np.random.Generator) -> np.ndarray:
    """The true TRF of one predictor, (bands, lags), before scaling to its share of the signal; zero for null
    predictors and inactive bands. Jittered per subject in latency (the amplitude jitter is applied in
    simulate_subject, after the scaling to the predictor's share). case['kernel']='real' uses, for the
    acoustic predictors, a template from the real-data fits (Das et al. 2020 NeuroImage); the linguistic ones keep
    the 'cortical' shapes (their real fits come after the simulations)."""
    time = lags().times
    kernel = np.zeros((n_bands, len(time)))
    if code not in P.SIM_TRUTHS[case['truth']]:
        return kernel
    kind = KINDS[code]
    jitter_t = rng.normal(0, P.SIM_JITTER['latency'])
    if case['kernel'] == 'real' and kind in ('envelope', 'onset'):
        template = _real_trf_templates()[kind]
        shape = np.interp(time, time + jitter_t, template)
    else:
        shape = np.zeros(len(time))
        for latency, width, a in kernel_shape(kind, 'cortical' if case['kernel'] == 'real' else case['kernel']):
            shape += a * np.exp(-0.5 * ((time - latency - jitter_t) / width) ** 2)
    if n_bands == 1:
        return shape[None, :]
    active = case['active_bands']
    weights = np.zeros(n_bands)
    order = np.argsort(np.abs(np.arange(n_bands) - n_bands // 2 + 0.5))  # bands nearest the middle first
    weights[order[:active]] = np.hanning(active + 2)[1:-1] if active > 1 else 1
    return weights[:, None] * shape[None, :]


# --- Real-fit TRF template (Das et al. 2020 NeuroImage, "Dataset III" recipe, step 2) ---
_REAL_TRF_TEMPLATES: dict[str, np.ndarray] = {}


def _real_trf_templates() -> dict[str, np.ndarray]:
    """The group-mean TRF time course of the 8-band envelope and onsets, from the real-data fits of the reference
    strategy (P.BASE_NAME) at the acoustic level: each subject's TRF averaged over the ROI sensors (from the real-data
    summary) and summed over bands, then averaged over subjects, put on the simulation's lags and peak-normalised to
    1. {'envelope': (lags,), 'onset': (lags,)}"""
    if _REAL_TRF_TEMPLATES:
        return _REAL_TRF_TEMPLATES
    import pickle
    import alice
    folder = alice.results_dir() / 'real'
    summary = alice.results_dir() / 'real_summary.pickle'
    paths = sorted((folder / P.ROI_LEVEL / P.BASE_NAME).glob('sub-*.pickle'))
    if not paths or not summary.exists():
        raise RuntimeError(f"kernel='real' needs the real-data fits at the {P.ROI_LEVEL!r} level and their summary "
                           f"({folder}): run the real data's {P.ROI_LEVEL} level first")
    roi = pickle.loads(summary.read_bytes())['roi']
    for kind, code in [('envelope', 'gammatone-8'), ('onset', 'gammatone-on-8')]:
        courses = []
        for path in paths:
            fit = pickle.loads(path.read_bytes())
            index = [fit['sensors'].index(s) for s in roi]
            h = fit['trf'][code][index].astype(float).mean(0)  # (bands, lags)
            courses.append(h.sum(0) if h.ndim == 2 else h)
        mean = np.interp(lags().times, fit['trf_time'], np.mean(courses, axis=0))
        _REAL_TRF_TEMPLATES[kind] = mean / (np.abs(mean).max() + 1e-12)
    return _REAL_TRF_TEMPLATES


# --- EEG ---

def simulate_subject(case: dict, subject: int, generated: bool = False, seed: int = 0) -> dict:
    """One simulated subject. Returns the EEG `y` (sensor, time), the predictors `xs` (list, model order), the true
    TRFs `h_true` (list, same order, sensor x [band x] lag, in the units of y per unit of x), the predictor codes and
    the noiseless signal."""
    rng = np.random.default_rng([seed, subject])
    codes = P.SIM_MODELS[case['model']]
    unrelated = tuple(case.get('unrelated', ()))
    make = generated_predictors if generated else alice_predictors
    xs = make(codes, case['minutes'], rng, unrelated)
    n_time = min(len(x.time) for x in xs.values())
    signal = np.zeros(n_time)
    h_true = []
    for code in codes:
        x = xs[code].get_data(('frequency', 'time')) if xs[code].ndim == 2 else xs[code].get_data('time')
        x2 = x[..., :n_time] if x.ndim == 2 else x[None, :n_time]
        h = true_trf(code, case, x2.shape[0], rng)
        part = _convolve(x2, h)
        if np.any(part):  # its share of the signal: SD = its gain, varied per subject (SIM_JITTER)
            gain = case['linguistic_gain'] if code in P.LINGUISTIC_CODES else 1.0
            scale = gain * (1 + rng.normal(0, P.SIM_JITTER['amplitude'])) / part.std()
            h, part = h * scale, part * scale
        h_true.append(h if x.ndim == 2 else h[0])
        signal += part
    xs = [xs[code].sub(time=(0, n_time / P.FS)) for code in codes]
    # spread over sensors: one source with a positive, smooth topography
    topography = 1 + 0.3 * rng.standard_normal(case['n_sensors'])
    clean = topography[:, None] * signal[None, :]
    noise = _noise(case, n_time, rng)
    noise *= clean.std(1, keepdims=True) / noise.std(1, keepdims=True) * np.sqrt(1 / case['target_r'] ** 2 - 1)
    sensor = Scalar('sensor', np.arange(case['n_sensors']))
    time = UTS(0, 1 / P.FS, n_time)
    y = NDVar(clean + noise, (sensor, time), 'eeg')
    h_true = [topography[:, None, None] * h[None] if h.ndim == 2 else topography[:, None] * h[None] for h in h_true]
    return {'y': y, 'xs': xs, 'h_true': h_true, 'codes': list(codes), 'clean': NDVar(clean, (sensor, time), 'clean')}


def _convolve(x: np.ndarray, h: np.ndarray) -> np.ndarray:
    "Sum over bands of x (bands, time) convolved with h (bands, lags), lags starting at TSTART"
    n = x.shape[1]
    i0 = int(round(P.TSTART * P.FS))
    out = np.zeros(n)
    for band in range(x.shape[0]):
        if not np.any(h[band]):
            continue
        full = np.convolve(x[band], h[band])  # out[t] = sum_k x[t - k] h[k], k = 0 .. n_lags-1 -> lag i0 + k
        if i0 < 0:
            out += full[-i0:-i0 + n] if -i0 + n <= len(full) else np.pad(full[-i0:], (0, n - len(full) + i0))
        else:
            out[i0:] += full[:n - i0]
    return out


def _noise(case: dict, n_time: int, rng: np.random.Generator) -> np.ndarray:
    n_sensors = case['n_sensors']
    if case['noise'] == 'real':  # real Alice EEG, time-reversed (Das et al. 2020 NeuroImage, Dataset III)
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


# --- Real EEG as noise (Das et al. 2020 NeuroImage, "Dataset III" recipe) ---
#
# Instead of a synthetic noise process, real Alice EEG (every subject, processed as for the real-data fits),
# reversed in time so that no real response to the story can line up with the simulated predictors. The pool is
# built once per process; each simulated subject gets a random slice and a random subset of the real sensors.
_REAL_NOISE_POOL: list[np.ndarray] = []


def _build_real_noise_pool() -> np.ndarray:
    "Every subject's Alice EEG concatenated, reversed in time, z-scored per sensor: (sensor, time)"
    import alice
    chunks = []
    for subject in alice.subjects():
        eeg, _ = alice.load_subject(subject, [])
        chunks.append(eeg.get_data(('sensor', 'time')))
    pool = np.concatenate(chunks, axis=1)[:, ::-1].copy()
    pool -= pool.mean(axis=1, keepdims=True)
    pool /= pool.std(axis=1, keepdims=True) + 1e-12
    return np.ascontiguousarray(pool, dtype=np.float32)


def _real_noise(case: dict, n_time: int, rng: np.random.Generator) -> np.ndarray:
    if not _REAL_NOISE_POOL:
        _REAL_NOISE_POOL.append(_build_real_noise_pool())
    pool = _REAL_NOISE_POOL[0]
    n_real, total = pool.shape
    if n_time > total or case['n_sensors'] > n_real:
        raise ValueError(f"the real-EEG noise pool ({n_real} sensors, {total / P.FS:.0f} s) is too small for "
                         f"{case['n_sensors']} sensors and {n_time / P.FS:.0f} s")
    start = int(rng.integers(0, total - n_time + 1))
    sensors = np.sort(rng.choice(n_real, size=case['n_sensors'], replace=False))
    return pool[sensors, start:start + n_time].astype(np.float64)
