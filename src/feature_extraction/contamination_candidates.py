"""Continuous transient morphology measured before any physical event acceptance.

Raw cycle envelope measurements, no class labels or accepted dip scores.
The features describe local asymmetry, recurrence, oscillation, and location.
"""
import numpy as np
import pandas as pd
from scipy.signal import sosfiltfilt, find_peaks

CANDIDATE_FIELDS = (
    'height', 'relative_height', 'snr', 'duration', 'area', 'width20', 'width60',
    'neighbor_mirror', 'reference_mirror', 'signed_shift', 'distant_mirror',
    'recurrence_error', 'recurrence_strength', 'repeat_count', 'edge_distance',
    'neighbor_valid', 'position', 'sharpness', 'prominence', 'quality',
)
N_RANKED = 5
N_HEIGHT = 3


def cycle_morphology(signal, extractor):
    """Extract extrema on complete periods; use only raw waveform and carrier settings."""
    if len(signal) < max(22, extractor.config.fs / extractor.config.f_sig * 10):
        return []
    carrier = sosfiltfilt(extractor._cycle_filter, signal)
    crossings = np.flatnonzero((carrier[:-1] < 0) & (carrier[1:] >= 0)) + 1
    widths = np.diff(crossings)
    low, high = extractor._cycle_band
    valid = (widths >= .8 * extractor.config.fs / high) & (widths <= 1.15 * extractor.config.fs / low)
    if len(widths) < 10 or valid.mean() < .85:
        return []
    upper = np.maximum.reduceat(signal, crossings)[:-1].astype(float)
    lower = np.minimum.reduceat(signal, crossings)[:-1].astype(float)
    envelope = np.array([upper, -lower])
    envelope[:, ~valid] = np.nan
    amplitude = float(np.nanmedian((upper[valid] - lower[valid]) / 2))
    # Fixed signal-processing window, not the label's event acceptance thresholds.
    baseline = pd.DataFrame(envelope.T).rolling(window=81, center=True, min_periods=10).median().to_numpy().T
    depth = baseline - envelope
    return measure_morphology(depth, envelope, valid, amplitude)


def _runs(mask):
    return np.flatnonzero(np.diff(mask.astype(np.int8), prepend=0, append=0)).reshape(-1, 2)


def measure_morphology(depth, envelope, valid, amplitude):
    """Every local extremum is eligible; no physical accept/reject flag is computed."""
    candidates = []
    n = len(valid)
    for side in (0, 1):
        values = depth[side]
        other = depth[1-side]
        raw_other = envelope[1-side]
        noise = max(1., float(1.4826 * np.nanmedian(np.abs(values - np.nanmedian(values)))))
        v = np.nan_to_num(values, nan=-1e6)
        # Include boundary maxima explicitly; 8 ADC is only a feature extraction floor.
        peaks, props = find_peaks(np.r_[-1e6, v, -1e6], height=8., prominence=2.)
        for k, pi in enumerate(peaks):
            p = pi - 1
            h = float(v[p])
            # Continuous run morphology at relative levels. The lower floor prevents noise
            # from breaking up an otherwise coherent excursion.
            mask = v >= max(4., .014 * amplitude, .40 * h)
            mask[1:-1] |= mask[:-2] & mask[2:] & valid[1:-1]
            if not mask[p]:
                continue
            runs = _runs(mask)
            containing = np.searchsorted(runs[:, 1], p, side='right')
            a, b = runs[containing]
            duration = int(b-a)
            # Repeated similar excursions: nearest mismatch to an equally spaced triplet,
            # measured continuously, along with their relative strength.
            offsets = runs[:, 0] - a
            others = offsets[np.abs(offsets) >= 2]
            err = 30.
            strength = 0.
            for lag in others:
                left_err = np.abs(offsets - 2 * lag)
                right_err = np.abs(offsets + lag)
                mismatch = float(min(left_err.min(), right_err.min()))
                err = min(err, mismatch)
                strength = max(strength, float(np.exp(-mismatch/2)))
            l, r = max(0,a-12), min(n,b+12)
            near = np.nanmax(other[l:r]) if np.isfinite(other[l:r]).any() else 0.
            before, after = raw_other[l:a], raw_other[b:r]
            ref_mirror = 0.
            if np.isfinite(before).sum() >= 3 and np.isfinite(after).sum() >= 3:
                ref = min(np.nanmedian(before), np.nanmedian(after))
                if np.isfinite(raw_other[a:b]).any():
                    ref_mirror = max(0., float(ref - np.nanmin(raw_other[a:b]))) / h
            med = np.nanmedian(values[a:b])
            signed_shift = -np.nanmedian(other[a:b]) / max(med,1.) if np.isfinite(other[a:b]).any() else np.nan
            other_runs = _runs(np.nan_to_num(other, nan=-1e6) >= max(4., .014*amplitude, .35*h))
            distant = 0.
            for c,d in other_runs:
                width = d-c
                similarity = min(width/max(duration,1),duration/max(width,1))
                # Width similarity is soft, not a binary duration acceptance check.
                distant=max(distant,float(np.nanmax(other[c:d]))/h * similarity**.25)
            def width_at(frac):
                m = v >= frac*h
                left=right=p
                while left>0 and m[left-1]:left-=1
                while right+1<n and m[right+1]:right+=1
                return right-left+1
            edge = min(a,n-b)
            valid_neighbors = (float(valid[a-1]) if a>0 else 0.) + (float(valid[b]) if b<n else 0.)
            area = float(np.nansum(values[a:b])) / (h*duration)
            mirror = max(0., near/h, ref_mirror)
            # Smooth quality score ranks candidates but never declares a defect.
            quality = h / (1 + 3*mirror**2 + 2*max(0., signed_shift)**2 + 3*distant**2)
            quality /= 1 + 3*strength + (duration/24.)**4
            quality *= min(1., (edge+1)/3) * min(1., h/(5*noise))
            row = (h,h/max(amplitude,1.),h/noise,duration,area,width_at(.2),width_at(.6),near/h,
                   ref_mirror,signed_shift,distant,err,strength,len(others),edge,valid_neighbors,
                   p/max(n-1,1),h/max(duration,1),float(props['prominences'][k]),quality)
            candidates.append(row)
    return candidates


def summarize_candidates(candidates_by_channel):
    """Preserve joint morphology of each candidate across channels."""
    rows=[]
    for channel, candidates in candidates_by_channel.items():
        for c in candidates:rows.append((*c,channel))
    fields=(*CANDIDATE_FIELDS,'channel')
    result={}
    action=[('quality',N_RANKED),('height',N_HEIGHT)]
    for field, count in action:
        j=fields.index(field)
        order=sorted(rows,key=lambda v:(v[j],v[0]),reverse=True)
        for k in range(count):
            vals=order[k] if k<len(order) else (np.nan,)*len(fields)
            result.update({f'morph_{field}_{k+1}_{name}':v for name,v in zip(fields,vals)})
    return result

MORPHOLOGY_COLUMNS = tuple(
    f'morph_{rank}_{k+1}_{field}'
    for rank, count in (('quality', N_RANKED), ('height', N_HEIGHT))
    for k in range(count)
    for field in (*CANDIDATE_FIELDS, 'channel')
)


def candidate_array(frame):
    """A single consistent schema independent of CSV column ordering."""
    missing = set(MORPHOLOGY_COLUMNS) - set(frame)
    if missing:
        raise ValueError('Не найдены морфологические признаки (схема v4). Пересчитайте raw.')
    return frame.loc[:, list(MORPHOLOGY_COLUMNS)].to_numpy(float).reshape(
        len(frame), N_RANKED + N_HEIGHT, len(CANDIDATE_FIELDS) + 1
    )


EVIDENCE_FIELDS = ('depth', 'snr', 'duration', 'mirror', 'shift', 'distant_mirror',
                   'recurrence', 'edge', 'neighbors')


def oriented_candidate_inputs(candidates):
    """Deterministic, label-independent orientation of nine candidate measurements."""
    idx = {name: i for i, name in enumerate(CANDIDATE_FIELDS)}
    def q(name):
        return candidates[:, :, idx[name]]
    # Scale and orient evidence; these scales are not hard acceptance thresholds.
    z = np.stack([
        q('height') / 40., np.log1p(np.maximum(q('snr'), 0.)) / 3.,
        -q('duration') / 20.,
        -np.maximum(q('neighbor_mirror'), q('reference_mirror')) / .5,
        -q('signed_shift') / .7, -q('distant_mirror') / .6,
        np.minimum(q('recurrence_error'), 10.) / 3.,
        np.minimum(q('edge_distance'), 5.) / 4., q('neighbor_valid') / 2.,
    ], axis=-1)
    mask = np.isfinite(z).all(axis=-1)
    return np.nan_to_num(z, nan=0., posinf=20., neginf=-20.).clip(-20., 20.), mask
