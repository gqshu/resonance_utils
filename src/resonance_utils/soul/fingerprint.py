"""Musical fingerprint of a track, and how close another track's is (numpy/scipy only).

    python -m resonance_utils.soul.fingerprint ref.mp3 [--out ref.fingerprint.json]
    python -m resonance_utils.soul.fingerprint take.wav --ref ref.fingerprint.json

Key-independent where it matters: renders may use another key root, so the scale fit and mode are
compared, not the root. Each feature has a tolerance; closeness = 1 - mean(min(1, |diff| / tol)).
"""

import argparse
import json
import sys

import numpy as np
from scipy import ndimage, signal

NAMES = ["C", "C#", "D", "D#", "E", "F", "F#", "G", "G#", "A", "A#", "B"]
BANDS = [(20, 60), (60, 120), (120, 250), (250, 500), (500, 1000), (1000, 2000), (2000, 4000),
         (4000, 8000), (8000, 16000)]
MAJ = np.array([6.35, 2.23, 3.48, 2.33, 4.38, 4.09, 2.52, 5.19, 2.39, 3.66, 2.29, 2.88])
MIN = np.array([6.33, 2.68, 3.52, 5.38, 2.60, 3.53, 2.54, 4.75, 3.98, 2.69, 3.34, 3.17])
MINOR_PENTA = (0, 3, 5, 7, 10)


def _db(v):
    return 20 * np.log10(np.maximum(v, 1e-12))


def load(path):
    import soundfile as sf
    x, sr = sf.read(path, always_2d=True)
    if x.shape[1] == 1:
        x = np.repeat(x, 2, 1)
    return x[:, :2].astype(np.float64), sr


def fingerprint(x, sr):
    L, R = x[:, 0], x[:, 1]
    mono = 0.5 * (L + R)
    # trim leading/trailing near-silence so fades don't skew levels
    env = np.abs(mono)
    on = np.where(env > env.max() * 1e-3)[0]
    mono, L, R = (s[on[0]:on[-1] + 1] for s in (mono, L, R))
    dur = len(mono) / sr
    fp = dict(duration_s=round(dur, 1))

    fp["rms_dbfs"] = round(float(_db(np.sqrt(np.mean(mono ** 2)))), 1)
    fp["crest_db"] = round(float(_db(np.abs(mono).max())) - fp["rms_dbfs"], 1)
    h4 = int(0.4 * sr)
    n4 = len(mono) // h4
    st = _db(np.sqrt(np.mean(mono[:n4 * h4].reshape(n4, h4) ** 2, 1)))
    st = st[st > st.max() - 40]
    fp["short_term_range_db"] = round(float(np.percentile(st, 95) - np.percentile(st, 10)), 1)
    w30 = 30 * sr
    fp["level_curve_30s_db"] = [round(float(_db(np.sqrt(np.mean(mono[i:i + w30] ** 2)))), 1)
                                for i in range(0, len(mono) - sr, w30)]
    fp["side_to_mid_db"] = round(float(_db(np.sqrt(np.mean((L - R) ** 2)) / np.sqrt(np.mean((L + R) ** 2)))), 1)

    sos_sub = signal.butter(4, 60, "low", fs=sr, output="sos")
    sub = signal.sosfilt(sos_sub, mono)
    fp["sub_curve_30s_db"] = [round(float(_db(np.sqrt(np.mean(sub[i:i + w30] ** 2)))), 1)
                              for i in range(0, len(mono) - sr, w30)]
    f, P = signal.welch(mono, sr, nperseg=16384)
    tot = P.sum()
    fp["band_share_db"] = [round(float(10 * np.log10(P[(f >= a) & (f < b)].sum() / tot + 1e-20)), 1) for a, b in BANDS]
    fp["centroid_hz"] = round(float((f * P).sum() / tot))

    # STFT: chroma, harmony movement, flux
    nfft, hop = 8192, 2048
    fS, _, Z = signal.stft(mono, sr, nperseg=nfft, noverlap=nfft - hop, boundary=None)
    mag = np.abs(Z)
    fr = sr / hop
    sel = (fS >= 55) & (fS <= 2000)
    pc = np.round(69 + 12 * np.log2(fS[sel] / 440.0)).astype(int) % 12
    C = np.stack([(mag[sel][pc == k] ** 2).sum(0) for k in range(12)])
    C = C / np.maximum(C.sum(0, keepdims=True), 1e-20)
    g = C.mean(1)
    cands = [(np.corrcoef(g, np.roll(prof, k))[0, 1], NAMES[k], mode)
             for k in range(12) for prof, mode in ((MAJ, "major"), (MIN, "minor"))]
    corr, root, mode = max(cands)
    fp["key"] = dict(root=root, mode=mode, corr=round(float(corr), 3))
    fp["pentatonic_fit"] = round(float(max(sum(g[(r + i) % 12] for i in MINOR_PENTA) for r in range(12))), 3)
    w2 = int(2 * fr)
    C2 = np.stack([C[:, i:i + w2].mean(1) for i in range(0, C.shape[1] - w2, w2)], 1)
    fp["chroma_change_2s"] = round(float(np.median(np.linalg.norm(np.diff(C2, axis=1), axis=0))), 3)

    lm = np.log1p(1000 * mag[(fS > 30) & (fS < 8000)])
    flux = np.maximum(np.diff(lm, axis=1), 0).sum(0)
    flux = np.maximum(flux - signal.medfilt(flux, 31), 0)
    ac = np.correlate(flux - flux.mean(), flux - flux.mean(), "full")[len(flux) - 1:]
    ac /= ac[0]
    lags = np.arange(len(ac)) / fr
    rng = (lags > 60 / 180) & (lags < 60 / 40)
    i = np.argmax(ac[rng])
    fp["tempo_bpm"] = round(float(60 / lags[rng][i]), 1)
    fp["pulse_strength"] = round(float(ac[rng][i]), 3)
    pk, _ = signal.find_peaks(flux, height=np.percentile(flux, 90), distance=max(1, int(0.1 * fr)))
    fp["onsets_per_min"] = round(len(pk) / (dur / 60), 1)

    # sustained vs percussive (median-filter HPSS)
    Hh = ndimage.median_filter(mag, size=(1, 31))
    Pp = ndimage.median_filter(mag, size=(31, 1))
    m = Hh ** 2 / (Hh ** 2 + Pp ** 2 + 1e-20)
    eh, ep = np.sum((mag * m) ** 2), np.sum((mag * (1 - m)) ** 2)
    fp["harmonic_share"] = round(float(eh / (eh + ep)), 3)

    # envelope modulation 250-2000 Hz: slow swells vs the 4-12 Hz band (EEG-relevant)
    sos = signal.butter(4, [250, 2000], "band", fs=sr, output="sos")
    e = signal.resample_poly(np.abs(signal.sosfiltfilt(sos, mono)), 1, sr // 100)
    e = e / max(e.mean(), 1e-12) - 1
    fm, Pm = signal.welch(e, 100, nperseg=min(len(e), 6400))
    df = fm[1] - fm[0]
    fp["mod_slow_0p05_0p5"] = round(float(Pm[(fm >= 0.05) & (fm < 0.5)].sum() * df), 4)
    fp["mod_4_12hz"] = round(float(Pm[(fm >= 4) & (fm < 12)].sum() * df), 4)
    fp.update(tremble(np.stack([L, R], 1), sr))
    return fp


# --- tremble: SA3's text-mode artefact (heard as a trembling, warbling sound) -------------------------
def _wobble_db(x, sr, lo, hi):
    """dB RMS of the 3-12 Hz level wobble of one band (slow level changes removed)."""
    sos = signal.butter(4, [lo, hi], "band", fs=sr, output="sos")
    e = np.abs(signal.hilbert(signal.sosfiltfilt(sos, x)))
    e = np.log(np.maximum(signal.resample_poly(e, 200, sr), 0) + 1e-6)
    e = e - signal.savgol_filter(e, 401, 2)
    f, P = signal.welch(e, 200, nperseg=1024)
    return float(8.686 * np.sqrt(P[(f >= 3) & (f <= 12)].sum() * (f[1] - f[0])))


def tremble(x, sr, max_s=240):
    """tremolo_db: 3-12 Hz level wobble 250 Hz-2 kHz; warble_db: median of the same over 1/3-octave
    bands 200 Hz-4 kHz (a narrow-band warble); lr_corr: median 50 ms L/R correlation. On the middle
    `max_s` seconds at 16 kHz. Reference: 1.1 / 2.2 dB / 0.89; SA3 text takes: 1.4-2.3 / 2.5-3.3 / 0-0.5."""
    n = len(x)
    if n > max_s * sr:
        a = (n - max_s * sr) // 2
        x = x[a:a + max_s * sr]
    from math import gcd
    g = gcd(16000, sr)
    y = signal.resample_poly(x, 16000 // g, sr // g, axis=0)
    m = y.mean(1)
    edges = 200 * 2 ** (np.arange(0, 13) / 3)
    k = int(0.05 * 16000)
    nb = len(y) // k
    a_, b_ = y[:nb * k, 0].reshape(nb, k), y[:nb * k, 1].reshape(nb, k)
    a_ = a_ - a_.mean(1, keepdims=True)
    b_ = b_ - b_.mean(1, keepdims=True)
    c = (a_ * b_).sum(1) / np.sqrt((a_ * a_).sum(1) * (b_ * b_).sum(1) + 1e-20)
    return dict(tremolo_db=round(_wobble_db(m, 16000, 250, 2000), 2),
                warble_db=round(float(np.median([_wobble_db(m, 16000, lo, hi) for lo, hi in zip(edges[:-1], edges[1:])])), 2),
                lr_corr=round(float(np.median(c)), 2))


# feature -> (difference function, tolerance, what it says)
def _tempo_diff(a, b):
    return min(abs(np.log(a / (b * k))) for k in (0.5, 1, 2))


COMPARE = {
    "pentatonic_fit": (lambda a, b: a - b, 0.10, "share of chroma in one minor pentatonic"),
    "mode": (lambda a, b: 0.0 if a == b else 1.0, 1.0, "major/minor"),
    "harmonic_share": (lambda a, b: a - b, 0.05, "sustained vs percussive"),
    "centroid_hz": (lambda a, b: np.log(a / b), 0.35, "brightness (log ratio)"),
    "band_share_db": (lambda a, b: float(np.mean(np.abs(np.array(a[:8]) - np.array(b[:8])))), 3.0,
                      "spectral balance 20 Hz-8 kHz (mean |dB|)"),
    "side_to_mid_db": (lambda a, b: a - b, 4.0, "stereo width"),
    "short_term_range_db": (lambda a, b: a - b, 4.0, "dynamics"),
    "chroma_change_2s": (lambda a, b: a - b, 0.10, "harmonic movement"),
    "tempo_bpm": (_tempo_diff, 0.10, "pulse tempo (octave-tolerant log ratio)"),
    "pulse_strength": (lambda a, b: a - b, 0.10, "how strong the pulse is"),
    "onsets_per_min": (lambda a, b: np.log(max(a, 1) / max(b, 1)), 0.4, "note/attack density (log ratio)"),
    "mod_4_12hz": (lambda a, b: np.log(max(a, 1e-5) / max(b, 1e-5)), 0.7, "4-12 Hz envelope modulation (log ratio)"),
    "tremolo_db": (lambda a, b: a - b, 0.3, "tremble: 3-12 Hz level wobble"),
    "warble_db": (lambda a, b: a - b, 0.3, "tremble: narrow-band warble"),
    "lr_corr": (lambda a, b: a - b, 0.2, "stereo coherence (swirl when low)"),
}


def _arc_diff(a, b, n=24):
    """1 - correlation of two 30 s curves, each stretched to n points (the form, whatever the length)."""
    ia, ib = (np.interp(np.linspace(0, len(c) - 1, n), np.arange(len(c)), c) for c in (a, b))
    if ia.std() < 1e-6 or ib.std() < 1e-6:
        return 1.0
    return float(1 - np.corrcoef(ia, ib)[0, 1])


# compared only when both tracks are long enough to have a form (>= 6 half-minutes)
ARC = {
    "level_curve_30s_db": (_arc_diff, 0.4, "loudness arc (1 - correlation, stretched to the same length)"),
    "sub_curve_30s_db": (_arc_diff, 0.4, "sub-bass arc: when the waves come (1 - correlation)"),
}


def compare(fp, ref):
    rows, pen = [], []
    items = list(COMPARE.items())
    items += [(k, v) for k, v in ARC.items() if len(fp.get(k, [])) >= 6 and len(ref.get(k, [])) >= 6]
    for k, (fn, tol, what) in items:
        a = fp["key"]["mode"] if k == "mode" else fp[k]
        b = ref["key"]["mode"] if k == "mode" else ref[k]
        d = float(fn(a, b))
        p = min(1.0, abs(d) / tol)
        pen.append(p)
        rows.append(dict(feature=k, take=a, ref=b, diff=round(d, 3), tol=tol, ok=abs(d) <= tol, what=what))
    return dict(closeness=round(1 - float(np.mean(pen)), 3), within_tol=sum(r["ok"] for r in rows),
                of=len(rows), rows=rows)


def print_compare(c, log=print):
    log(f"  closeness {c['closeness']:.2f}  ({c['within_tol']}/{c['of']} features within tolerance)")
    for r in c["rows"]:
        a, b = r["take"], r["ref"]
        if isinstance(a, list):
            a, b = "…", "…"
        log(f"    {'ok ' if r['ok'] else 'OFF'} {r['feature']:20s} take {a!s:>8} ref {b!s:>8}  diff {r['diff']:+.3f} "
            f"(tol {r['tol']:g})  {r['what']}")


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("files", nargs="+")
    ap.add_argument("--out", help="write the (single) file's fingerprint here")
    ap.add_argument("--ref", help="reference fingerprint JSON to compare against")
    a = ap.parse_args(argv)
    ref = json.load(open(a.ref)) if a.ref else None
    for path in a.files:
        fp = fingerprint(*load(path))
        print(path)
        if ref:
            print_compare(compare(fp, ref))
        else:
            print(json.dumps(fp, indent=1))
        if a.out:
            with open(a.out, "w") as fh:
                json.dump(dict(source=path.rsplit("/", 1)[-1], **fp), fh, indent=1)
    return 0


if __name__ == "__main__":
    sys.exit(main())
