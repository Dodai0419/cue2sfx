#!/usr/bin/env python3
"""cue2sfx: render a film's whole sound-effects track from a cue list, from code alone (no samples, nothing to
license), then prove it lands: decode check, loudness, true peak and every cue's onset time, without listening.

The 17 synthesised sounds come from cinematic-skill's build_sfx.py (MIT), with the two slow paths rewritten in
numpy (no scipy needed). The checks follow make-the-film's "sound you cannot hear" delivery rules. See NOTICE.

  python cue2sfx.py render cues.json -o sfx.wav
  python cue2sfx.py check sfx.wav --cues cues.json
  python cue2sfx.py demo
"""
from __future__ import annotations

import argparse
import inspect
import json
import pathlib
import re
import subprocess
import sys

import numpy as np

SR = 48000
BLOCK = 4096
HOP = BLOCK // 2


# ---------------------------------------------------------------- primitives
def n_of(sec):
    return int(sec * SR)


def envelope(points, n):
    """Piecewise-linear envelope over n samples; points are (fraction 0..1, gain)."""
    return np.interp(np.linspace(0.0, 1.0, n), [p[0] for p in points], [p[1] for p in points])


def sweep(a, b, n, curve=1.0):
    return a + (b - a) * np.linspace(0.0, 1.0, n) ** curve


def _band_mask(freqs, lo, hi, tilt):
    mask = np.zeros_like(freqs)
    mask[(freqs >= lo) & (freqs <= hi)] = 1.0
    lower = (freqs < lo) & (freqs > lo / 2)
    if lower.any():
        mask[lower] = 0.5 - 0.5 * np.cos(np.pi * (freqs[lower] - lo / 2) / (lo / 2))
    upper = (freqs > hi) & (freqs < hi * 2)
    if upper.any():
        mask[upper] = 0.5 + 0.5 * np.cos(np.pi * (freqs[upper] - hi) / hi)
    if tilt:
        with np.errstate(divide="ignore"):
            mask *= np.where(freqs > 0, (np.maximum(freqs, 1.0) / 1000.0) ** tilt, 0.0)
    return mask


def band_noise(n, lo, hi, amp, seed, tilt=0.0):
    """Noise confined to a band whose corners may move over time (overlap-add spectral masking).
    Same samples as the per-hop loop in cinematic-skill, computed as one batch of FFTs."""
    rng = np.random.default_rng(seed)
    source = rng.standard_normal(n + BLOCK)
    starts = np.arange(0, n, HOP)
    frames = np.lib.stride_tricks.sliding_window_view(source, BLOCK)[starts] * np.hanning(BLOCK)
    freqs = np.fft.rfftfreq(BLOCK, 1.0 / SR)
    spec = np.fft.rfft(frames, axis=1)
    if np.isscalar(lo) and np.isscalar(hi):
        spec *= _band_mask(freqs, max(lo, 1.0), max(hi, 2.0), tilt)
    else:
        lo_arr, hi_arr = (np.full(n, v, np.float64) if np.isscalar(v) else np.asarray(v, np.float64) for v in (lo, hi))
        c = np.minimum(starts + HOP, n - 1)
        for i, (l, h) in enumerate(zip(np.maximum(lo_arr[c], 1.0), np.maximum(hi_arr[c], 2.0))):
            spec[i] *= _band_mask(freqs, l, h, tilt)
    y = np.fft.irfft(spec, BLOCK, axis=1)
    out = np.zeros((len(starts) + 2) * HOP)
    out[:len(starts) * HOP] += y[:, :HOP].reshape(-1)
    out[HOP:(len(starts) + 1) * HOP] += y[:, HOP:].reshape(-1)
    out = out[:n]
    peak = np.max(np.abs(out))
    return (out / peak if peak > 0 else out) * amp


def tone(n, freq, decay, partials=(1.0, 2.01, 3.03)):
    t = np.arange(n) / SR
    return sum((0.6 ** i) * np.sin(2 * np.pi * freq * r * t) for i, r in enumerate(partials)) * np.exp(-t / decay)


def hit(n, lo, hi, decay, seed):
    return band_noise(n, lo, hi, np.exp(-(np.arange(n) / SR) / decay), seed=seed)


def fade(x, a, b):
    """De-click: short linear fades at both ends (a truncated tail would otherwise be a step, and a step is a click)."""
    out = x.copy()
    na, nb = min(int(a * SR), len(out)), min(int(b * SR), len(out))
    if na > 0:
        out[:na] *= np.linspace(0, 1, na)
    if nb > 0:
        out[-nb:] *= np.linspace(1, 0, nb)
    return out


class Bed:
    def __init__(self, duration):
        self.n = int(duration * SR)
        self.buf = np.zeros((2, self.n))

    def add(self, sig, at, gain=1.0, pan=0.0):
        s = int(at * SR)
        if s >= self.n or len(sig) == 0:
            return
        sig = fade(sig[: self.n - s], 0.02, 0.02)
        e = s + len(sig)
        self.buf[0, s:e] += sig * gain * np.sqrt((1.0 - pan) / 2.0) * np.sqrt(2.0)
        self.buf[1, s:e] += sig * gain * np.sqrt((1.0 + pan) / 2.0) * np.sqrt(2.0)

    def render(self, path, headroom_db=-1.0):
        a = self.buf
        b, a_ = _hp_coeffs(28.0)
        for ch in range(2):
            a[ch] = _iir(a[ch], b, a_)
        peak = np.max(np.abs(a))
        if peak > 0:
            a = a / peak * (10 ** (headroom_db / 20))
        pcm = (a.T.reshape(-1) * 32767).astype(np.int16)
        path.parent.mkdir(parents=True, exist_ok=True)
        subprocess.run(["ffmpeg", "-y", "-v", "error", "-f", "s16le", "-ar", str(SR), "-ac", "2", "-i", "pipe:0",
                        "-c:a", "pcm_s24le", str(path)], input=pcm.tobytes(), check=True)


def _hp_coeffs(fc):
    alpha = 1.0 / (1.0 + 2 * np.pi * fc / SR)
    return (alpha, -alpha), alpha


def _iir(x, b, a, L=512):
    """y[n] = a*y[n-1] + b0*x[n] + b1*x[n-1]  (one-pole high-pass), solved exactly per block of L samples:
    inside a block it is a scaled cumulative sum, and only the block ends are carried in a loop."""
    u = b[0] * x
    u[1:] += b[1] * x[:-1]
    n = len(u)
    U = np.concatenate([u, np.zeros(-n % L)]).reshape(-1, L)
    k = np.arange(L)
    local = np.cumsum(U * a ** -k, axis=1) * a ** k
    carry, aL, prev = np.empty(len(U)), a ** L, 0.0
    for i, end in enumerate(local[:, -1]):
        carry[i] = prev
        prev = end + aL * prev
    return (local + np.outer(carry, a ** (k + 1))).reshape(-1)[:n]


_LEAD = n_of(.025)


def _lead(x):
    return np.concatenate([np.zeros(_LEAD), x])


# ---------------------------------------------------------------- sounds
def whoosh(seed):
    n = n_of(.55)
    return band_noise(n, sweep(300, 1400, n), sweep(1800, 6000, n), envelope([(0, 0), (.45, 1), (1, 0)], n) ** 1.5, seed=seed, tilt=-.4)


def pop(seed):
    n = n_of(.18); t = np.arange(n) / SR
    return np.sin(2 * np.pi * sweep(260, 150, n) * t) * np.exp(-t / .035) * .8 + hit(n, 1200, 5000, .01, seed) * .25


def slide(seed):
    n = n_of(1.4)
    return band_noise(n, 250, 1800, envelope([(0, 0), (.15, .8), (.85, .8), (1, 0)], n), seed=seed, tilt=-.6) * .8


def marker(seed):
    n = n_of(.45)
    amp = envelope([(0, 0), (.1, .9), (.8, .8), (1, 0)], n) * (1 + .25 * np.sin(2 * np.pi * 23 * np.arange(n) / SR))
    return band_noise(n, 1800, 5200, amp, seed=seed, tilt=.3) * .7


def pencil(seed, dur=1.6):
    n = n_of(dur); t = np.arange(n) / SR
    rng = np.random.default_rng(seed)
    stroke = np.abs(np.sin(np.pi * (7 + rng.uniform(-1.5, 1.5)) * t + rng.uniform(0, 3))) ** .6
    amp = stroke * (1 + .3 * np.sin(2 * np.pi * rng.uniform(13, 19) * t)) * envelope([(0, 0), (.06, 1), (.9, .85), (1, 0)], n)
    return band_noise(n, 2400, 8500, amp, seed=seed, tilt=.2) * .55 + band_noise(n, 600, 1800, amp * .3, seed=seed + 1) * .3


def tick(seed):
    n = n_of(.16)
    return _lead(band_noise(n, 2500, 9000, envelope([(0, 0), (.1, 1), (.35, .3), (.45, .9), (1, 0)], n), seed=seed, tilt=.2) * .7)


def snip(seed):
    rng = np.random.default_rng(seed); n = n_of(.07)
    return _lead(tone(n, rng.uniform(2600, 3600), .006, (1.0, 1.52)) * .5 + hit(n, 3000, 10000, .004, seed) * .8)


def click(seed):
    n = n_of(.11); out = np.zeros(n)
    a = hit(n_of(.012), 2500, 9000, .0018, seed) + tone(n_of(.012), 3400, .0015, (1.0,)) * .4
    out[:len(a)] += a
    b = hit(n_of(.01), 2000, 7000, .0015, seed + 1) * .6
    out[n_of(.075):n_of(.075) + len(b)] += b
    return _lead(out)


def stamp(seed):
    n = n_of(.4); t = np.arange(n) / SR
    return np.sin(2 * np.pi * sweep(120, 55, n) * t) * np.exp(-t / .07) + hit(n, 400, 3500, .025, seed) * .8


def impact(seed):
    n = n_of(1.2); t = np.arange(n) / SR
    return np.sin(2 * np.pi * sweep(90, 42, n, .6) * t) * np.exp(-t / .35) + band_noise(n, 200, 2500, np.exp(-t / .12), seed=seed) * .35


def boom(seed):
    n = n_of(2.4); t = np.arange(n) / SR
    sub = np.sin(2 * np.pi * sweep(70, 30, n, .5) * t) * np.exp(-t / .8)
    return sub * 1.1 + hit(n, 500, 7000, .05, seed) * .5 + band_noise(n, 60, 400, np.exp(-t / .9), seed=seed + 3) * .4


def ticks(seed):
    n = n_of(1.4); out = np.zeros(n); rng = np.random.default_rng(seed)
    for at in np.cumsum(np.linspace(.04, .11, 18)):      # decelerating, like a counter settling
        s = n_of(at)
        if s >= n:
            break
        c = tone(n_of(.03), 2400 + rng.uniform(-150, 150), .004, (1.0, 2.3))
        out[s:s + len(c)] += c[: n - s]
    return out * .8


def shimmer(seed):
    n = n_of(1.0); out = np.zeros(n); rng = np.random.default_rng(seed)
    for i in range(14):
        s = n_of(i * .05 + rng.uniform(0, .02)); c = tone(n_of(.12), rng.uniform(1600, 3400), .03, (1.0, 2.0))
        out[s:s + len(c)] += c[: n - s] * .5
    return out


def drop(seed):
    n = n_of(.6)
    whistle = np.sin(2 * np.pi * np.cumsum(sweep(900, 120, n, .7)) / SR) * envelope([(0, .2), (.3, 1), (1, 0)], n)
    w = whoosh(seed); out = np.zeros(max(n, len(w)))
    out[:n] += whistle * .5; out[:len(w)] += w * .5
    return out


def riser(seed, dur=2.0):
    """Noise band sweeping up plus a climbing low tone; starts at the cue, peaks at t + dur."""
    n = n_of(dur); t = np.arange(n) / SR
    env = (t / dur) ** 2.4
    out = band_noise(n, sweep(250, 1800, n), sweep(1200, 9000, n), env, seed=seed) * .7 + np.sin(2 * np.pi * np.cumsum(sweep(70, 260, n, 1.4)) / SR) * env * .5
    out[-n_of(.02):] *= np.linspace(1, 0, n_of(.02))
    return out


def heartbeat(seed):
    n = n_of(.75); t = np.arange(n) / SR

    def thump(at, f0, amp):
        tt = np.clip(t - at, 0, None)
        return np.sin(2 * np.pi * sweep(f0, f0 * .55, n, .6) * tt) * np.exp(-tt / .09) * (t >= at) * amp
    return thump(.02, 62, 1.0) + thump(.24, 55, .7)


def clock(seed, dur=4.0):
    n = n_of(dur); out = np.zeros(n)
    for k, at in enumerate(np.arange(.02, dur - .05, 1.0)):
        s = n_of(at); seg = hit(n_of(.05), 1800 if k % 2 == 0 else 1300, 5200, .012, seed + k)
        out[s:s + len(seg)] += seg[: n - s] * .8
    return out


SOUNDS = dict(whoosh=whoosh, pop=pop, slide=slide, marker=marker, pencil=pencil, tick=tick, snip=snip, click=click,
              stamp=stamp, impact=impact, boom=boom, ticks=ticks, shimmer=shimmer, drop=drop, riser=riser,
              heartbeat=heartbeat, clock=clock)


def room_tone(total, spans):
    """Quiet room: low filtered noise, faded in and out over each span."""
    n = n_of(total); gate = np.zeros(n)
    for a, b in spans:
        ia, ib = n_of(a), min(n_of(b), n)
        if ib <= ia:
            continue
        g = np.ones(ib - ia); fi, fo = min(n_of(1.2), len(g) // 3), min(n_of(.4), len(g) // 3)
        g[:fi] = np.linspace(0, 1, fi); g[len(g) - fo:] = np.linspace(1, 0, fo)
        gate[ia:ib] = g
    return band_noise(n, 70, 420, np.ones(n), seed=77) * .3 * gate


# ---------------------------------------------------------------- track
def build(cues):
    """The stereo bed for a cue list ({"duration", "cues": [{"type","t","gain"?,"dur"?}], "room_tone"?}), unfiltered."""
    unknown = sorted({c["type"] for c in cues["cues"]} - SOUNDS.keys())
    if unknown:
        sys.exit(f"unknown cue kinds: {unknown} (have {sorted(SOUNDS)})")
    bed = Bed(cues["duration"])
    for i, c in enumerate(cues["cues"]):
        fn = SOUNDS[c["type"]]
        kw = {"dur": c["dur"]} if "dur" in c and "dur" in inspect.signature(fn).parameters else {}
        bed.add(fn(seed=100 + i, **kw), max(c["t"], 0), gain=c.get("gain", 1.0), pan=((i * 37) % 11 - 5) / 20)
    if cues.get("room_tone"):
        bed.add(room_tone(cues["duration"], cues["room_tone"]), 0, gain=.22)
    return bed


# ---------------------------------------------------------------- checks (make-the-film: measure what you cannot hear)
def decode(path):
    r = subprocess.run(["ffmpeg", "-v", "error", "-xerror", "-i", str(path), "-map", "0:a:0", "-ac", "1", "-ar", str(SR), "-f", "f32le", "-"],
                       capture_output=True)
    return np.frombuffer(r.stdout, np.float32), r.returncode == 0 and not r.stderr.strip()


def loudness(path):
    err = subprocess.run(["ffmpeg", "-hide_banner", "-nostats", "-i", str(path), "-map", "0:a:0", "-af", "ebur128=peak=true", "-f", "null", "-"],
                         capture_output=True, text=True).stderr
    summary = err[err.rfind("Summary:"):]
    num = lambda pat: float(m.group(1)) if (m := re.search(pat, summary, re.S)) else float("nan")
    return num(r"I:\s+(-?[\d.]+) LUFS"), num(r"True peak:.*?Peak:\s+(-?[\d.]+) dBFS")


def onsets(x, hop=0.005, win=0.01, rise_db=8.0, floor_db=35.0, back=0.1, gap=0.12):
    """Times where the level (10 ms windows, 5 ms apart) jumps rise_db over the median of the previous 100 ms,
    louder than floor_db under the track's loud end. Hits closer than `gap` count once."""
    h, w = int(hop * SR), int(win * SR)
    n = max(0, (len(x) - w) // h)
    if n == 0:
        return np.zeros(0)
    db = 10 * np.log10((x[np.arange(n)[:, None] * h + np.arange(w)].astype(np.float64) ** 2).mean(axis=1) + 1e-12)
    B, top = int(back / hop), np.percentile(db, 99.5)
    base = np.array([np.median(db[max(0, i - B):i]) if i else db[0] for i in range(n)])
    out = []
    for i in np.flatnonzero((db - base > rise_db) & (db > top - floor_db)):
        if not out or i * hop - out[-1] > gap:
            out.append(i * hop)
    return np.array(out)


EXPECT = {"riser": lambda c: c["t"] + c.get("dur", 2.0)}   # a riser builds up: what lands is its end, not its start


def check(path, cues=None, window=0.08):
    x, clean = decode(path)
    lufs, peak = loudness(path)
    report = {"file": str(path), "decodes_clean": clean, "seconds": round(len(x) / SR, 3), "integrated_lufs": lufs, "true_peak_dbfs": peak,
              "headroom_ok": peak <= -1.0, "cues": []}
    if cues:
        found = onsets(x)
        for c in cues["cues"]:
            if c["type"] in EXPECT:
                report["cues"].append({"type": c["type"], "t": c["t"], "status": "not checked (builds up)"})
                continue
            want = c["t"] + _LEAD / SR * (SOUNDS[c["type"]] in LEADS)
            near = found[np.abs(found - want) <= window] if len(found) else found
            off = float(near[np.argmin(np.abs(near - want))] - want) if len(near) else None
            report["cues"].append({"type": c["type"], "t": c["t"], "status": "lands" if off is not None else "missing",
                                   "offset_ms": None if off is None else round(off * 1000)})
        report["length_ok"] = abs(report["seconds"] - cues["duration"]) < 0.05
    return report


LEADS = {tick, snip, click}   # these start with 25 ms of silence


def show(rep):
    print(f"{rep['file']}: {rep['seconds']} s, decodes {'clean' if rep['decodes_clean'] else 'WITH ERRORS'}, "
          f"{rep['integrated_lufs']:.1f} LUFS, true peak {rep['true_peak_dbfs']:.1f} dBFS ({'ok' if rep['headroom_ok'] else 'NO HEADROOM: above -1 dBFS'})")
    for c in rep["cues"]:
        print(f"  {c['t']:7.2f}s {c['type']:10} {'NO ONSET: buried or masked' if c['status'] == 'missing' else c['status']}" + (f" ({c['offset_ms']:+d} ms)" if c.get("offset_ms") is not None else ""))
    if rep["cues"]:
        bad = [c for c in rep["cues"] if c["status"] == "missing"]
        print(f"{len(rep['cues']) - len(bad)}/{len(rep['cues'])} cues land within 80 ms or are build-ups; length {'ok' if rep.get('length_ok') else 'WRONG'}")


def main(argv=None):
    ap = argparse.ArgumentParser(prog="cue2sfx", description="Render a sound-effects track from a cue list, then check it lands.")
    sub = ap.add_subparsers(dest="cmd", required=True)
    r = sub.add_parser("render"); r.add_argument("cues"); r.add_argument("-o", "--out", default="sfx.wav")
    r.add_argument("--headroom", type=float, default=-1.0, help="sample peak in dBFS (default -1.0, as cinematic-skill; -1.5 keeps the true peak under -1)")
    c = sub.add_parser("check"); c.add_argument("file"); c.add_argument("--cues"); c.add_argument("--json", action="store_true")
    d = sub.add_parser("demo"); d.add_argument("--out", default="cue2sfx-demo"); d.set_defaults(headroom=-1.5)
    sub.add_parser("kinds")
    a = ap.parse_args(argv)
    # validate inputs once, before any work: one line and exit 2 on bad input (never a traceback)
    for f in [x for x in (getattr(a, "cues", None) if a.cmd != "demo" else None, getattr(a, "file", None)) if x]:
        if not pathlib.Path(f).is_file():
            print(f"cue2sfx: no such file: {f}", file=sys.stderr)
            return 2
    for f in [x for x in (getattr(a, "cues", None) if a.cmd != "demo" else None,) if x]:
        try:
            c = json.loads(pathlib.Path(f).read_text(encoding="utf-8"))
            assert isinstance(c["duration"], (int, float)) and all("type" in q and "t" in q for q in c["cues"])
        except (ValueError, KeyError, TypeError, AssertionError, UnicodeDecodeError):
            print(f"cue2sfx: not a cue list (need {{\"duration\", \"cues\": [{{\"type\", \"t\"}}]}}): {f}", file=sys.stderr)
            return 2
    if a.cmd == "kinds":
        print(" ".join(sorted(SOUNDS)))
        return 0
    if a.cmd == "demo":
        a.cues, out = str(pathlib.Path(__file__).resolve().parent / "examples" / "demo_cues.json"), pathlib.Path(a.out) / "sfx.wav"
    if a.cmd in ("render", "demo"):
        cues = json.loads(pathlib.Path(a.cues).read_text(encoding="utf-8"))
        out = pathlib.Path(a.out) if a.cmd == "render" else out
        build(cues).render(out, headroom_db=a.headroom)
        print(f"sfx: {out}  ({len(cues['cues'])} cues, {cues['duration']:.1f}s)")
        if a.cmd == "render":
            return 0
        a.file = out
    cues = json.loads(pathlib.Path(a.cues).read_text(encoding="utf-8")) if a.cues else None
    rep = check(a.file, cues)
    print(json.dumps(rep, indent=1)) if getattr(a, "json", False) else show(rep)
    ok = rep["decodes_clean"] and rep["headroom_ok"] and all(c["status"] != "missing" for c in rep["cues"]) and rep.get("length_ok", True)
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
