"""Time cue2sfx against cinematic-skill's build_sfx.py (tests/reference_build_sfx.py, unchanged) on the same cues.

    python bench/bench.py

Both are run as a user would run them (a fresh Python process, cue list in, 24-bit WAV out), 5 runs each (min-median), on
examples/demo_cues.json (36 s, 20 cues) and on a 3-minute list made by repeating it 5 times.
An A/A check (cue2sfx on the 36 s track, timed twice) runs first; over 15% spread -> exit 3.
The reference runs without scipy, as on a machine with only numpy (its optional faster path is not measured).
"""
import json, statistics, subprocess, sys, tempfile, time
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent


def run(cmd):
    t = time.perf_counter()
    subprocess.run(cmd, check=True, capture_output=True)
    return (time.perf_counter() - t) * 1000


def main():
    demo = json.loads((ROOT / 'examples' / 'demo_cues.json').read_text(encoding='utf-8'))
    long = {'duration': demo['duration'] * 5, 'room_tone': [[0, demo['duration'] * 5]],
            'cues': [dict(c, t=c['t'] + k * demo['duration']) for k in range(5) for c in demo['cues']]}
    try:
        import scipy  # noqa: F401
        print('note: scipy is installed, so the reference uses its fast filter')
    except ImportError:
        pass
    runs = 5
    with tempfile.TemporaryDirectory() as d:
        d = Path(d)
        (d / 'c.json').write_text(json.dumps(demo), encoding='utf-8')
        ours = lambda: run([sys.executable, str(ROOT / 'cue2sfx.py'), 'render', str(d / 'c.json'), '-o', str(d / 'o.wav')])
        a1, a2 = [ours() for _ in range(runs)], [ours() for _ in range(runs)]
    spread = abs(min(a1) - min(a2)) / min(min(a1), min(a2))
    print(f'A/A spread (cue2sfx vs itself, 36 s track): {spread * 100:.0f}%')
    if spread > 0.15:
        print('NOISY MACHINE: re-run later')
        sys.exit(3)
    fmt = lambda t: f'{min(t):.0f}-{statistics.median(t):.0f} ms'
    for name, cues in (('36 s, 20 cues', demo), ('180 s, 100 cues', long)):
        with tempfile.TemporaryDirectory() as d:
            d = Path(d)
            (d / 'sfx_cues.json').write_text(json.dumps(cues), encoding='utf-8')
            up = [run([sys.executable, str(ROOT / 'tests' / 'reference_build_sfx.py'), '--project', str(d)]) for _ in range(runs)]
            us = [run([sys.executable, str(ROOT / 'cue2sfx.py'), 'render', str(d / 'sfx_cues.json'), '-o', str(d / 'ours.wav')]) for _ in range(runs)]
        print(f'{name:16} cinematic-skill {fmt(up)}   cue2sfx {fmt(us)}   (min-median of {runs})   '
              f'{min(up) / min(us):.1f}x (min/min), {statistics.median(up) / statistics.median(us):.1f}x (median/median)')

if __name__ == '__main__':
    main()
