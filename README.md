<div align="center">

# cue2sfx

**Render your video's whole sound-effects track from a cue list, with code alone, then prove every cue lands without listening.**

Coding agents now make films (cinematic-skill, make-the-film, Remotion projects), but they cannot hear the result. cue2sfx synthesises 17 effects from numbers and measures what an agent cannot hear.

Works with **Claude Code** and **Codex**.

![License: MIT](https://img.shields.io/badge/license-MIT-blue.svg) ![Status: prototype](https://img.shields.io/badge/status-prototype-orange.svg) ![Python 3.9+](https://img.shields.io/badge/python-3.9%2B-blue.svg) ![Needs: numpy + ffmpeg](https://img.shields.io/badge/needs-numpy%20%2B%20ffmpeg-green.svg) [![CI](https://github.com/Dodai0419/cue2sfx/actions/workflows/ci.yml/badge.svg)](https://github.com/Dodai0419/cue2sfx/actions/workflows/ci.yml)

<img src="docs/demo-track.png" width="820" alt="Waveform of the demo track with a marker and label for each of the 20 cues">

<sub>The real demo output: 36 s, 20 cues, every hit sitting on its marker. Drawn from `sfx.wav` and `check`.</sub>

</div>

## Quick start
```bash
git clone https://github.com/Dodai0419/cue2sfx && cd cue2sfx
pip install numpy          # plus ffmpeg on PATH
python cue2sfx.py demo
```
```
sfx: cue2sfx-demo/sfx.wav  (20 cues, 36.0s)
cue2sfx-demo/sfx.wav: 36.0 s, decodes clean, -16.5 LUFS, true peak -1.4 dBFS (ok)
     0.50s whoosh     lands (+35 ms)
     2.00s pop        lands (-5 ms)
    12.00s stamp      lands (-5 ms)
    24.50s riser      not checked (builds up)
    27.00s boom       lands (-5 ms)
    ...
20/20 cues land within 80 ms or are build-ups; length ok
```

### Install in Claude Code / Codex
```bash
/plugin marketplace add Dodai0419/cue2sfx
/plugin install cue2sfx@cue2sfx
```
Then, while your agent builds a video: *"Add sound effects on every title and transition, and check they land."*

## The problem
- Stock sound effects need licences, accounts and downloads, and an agent still has to line them up by hand.
- An agent cannot hear. It can say "added a whoosh at 0:12" while the whoosh is buried under the music or clips the output.
- cinematic-skill already synthesises effects from code, but without scipy its high-pass filter loops over every sample in Python: a 3-minute track takes about 30 s, and nothing checks the result.

## The solution
| Idea | Fixes |
|------|-------|
| **17 effects from numbers** | whoosh, pop, slide, marker, pencil, tick, snip, click, stamp, impact, boom, ticks, shimmer, drop, riser, heartbeat, clock, plus room tone. Filtered noise and partials, seeded, so the same cue list always renders the same file. Nothing to license. |
| **Same samples, no slow loop** | The filter is solved in 512-sample blocks with numpy (scaled cumulative sums, carry between blocks) and the band-limited noise is one batch of FFTs. On the demo track the decoded output is identical to cinematic-skill's (0 of 1,728,000 samples differ); before quantising the two differ by under 1e-9. About 2.7x to 4.7x faster (see Benchmarks). |
| **Checks you can trust without ears** | `check` decodes the file with `-xerror`, measures integrated loudness and true peak (ffmpeg `ebur128`), finds every onset and matches it to its cue within 80 ms. Exit code 1 on any failure, so it works in CI. |
| **Catches real mistakes** | A cue that does not stand out ("buried or masked"), a true peak above -1 dBFS, a wrong length, a file that does not decode. |

## Cue list format
```json
{"duration": 36.0,
 "room_tone": [[0.0, 36.0]],
 "cues": [
  {"type": "whoosh", "t": 0.5},
  {"type": "stamp", "t": 12.0, "gain": 1.2},
  {"type": "riser", "t": 24.5, "dur": 2.0},
  {"type": "boom", "t": 27.0},
  {"type": "clock", "t": 31.5, "dur": 3.0, "gain": 4.0}
 ]}
```
- `t` is seconds on the film's clock; `gain` defaults to 1.0; `pencil`, `riser` and `clock` take `dur`.
- A `riser` starts at `t` and peaks at `t + dur`: put the hit it leads into at `t + dur` or a little after.
- `room_tone` lays a quiet bed under the spans you list; silence elsewhere is a deliberate beat.
- It is the same format as cinematic-skill's `sfx_cues.json`, so its `render.py --cues` output works as is.

```bash
python cue2sfx.py kinds
```
```
boom click clock drop heartbeat impact marker pencil pop riser shimmer slide snip stamp tick ticks whoosh
```

## Examples

**Render, then check:**
```bash
python cue2sfx.py render cues.json -o sfx.wav --headroom -1.5
python cue2sfx.py check sfx.wav --cues cues.json
```

**A cue that is buried.** The demo's clock has `"gain": 4.0`. At the default gain of 1.0 its ticks sit only about 4 dB above the room tone, and `check` says so:
```
    30.00s heartbeat  lands (+15 ms)
    31.50s clock      NO ONSET: buried or masked
    35.00s impact     lands (-5 ms)
19/20 cues land within 80 ms or are build-ups; length ok
```
(exit code 1). Raise the gain, move the cue or lower the room tone, then check again.

**The true peak trap.** cinematic-skill normalises the *sample* peak to -1 dBFS. Between samples the waveform goes higher, so the same track at that level measures:
```
default.wav: 36.0 s, decodes clean, -16.0 LUFS, true peak -0.9 dBFS (NO HEADROOM: above -1 dBFS)
```
`render` keeps that default so its output matches cinematic-skill; `--headroom -1.5` (the demo's setting) gives -1.4 dBFS.

**Check again after encoding.** The demo WAV measures -1.4 dBFS true peak; the same audio encoded to AAC 192k measures:
```
sfx.m4a: 36.0 s, decodes clean, -16.5 LUFS, true peak -1.0 dBFS (ok)
```
Encoding raised the peak by 0.4 dB. Always check the delivered file, not only the WAV.

**A cue with nothing under it.** Add `{"type": "stamp", "t": 33.3}` to the list without re-rendering and check the old file:
```
    33.30s stamp      NO ONSET: buried or masked
20/21 cues land within 80 ms or are build-ups; length ok
```

**JSON for scripts and CI:**
```bash
python cue2sfx.py check sfx.wav --cues cues.json --json
```
```json
{
 "decodes_clean": true,
 "seconds": 36.0,
 "integrated_lufs": -16.5,
 "true_peak_dbfs": -1.4,
 "headroom_ok": true,
 "cues": [{"type": "whoosh", "t": 0.5, "status": "lands", "offset_ms": 35}, "..."],
 "length_ok": true
}
```

**Put it under the picture:**
```bash
ffmpeg -i film.mp4 -i sfx.wav -map 0:v:0 -map 1:a:0 -c:v copy -c:a aac film-with-sfx.mp4
python cue2sfx.py check film-with-sfx.mp4 --cues cues.json
```

## What check measures, and what it cannot
| Check | How | Fails when |
|---|---|---|
| Decodes | `ffmpeg -v error -xerror` to raw PCM | any decoder error |
| Length | decoded samples vs `duration` | more than 50 ms off |
| Loudness | `ebur128` integrated LUFS | reported only |
| True peak | `ebur128=peak=true` | above -1 dBFS |
| Each cue | level jump of 8 dB over the previous 100 ms median, in 10 ms windows | no onset within 80 ms of the cue |

It cannot tell you whether a stamp *feels* right or whether the mix is pleasant. Report those as unheard.

## Why this instead of the sources
| | cinematic-skill `build_sfx.py` | make-the-film | cue2sfx |
|---|---|---|---|
| Synthesised effects | 17 | none (method only) | the same 17, same samples |
| Without scipy | per-sample Python loop | — | numpy blocks, about 2.7x-4.7x faster |
| Delivery checks | — | described in prose | `check`: decode, length, LUFS, true peak, per-cue onset |
| Needs | numpy, skia film engine around it | your own tools | numpy + ffmpeg, one file |

## Use with Claude Code
```bash
/plugin marketplace add Dodai0419/cue2sfx
/plugin install cue2sfx@cue2sfx
```

## Use with Codex (ChatGPT)
Plugin route:
```bash
codex plugin marketplace add Dodai0419/cue2sfx
```
Or copy the skill:
```bash
git clone https://github.com/Dodai0419/cue2sfx && cp -r cue2sfx/skills/* ~/.codex/skills/
```
Or copy `AGENTS.md` into your project root.

## Benchmarks
**About 2.7x faster on a 36 s track and 3.8-4.7x on a 3-minute track** (one bench run; the gap grows with length because Python and numpy startup is a fixed cost).
`python bench/bench.py`: each tool run as a fresh process, cue list in, 24-bit WAV out, min-median of 5 runs, after an A/A check (exits 3 on a noisy machine).
Windows 11, Python 3.11, numpy 2.4.6, no scipy, laptop. On a busier run of the same machine the ratios were 1.5-2.4x (36 s) and 3.4-3.5x (180 s).

| | cinematic-skill build_sfx.py | cue2sfx render |
|---|---|---|
| 36 s track, 20 cues | 4,440-5,669 ms | 1,669-1,996 ms (2.7x min/min, 2.8x median/median) |
| 180 s track, 100 cues | 22,805-24,618 ms | 4,822-6,495 ms (4.7x min/min, 3.8x median/median) |
| Output vs reference, demo track | — | identical after decoding (0 of 1,728,000 samples differ, mono mix); < 1e-9 before quantising |
| Lines of code | 320 | 421 (the render path is the same length; the rest is the new `check` and input validation) |
| Dependencies | numpy (+ scipy optional) | numpy |

With scipy installed, cinematic-skill uses `scipy.signal.lfilter` for the filter; that case was not measured.
Where its time goes without scipy (cProfile, 36 s track): 6.4 s of 8.5 s in the per-sample filter loop.

## Inspired by
- [Moh4696/cinematic-skill](https://github.com/Moh4696/cinematic-skill) — the 17 synthesised sounds and the cue format (MIT; ported, with the two slow functions rewritten).
- [JamesDimachkie/make-the-film](https://github.com/JamesDimachkie/make-the-film) — the rule that an agent must measure the sound it cannot hear, and the ffmpeg checks for it (ideas only).

## Roadmap
- [ ] `--from-srt` to place a soft tick under every caption change.
- [ ] Masking report: which cue hides which.
- [ ] A short "sound-alike" list per kind for when a real recording is wanted.

## License
MIT. Ported cinematic-skill code keeps its notice in [NOTICE](NOTICE).
