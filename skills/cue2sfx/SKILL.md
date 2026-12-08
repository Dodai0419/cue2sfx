---
name: cue2sfx
description: Use when a coding agent is making a video, motion piece, explainer or launch film and needs sound effects (whooshes, pops, stamps, impacts, booms, risers, ticks, heartbeat, clock) timed to on-screen events, or needs to check a soundtrack it cannot hear: decode errors, loudness, true peak, and whether each cue really sounds at its time.
---

# cue2sfx

Synthesises every sound effect from numbers (no samples, nothing to license) and checks the result by measurement,
because an agent cannot listen. Needs Python 3.9+, numpy and ffmpeg.

## Steps
1. Write `cues.json` from the picture's events (seconds on the film's clock):
   `{"duration": 36.0, "room_tone": [[0, 36]], "cues": [{"type": "whoosh", "t": 0.5}, {"type": "stamp", "t": 12.0, "gain": 1.2}, {"type": "riser", "t": 24.5, "dur": 2.0}]}`
   Kinds: `python cue2sfx.py kinds` (17). `riser` peaks at `t + dur`; `pencil`, `riser`, `clock` take `dur`.
2. Render: `python cue2sfx.py render cues.json -o sfx.wav --headroom -1.5`
3. Check: `python cue2sfx.py check sfx.wav --cues cues.json` (exit code 1 if anything fails).
   - `NO ONSET: buried or masked` means that cue does not stand out: raise its `gain`, move it, or lower the room tone.
   - `NO HEADROOM` means the true peak is above -1 dBFS: render with a lower `--headroom`.
4. After muxing into the film (`ffmpeg -i film.mp4 -i sfx.wav -map 0:v:0 -map 1:a:0 -c:v copy -c:a aac out.mp4`),
   run `check out.mp4` again: AAC can raise the true peak.
5. Report what was measured, and say plainly that balance and feel were not heard.

`python cue2sfx.py demo` renders and checks a 36-second example with all 17 kinds.
