import json, shutil, subprocess, sys, tempfile, unittest
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path[:0] = [str(ROOT), str(ROOT / 'tests')]
import cue2sfx as fx
import reference_build_sfx as ref

CUES = json.loads((ROOT / 'examples' / 'demo_cues.json').read_text(encoding='utf-8'))


def ref_bed(cues):
    """cinematic-skill's main(), minus the file handling."""
    import inspect
    bed = ref.Bed(cues['duration'])
    for i, c in enumerate(cues['cues']):
        fn = ref.SOUNDS[c['type']]
        kw = {'dur': c['dur']} if 'dur' in c and 'dur' in inspect.signature(fn).parameters else {}
        bed.add(fn(seed=100 + i, **kw), max(c['t'], 0), gain=c.get('gain', 1.0), pan=((i * 37) % 11 - 5) / 20)
    if cues.get('room_tone'):
        bed.add(ref.room_tone(cues['duration'], cues['room_tone']), 0, gain=.22)
    return bed


class SameSoundAsCinematicSkill(unittest.TestCase):
    def test_every_kind_gives_the_same_samples(self):
        for kind in sorted(ref.SOUNDS):
            a, b = ref.SOUNDS[kind](seed=7), fx.SOUNDS[kind](seed=7)
            self.assertEqual(a.shape, b.shape, kind)
            self.assertLess(np.max(np.abs(a - b)), 1e-12, kind)

    def test_moving_band_noise_matches(self):
        n = fx.n_of(0.7)
        a = ref.band_noise(n, ref.sweep(200, 1500, n), ref.sweep(1500, 7000, n), 1.0, seed=3, tilt=-.3)
        b = fx.band_noise(n, fx.sweep(200, 1500, n), fx.sweep(1500, 7000, n), 1.0, seed=3, tilt=-.3)
        self.assertLess(np.max(np.abs(a - b)), 1e-12)

    def test_high_pass_matches_the_sample_loop(self):
        x = np.random.default_rng(1).standard_normal(48000 * 3 + 123)
        b, a = ref._hp_coeffs(28.0)
        self.assertLess(np.max(np.abs(ref._iir(x.copy(), b, a) - fx._iir(x.copy(), b, a))), 1e-9)

    def test_whole_track_matches_before_quantising(self):
        a, b = ref_bed(CUES).buf, fx.build(CUES).buf
        self.assertLess(np.max(np.abs(a - b)), 1e-12)
        hb, ha = ref._hp_coeffs(28.0)
        for ch in range(2):
            self.assertLess(np.max(np.abs(ref._iir(a[ch].copy(), hb, ha) - fx._iir(b[ch].copy(), hb, ha))), 1e-9)


@unittest.skipUnless(shutil.which('ffmpeg'), 'ffmpeg not installed')
class Delivery(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.tmp = tempfile.TemporaryDirectory()
        cls.wav = Path(cls.tmp.name) / 'sfx.wav'
        fx.build(CUES).render(cls.wav, headroom_db=-1.5)

    @classmethod
    def tearDownClass(cls):
        cls.tmp.cleanup()

    def test_rendered_file_passes_every_check(self):
        rep = fx.check(self.wav, CUES)
        self.assertTrue(rep['decodes_clean'])
        self.assertTrue(rep['length_ok'])
        self.assertTrue(rep['headroom_ok'], rep['true_peak_dbfs'])
        missing = [c for c in rep['cues'] if c['status'] == 'missing']
        self.assertEqual(missing, [])
        self.assertTrue(all(abs(c['offset_ms']) <= 80 for c in rep['cues'] if c['status'] == 'lands'))

    def test_a_cue_with_no_sound_is_reported_missing(self):
        moved = dict(CUES, cues=CUES['cues'] + [{'type': 'stamp', 't': 33.3}])
        rep = fx.check(self.wav, moved)
        self.assertEqual(rep['cues'][-1]['status'], 'missing')
        self.assertEqual(fx.main(['check', str(self.wav), '--cues', str(self._write(moved))]), 1)

    def test_upstream_default_level_has_true_peak_above_minus_one(self):
        loud = Path(self.tmp.name) / 'default.wav'
        fx.build(CUES).render(loud)                       # -1 dBFS sample peak, as cinematic-skill renders it
        self.assertGreater(fx.check(loud)['true_peak_dbfs'], -1.0)

    def test_a_quiet_cue_under_room_tone_is_flagged(self):
        quiet = dict(CUES, cues=[dict(c, gain=1.0) if c['type'] == 'clock' else c for c in CUES['cues']])
        wav = Path(self.tmp.name) / 'quiet.wav'
        fx.build(quiet).render(wav, headroom_db=-1.5)
        clock = [c for c in fx.check(wav, quiet)['cues'] if c['type'] == 'clock'][0]
        self.assertEqual(clock['status'], 'missing')

    def test_too_hot_file_fails_headroom(self):
        hot = Path(self.tmp.name) / 'hot.wav'
        subprocess.run(['ffmpeg', '-y', '-v', 'error', '-i', str(self.wav), '-af', 'volume=6dB', '-c:a', 'pcm_f32le', str(hot)], check=True)
        self.assertFalse(fx.check(hot)['headroom_ok'])

    def test_render_output_matches_upstream_pcm(self):
        up = Path(self.tmp.name) / 'up'
        (up / 'audio').mkdir(parents=True)
        ref_bed(CUES).render(up / 'audio' / 'sfx.wav')
        fx.build(CUES).render(up / 'ours.wav')            # default headroom, as upstream
        a, _ = fx.decode(up / 'audio' / 'sfx.wav')
        b, _ = fx.decode(up / 'ours.wav')
        self.assertEqual(len(a), len(b))
        self.assertLessEqual(np.max(np.abs(a - b)), 2 / 32768)   # at most one 16-bit step apart (rounding)

    def _write(self, cues):
        p = Path(self.tmp.name) / 'c.json'
        p.write_text(json.dumps(cues), encoding='utf-8')
        return p


class Cli(unittest.TestCase):
    def test_unknown_kind_is_refused(self):
        with self.assertRaises(SystemExit):
            fx.build({'duration': 2, 'cues': [{'type': 'kazoo', 't': 0}]})

    def test_kinds_lists_17(self):
        self.assertEqual(len(fx.SOUNDS), 17)


class BadInput(unittest.TestCase):
    def test_missing_files_exit_2_with_one_line(self):
        cli = str(Path(__file__).resolve().parent.parent / "cue2sfx.py")
        for args in (["render", "nope.json"], ["check", "nope.wav"]):
            r = subprocess.run([sys.executable, cli, *args], capture_output=True, text=True)
            self.assertEqual(r.returncode, 2, args)
            self.assertEqual(len(r.stderr.strip().splitlines()), 1, r.stderr)
            self.assertNotIn("Traceback", r.stderr)


if __name__ == '__main__':
    unittest.main()
