import tempfile
import unittest
from pathlib import Path
import numpy as np
from audio_cleaning import (prepare_audio, normalize_transcript, CleaningConfig,
                            read_wav, write_wav)

def signal(sr=16000, seconds=1):
    t=np.arange(round(sr*seconds))/sr
    # Test signal only, not recorded or synthetic speech.
    return (0.2*np.sin(2*np.pi*181*t)).astype(np.float32)

class AudioTests(unittest.TestCase):
    def test_mono_preserved(self):
        x=signal()
        y,sr,r=prepare_audio(x,16000)
        np.testing.assert_allclose(y,x)
        self.assertEqual(sr,16000)

    def test_stereo_average(self):
        x=signal()
        y,sr,r=prepare_audio(np.stack([x,x*.5],axis=1),16000)
        np.testing.assert_allclose(y,x*.75,atol=1e-7)
        self.assertEqual(r['before']['channels'],2)

    def test_resample(self):
        y,sr,r=prepare_audio(signal(44100),44100)
        self.assertEqual((sr,len(y)),(16000,16000))
        self.assertLess(abs(r['before']['rms']-r['after']['rms']),.005)

    def test_8bit_pcm(self):
        y,_,_=prepare_audio(np.array([128,192,64],np.uint8),16000)
        np.testing.assert_allclose(y,[0,.5,-.5])

    def test_16bit_pcm(self):
        y,_,_=prepare_audio(np.array([0,16384,-16384],np.int16),16000)
        np.testing.assert_allclose(y,[0,.5,-.5])

    def test_empty(self):
        with self.assertRaises(ValueError): prepare_audio(np.array([]),16000)

    def test_nonfinite(self):
        with self.assertRaises(ValueError): prepare_audio(np.array([0.,np.nan]),16000)

    def test_zero(self):
        with self.assertRaises(ValueError): prepare_audio(np.zeros(160),16000)

    def test_bad_rate(self):
        with self.assertRaises(ValueError): prepare_audio(signal(),0)

    def test_stereo_cancellation(self):
        x=signal()
        with self.assertRaises(ValueError): prepare_audio(np.stack([x,-x],axis=1),16000)

    def test_remove_dc(self):
        y,_,r=prepare_audio(signal()+.1,16000,CleaningConfig(remove_dc=True))
        self.assertAlmostEqual(float(y.mean()),0,places=6)
        self.assertIn('possible_dc_offset',r['flags'])

    def test_peak_normalization(self):
        y,_,r=prepare_audio(signal(),16000,CleaningConfig(peak_normalize=True))
        self.assertAlmostEqual(float(np.max(np.abs(y))),.95,places=6)

    def test_optional_trim(self):
        x=np.r_[np.zeros(8000), signal(),np.zeros(8000)]
        y,_,r=prepare_audio(x,16000,CleaningConfig(trim_silence=True))
        self.assertEqual(len(y),19200)
        self.assertEqual(r['trim_start_16k'],6400)
        self.assertEqual(len(prepare_audio(x,16000)[0]),len(x))

    def test_clipping_flag(self):
        x=signal()
        x[10]=1
        self.assertIn('source_near_full_scale',prepare_audio(x,16000)[2]['flags'])

    def test_unicode(self):
        self.assertEqual(normalize_transcript('  cafe\u0301\tनमस्ते!\nമലയാളം  '),'café नमस्ते! മലയാളം')

    def test_wav_roundtrip(self):
        with tempfile.TemporaryDirectory() as tmp:
            p=Path(tmp)/'test.wav'
            x=signal()
            write_wav(p,16000,x)
            sr,y=read_wav(p)
            np.testing.assert_array_equal(x,y)
            self.assertEqual(sr,16000)

if __name__=='__main__':
    unittest.main()
