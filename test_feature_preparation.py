import tempfile, unittest, csv
from pathlib import Path
import numpy as np
from scipy.io import wavfile
from feature_preparation import *

def fixture(seconds=1,frequency=230):
    t=np.arange(round(seconds*SR))/SR
    return (.2*np.sin(2*np.pi*frequency*t)).astype(np.float32)

class FeatureTests(unittest.TestCase):
    def test_short_chunk(self):
        chunks=list(segment_audio(fixture()))
        self.assertEqual([(s,e) for s,e,x in chunks],[(0,SR)])
    def test_long_overlap_complete(self):
        x=fixture(42)
        chunks=list(segment_audio(x))
        self.assertEqual([(s//SR,e//SR) for s,e,a in chunks],[(0,20),(18,38),(36,42)])
        for s,e,a in chunks: np.testing.assert_array_equal(a,x[s:e])
    def test_exact_boundary(self):
        self.assertEqual(len(list(segment_audio(fixture(20)))),1)
    def test_invalid_overlap(self):
        with self.assertRaises(ValueError): list(segment_audio(fixture(),20,20))
    def test_shape(self):
        self.assertEqual(logmel_features(fixture()).shape,(101,80))
    def test_short_audio(self):
        self.assertEqual(logmel_features(fixture(.001)).shape,(1,80))
    def test_silence_finite(self):
        self.assertTrue(np.isfinite(logmel_features(np.zeros(SR,np.float32))).all())
    def test_normalization(self):
        f=logmel_features(fixture())
        np.testing.assert_allclose(f.mean(axis=0),0,atol=1e-5)
    def test_bad_waveform(self):
        with self.assertRaises(ValueError): logmel_features(np.array([np.nan]))
    def test_ctc_repeats(self):
        self.assertEqual(ctc_required([1,1,2,2]),6)
        self.assertFalse(ctc_possible(20,[1,1,2,2]))
        self.assertTrue(ctc_possible(21,[1,1,2,2]))
    def test_vocab_train_only(self):
        self.assertEqual(train_vocabulary([{'split':'train','transcript':'ab'},{'split':'test','transcript':'z'}]),{'a':1,'b':2})
    def _manifest(self,tmp,duplicate=False,overlap=False):
        tmp=Path(tmp)
        wavfile.write(tmp/'a.wav',SR,fixture())
        wavfile.write(tmp/'b.wav',SR,fixture(frequency=230 if duplicate else 310))
        with (tmp/'data.csv').open('w',encoding='utf-8',newline='') as f:
            w=csv.writer(f); w.writerow(['clip_id','path','language','split','transcript'])
            w.writerow(['a','a.wav','en_us','train','ab'])
            w.writerow(['b','b.wav','en_us','test','ab' if overlap else 'az'])
        return tmp/'data.csv'
    def test_paired_demo(self):
        with tempfile.TemporaryDirectory() as t:
            m=self._manifest(t)
            r=prepare_training_manifest(m,Path(t)/'out')
            self.assertEqual(r['eligible_training_records'],1)
            self.assertEqual(r['heldout_unknown_character_records'],1)
            with np.load(Path(t)/'out/features_00000.npz') as f:
                self.assertEqual(f['features'].shape,(101,80))
                np.testing.assert_array_equal(f['labels'],[1,2])
            with np.load(Path(t)/'out/features_00001.npz') as f:
                self.assertNotIn('labels',f.files)
    def test_duplicate_rejected(self):
        with tempfile.TemporaryDirectory() as t:
            with self.assertRaisesRegex(ValueError,'duplicate'):
                prepare_training_manifest(self._manifest(t,duplicate=True),Path(t)/'out')
    def test_reference_leakage_rejected(self):
        with tempfile.TemporaryDirectory() as t:
            with self.assertRaisesRegex(ValueError,'overlaps'):
                prepare_training_manifest(self._manifest(t,overlap=True),Path(t)/'out')

if __name__=='__main__': unittest.main()
