import unittest, tempfile, csv
from pathlib import Path
from evaluation import *

def row(ref,hyp,lang='en_us',method='prediction',**kw):
    return dict(reference=ref,prediction=hyp,language=lang,method=method,**kw)

class MetricTests(unittest.TestCase):
    def test_match(self): self.assertEqual(edit_counts('abc','abc'),(0,0,0))
    def test_substitution(self): self.assertEqual(edit_counts('abc','axc'),(1,0,0))
    def test_insert(self): self.assertEqual(edit_counts('abc','abcd'),(0,0,1))
    def test_delete(self): self.assertEqual(edit_counts('abc','ac'),(0,1,0))
    def test_empty(self):
        a=aggregate([score(row('abc def',''))])
        self.assertEqual((a['cer'],a['wer'],a['empty_rate']),(1,1,1))
    def test_wer_above_one(self): self.assertEqual(aggregate([score(row('a','b c d'))])['wer'],3)
    def test_unicode(self): self.assertEqual(normalize(' cafe\u0301\tनमस्ते  മലയാളം '),'café नमस्ते മലയാളം')
    def test_weighted(self):
        _,o=evaluate([row('a','',lang='hi_in'),row('abc','abc',lang='en_us')])
        self.assertEqual(o[0]['cer'],.25);self.assertEqual(o[0]['macro_cer'],.5)
    def test_rtf(self):
        a=aggregate([score(row('x','x',duration_seconds=4,inference_seconds=2))])
        self.assertEqual(a['rtf'],.5)
    def test_partial_timing(self):
        self.assertIsNone(aggregate([score(row('x','x')),score(row('x','x',duration_seconds=4,inference_seconds=2))])['rtf'])
    def test_manifest(self):
        with tempfile.TemporaryDirectory() as t:
            p=Path(t)
            (p/'pred.csv').write_text('language,reference,greedy,beam_lm\nen_us,hello,,hello\n',encoding='utf-8')
            (p/'test.csv').write_text('language,split,transcript\nen_us,test,hello\n',encoding='utf-8')
            rows,matched=load_predictions(p/'pred.csv',p/'test.csv')
            self.assertTrue(matched); self.assertEqual(len(rows),2)
            self.assertEqual(rows[0]['prediction'],'')
            (p/'test.csv').write_text('language,split,transcript\nen_us,test,other\n',encoding='utf-8')
            with self.assertRaises(ValueError): load_predictions(p/'pred.csv',p/'test.csv')
    def test_word_boundaries(self):
        a=aggregate([score(row('hello world','helloworld'))])
        self.assertAlmostEqual(a['cer'],1/11);self.assertEqual(a['wer'],1)
if __name__=='__main__': unittest.main()
