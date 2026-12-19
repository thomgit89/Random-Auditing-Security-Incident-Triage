"""Fast unit tests with no original GUIDE data required."""
import unittest, numpy as np,pandas as pd
from research.final_validation import scored,check_policy_key,gate_external_report,filehash
class TestFinalValidation(unittest.TestCase):
    def test_auc_and_topk(self):
        z=scored(np.array([0,1,0,1,0,1]),np.array([.1,.9,.2,.8,.3,.7]))
        self.assertEqual(z['auroc'],1.0)
        self.assertAlmostEqual(z['recall_at_top10pct'],1/3)
    def test_scoring_handles_prevalence(self):
        z=scored(np.array([0,0,0,1]),np.array([.5,.5,.5,.5]))
        self.assertEqual(z['auroc'],.5)
    def test_external_not_mislabeled(self):
        z=gate_external_report()
        self.assertFalse(any(q['classification']=='DIRECT_EXTERNAL_REPLICATION' for q in z))
    def test_rejects_bad_stage3(self):
        with self.assertRaises((ValueError,KeyError)):
            check_policy_key(pd.DataFrame({'history':['short'],'model':['SGD_original'],'arm':['priority_naive'],'seed':[11], 'delay':[1],'day':['2024-06-04']}))
    def test_hash(self):
        import tempfile,pathlib,hashlib
        with tempfile.TemporaryDirectory() as d:
            p=pathlib.Path(d)/'a';p.write_bytes(b'abc')
            self.assertEqual(filehash(p),hashlib.sha256(b'abc').hexdigest())
if __name__=='__main__':unittest.main()

class ManifestTests(unittest.TestCase):
    def test_manifest_tampering_is_detected(self):
        import tempfile, pathlib, hashlib, csv
        from research.final_validation import verify_existing_manifest
        with tempfile.TemporaryDirectory() as d:
            p=pathlib.Path(d)
            for i in range(9):
                (p/f'x{i}').write_text(str(i),encoding='utf8')
            with (p/'Stage3_SHA256_Manifest.csv').open('w',newline='') as f:
                w=csv.writer(f);w.writerow(['file','sha256','bytes'])
                for i in range(9):
                    q=p/f'x{i}';w.writerow([q.name,hashlib.sha256(q.read_bytes()).hexdigest(),q.stat().st_size])
            self.assertEqual(verify_existing_manifest(p),9)
            (p/'x8').write_text('tampered')
            with self.assertRaises(ValueError):verify_existing_manifest(p)
