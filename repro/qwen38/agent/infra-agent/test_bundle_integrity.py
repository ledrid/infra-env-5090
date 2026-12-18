import json
from pathlib import Path
import tempfile
import unittest
from deployment.bundle_integrity import sha,verify

class BundleIntegrity(unittest.TestCase):
    def test_same_size_corruption_is_rejected(self):
        with tempfile.TemporaryDirectory() as d:
            root=Path(d);file=root/'source.py';file.write_bytes(b'original')
            (root/'MANIFEST.json').write_text(json.dumps({'files':{'source.py':{'bytes':8,'sha256':sha(file)}}}))
            self.assertEqual(verify(root),1);file.write_bytes(b'changed!')
            with self.assertRaisesRegex(ValueError,'mismatch'):verify(root)
    def test_manifest_cannot_reach_outside_bundle(self):
        with tempfile.TemporaryDirectory() as d:
            root=Path(d);(root/'MANIFEST.json').write_text(json.dumps({'files':{'../outside':{'bytes':1,'sha256':'none'}}}))
            with self.assertRaisesRegex(ValueError,'Unsafe'):verify(root)

if __name__=='__main__':unittest.main()
