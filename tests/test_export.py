"""Real small-run regression checks for exported visual/model provenance."""
from pathlib import Path
import tempfile
import unittest

from PIL import Image
import torch

from denoise_lab.common import atomic_json, paths, read_json
from denoise_lab.data import prepare, synthetic_dataset
from denoise_lab.experiment import evaluate_all, freeze_protocol, selection_identity, train_all
from denoise_lab.export import export_results
from test_core import small_config


class ExportTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.root = Path(self.temp.name)
        self.cfg = small_config(self.root)
        self.p = paths(self.cfg, self.root)
        synthetic_dataset(self.p['data_root'])
        self.manifest = prepare(self.p['data_root'], self.cfg, synthetic=True)
        atomic_json(self.p['work_root']/'selection.json', dict(
            identity=selection_identity(self.cfg, self.manifest), gradient_weight=.05, nlm_h={'25.0': .8}))
        freeze_protocol(self.cfg, self.manifest, self.p)
        device = torch.device('cpu')
        train_all(self.cfg, self.manifest, self.p, device)
        evaluate_all(self.cfg, self.manifest, self.p, device)

    def tearDown(self):
        self.temp.cleanup()

    def export(self):
        return export_results(self.cfg, self.manifest, self.p)

    def test_replaced_prediction_image_is_rejected_before_export(self):
        image = self.p['output_root']/'test/A_seed42/images/cbsd68/cbsd68_000.png'
        Image.new('RGB', (48, 48), 'black').save(image)
        with self.assertRaisesRegex(ValueError, 'render changed'):
            self.export()
        self.assertFalse((self.p['output_root']/'exports/summary.json').exists())

    def test_metrics_from_another_checkpoint_are_rejected(self):
        path = self.p['output_root']/'test/D_seed42/metrics.json'
        record = read_json(path)
        record['identity']['checkpoint_sha256'] = read_json(
            self.p['work_root']/'formal/A_seed42/complete.json')['final_sha256']
        atomic_json(path, record)
        with self.assertRaisesRegex(ValueError, 'checkpoint mismatch'):
            self.export()

    def test_wrong_data_identity_is_rejected(self):
        path = self.p['output_root']/'test/NLM/metrics.json'
        record = read_json(path)
        record['identity']['data_sha256'] = 'another dataset'
        atomic_json(path, record)
        with self.assertRaisesRegex(ValueError, 'identity mismatch'):
            self.export()

    def test_missing_prediction_inventory_is_rejected(self):
        path = self.p['output_root']/'test/A_seed42/metrics.json'
        record = read_json(path)
        record['files'].pop(next(iter(record['files'])))
        atomic_json(path, record)
        with self.assertRaisesRegex(ValueError, 'render inventory'):
            self.export()


if __name__ == '__main__':
    unittest.main()
