import os
os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
import csv
from pathlib import Path
import shutil
import tempfile
import unittest
import numpy as np
import torch
from PIL import Image
from denoise_lab.common import read_json, atomic_json, paths, load_config, fingerprint
from denoise_lab.data import synthetic_dataset, prepare, load_manifest, FixedNoise, training_batch
from denoise_lab.model import DnCNN
from denoise_lab.losses import sobel, reconstruction_loss
from denoise_lab.metrics import gradients, image_metrics, aggregate, estimate_sigma
from denoise_lab.train import train_run
from denoise_lab.evaluate import predict
from denoise_lab.experiment import model_config, schedule, freeze_protocol, selection_identity, load_protocol
from denoise_lab.download import extract_dataset, verify_git_blob


PROJECT = Path(__file__).resolve().parents[1]


def small_config(root):
    cfg = read_json(PROJECT/"configs/project.json")
    cfg.update(data_root=str(root/"data"), work_root=str(root/"runs"), output_root=str(root/"results"),
        steps=4, pilot_steps=2, patch_size=16, cache_patch_size=20, patches_per_image=2, depth=5, channels=8,
        film_layers=[2, 3], batch_size=2, validation_crop=24, monitor_images=1, selection_images=1,
        validate_every=2, checkpoint_every=2, log_every=1, amp=False, seeds=[42], test_sigmas=[25.], noise_repeats=1)
    return cfg


class MathTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls): torch.set_num_threads(2)

    def test_film_preserves_shared_initial_weights_and_output(self):
        a = DnCNN(5, 8, False, [2, 3], 42).eval()
        torch.manual_seed(91); state = torch.get_rng_state().clone()
        b = DnCNN(5, 8, True, [2, 3], 42).eval()
        self.assertTrue(torch.equal(state, torch.get_rng_state()))
        for key, value in a.state_dict().items(): self.assertTrue(torch.equal(value, b.state_dict()[key]))
        image = torch.rand(2, 3, 20, 20)
        self.assertTrue(torch.equal(a(image), b(image, [15., 50.])))
        with self.assertRaises(ValueError): b(image)

    def test_sampling_is_stateless_and_independent_of_model(self):
        bank = np.arange(4*20*20*3, dtype=np.uint8).reshape(4, 20, 20, 3)
        first = training_batch(bank, 42, 9, 2, 16, 50.)
        DnCNN(5, 8, True, [2, 3], 100)
        second = training_batch(bank, 42, 9, 2, 16, 50.)
        for a, b in zip(first, second): np.testing.assert_array_equal(a, b)
        self.assertFalse(np.array_equal(first[1], training_batch(bank, 42, 10, 2, 16, 50.)[1]))

    @unittest.skipUnless(torch.cuda.is_available(), 'CUDA generator check needs a GPU')
    def test_model_construction_preserves_cuda_generators(self):
        before = [state.clone() for state in torch.cuda.get_rng_state_all()]
        DnCNN(5, 8, True, [2, 3], 43)
        for a, b in zip(before, torch.cuda.get_rng_state_all()): self.assertTrue(torch.equal(a,b))

    def test_sobel_matches_metric_definition(self):
        image = np.random.default_rng(1).random((20, 21, 3), dtype=np.float32)
        tensor = torch.from_numpy(image.transpose(2, 0, 1))[None]
        expected = gradients(image).transpose(2, 3, 0, 1).reshape(6, 20, 21)
        np.testing.assert_allclose(sobel(tensor)[0].numpy(), expected, atol=1e-7)

    def test_losses_use_clean_target_and_receive_gradients(self):
        pred = torch.rand(1, 3, 16, 16, requires_grad=True); clean = torch.zeros_like(pred)
        total, pixel, gradient = reconstruction_loss(pred, clean, .05)
        torch.testing.assert_close(total, pixel+.05*gradient)
        total.backward(); self.assertTrue(torch.isfinite(pred.grad).all())
        zero, _, _ = reconstruction_loss(clean, clean, .1); self.assertEqual(float(zero), 0.)

    def test_metrics_and_noise_repeats_are_image_weighted(self):
        clean = np.full((20, 20, 3), .5, dtype=np.float32)
        result = image_metrics(clean+.1, clean)
        self.assertAlmostEqual(result['psnr'], 20., places=4)
        self.assertAlmostEqual(result['flat_bias'], .1, places=5)
        self.assertIsNone(result['edge_mae'])
        rows = []
        for image, values in [('a', [10., 30.]), ('b', [40.])]:
            for rep, value in enumerate(values):
                rows.append(dict(dataset='test', sigma=25., image_id=image, repeat=rep,
                    **{key: value for key in ('psnr','raw_psnr','ssim','edge_mae','flat_std','flat_bias')}))
        per_image, mean = aggregate(rows)
        self.assertEqual(mean[0]['psnr'], 30.)
        self.assertEqual(len(per_image), 2)

    def test_noise_sigma_estimator_on_flat_image(self):
        noisy = np.random.default_rng(2).normal(.5, 25/255., (256, 256, 3)).astype(np.float32)
        self.assertAlmostEqual(estimate_sigma(noisy), 25., delta=1.)

    def test_tiled_inference_matches_whole_frame(self):
        model = DnCNN(5, 8, True, [2, 3], 1).eval()
        image = np.random.default_rng(2).normal(.5, .2, (43, 49, 3)).astype(np.float32)
        np.testing.assert_allclose(predict(model, image, 25., torch.device('cpu'), 16),
                                   predict(model, image, 25., torch.device('cpu'), 0), atol=3e-7)


class EvidenceTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory(); self.root = Path(self.temp.name)
        self.cfg = small_config(self.root)
        self.data = self.root/'data'
        synthetic_dataset(self.data)
        self.manifest = prepare(self.data, self.cfg, synthetic=True)

    def tearDown(self): self.temp.cleanup()

    def test_source_changes_invalidate_manifest(self):
        row = self.manifest['splits']['train'][0]
        Image.new('RGB', (48,48), 'black').save(self.data/row['path'])
        with self.assertRaisesRegex(ValueError, 'changed'): load_manifest(self.data)

    def test_duplicate_pixels_are_rejected_before_cropping(self):
        train = self.data/self.manifest['splits']['train'][0]['path']
        val = self.data/self.manifest['splits']['val'][0]['path']
        shutil.copy2(train, val)
        with self.assertRaisesRegex(ValueError, 'Duplicate'): prepare(self.data, self.cfg, synthetic=True)

    def test_synthetic_results_cannot_be_prepared_as_official(self):
        with self.assertRaisesRegex(ValueError, 'Synthetic'): prepare(self.data, self.cfg)

    def test_fixed_float_noise_is_identical_and_tampering_is_rejected(self):
        clean = np.zeros((24, 24, 3), dtype=np.float32)
        cache = FixedNoise(self.data)
        first, record = cache.noisy(clean, 'test', 'image', 50., 0)
        second, record2 = cache.noisy(clean, 'test', 'image', 50., 0)
        np.testing.assert_array_equal(first, second); self.assertEqual(record, record2)
        self.assertLess(first.min(), 0.) # Input is never clipped.
        path = self.data/'noise'/(record['key']+'.npy')
        with path.open('wb') as stream: np.save(stream, clean)
        with self.assertRaisesRegex(ValueError, 'changed'): cache.noisy(clean, 'test', 'image', 50., 0)

    def test_economy_schedule_and_controlled_configs(self):
        cfg = {**self.cfg, 'seeds':[42,43,44]}
        self.assertEqual(len(schedule(cfg)), 8)
        self.assertEqual(len(schedule({**cfg,'seed_policy':'full'})), 12)
        a,b,c,d = [model_config(cfg,label,.05) for label in 'ABCD']
        self.assertEqual({k for k in a if a[k]!=b[k]}, {'conditional'})
        self.assertEqual({k for k in a if a[k]!=c[k]}, {'gradient_weight'})
        self.assertEqual({k for k in b if b[k]!=d[k]}, {'gradient_weight'})

    def test_protocol_freezes_data_configuration_and_selection(self):
        p = paths(self.cfg, self.root)
        atomic_json(p['work_root']/'selection.json', dict(identity=selection_identity(self.cfg,self.manifest),gradient_weight=.05,nlm_h={'25.0':.8}))
        record = freeze_protocol(self.cfg,self.manifest,p)
        self.assertEqual(record,load_protocol(self.cfg,self.manifest,p))
        with self.assertRaises(ValueError): load_protocol({**self.cfg,'steps':5},self.manifest,p)
        with self.assertRaises(ValueError): load_protocol(self.cfg,{**self.manifest,'data_sha256':'bad'},p)

    def test_exact_cpu_checkpoint_resume_and_log_tail_repair(self):
        cfg = model_config(self.cfg, 'D', .05)
        device = torch.device('cpu')
        full, resumed = self.root/'full', self.root/'resumed'
        self.assertTrue(train_run(cfg,self.data,self.manifest,full,42,device))
        self.assertFalse(train_run(cfg,self.data,self.manifest,resumed,42,device,stop_after=2))
        with (resumed/'loss.csv').open('a',encoding='utf-8') as stream: stream.write('3,torn tail\n')
        self.assertTrue(train_run(cfg,self.data,self.manifest,resumed,42,device))
        a=torch.load(full/'final.pt',weights_only=False); b=torch.load(resumed/'final.pt',weights_only=False)
        for key in a['model']: self.assertTrue(torch.equal(a['model'][key],b['model'][key]),key)
        self.assertTrue(train_run(cfg,self.data,self.manifest,resumed,42,device))
        with self.assertRaisesRegex(ValueError,'different'): train_run({**cfg,'gradient_weight':.1},self.data,self.manifest,resumed,42,device)

    def test_pinned_git_blob_checksum(self):
        import hashlib
        path=self.root/'file';path.write_bytes(b'fixture')
        sha=hashlib.sha1(b'blob 7\0fixture').hexdigest()
        verify_git_blob(path,sha)
        with self.assertRaises(ValueError):verify_git_blob(path,'0'*40)

    def test_unsafe_archive_is_never_extracted(self):
        import zipfile
        path=self.root/'bad.zip'
        with zipfile.ZipFile(path,'w') as archive:archive.writestr('data/../outside.png',b'bad')
        with self.assertRaises(ValueError):extract_dataset(path,self.root/'extract','data',1)
        self.assertFalse((self.root/'extract/outside.png').exists())


if __name__=='__main__':unittest.main()
