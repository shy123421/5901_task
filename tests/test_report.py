"""Report-only checks: no training, no fabricated defaults, protected manual prose."""
from copy import deepcopy
import json
import os
from pathlib import Path
import shutil
import statistics
import subprocess
import sys
import tempfile
import unittest
from unittest.mock import patch

from denoise_lab.common import atomic_json, read_json, paths, fingerprint, digest
from denoise_lab.report import build_report, escape_tex, safe_child


PROJECT = Path(__file__).resolve().parents[1]


class ReportTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.root = Path(self.temp.name)
        self.project = self.root/"project"
        self.project.mkdir()
        shutil.copytree(PROJECT/"report/templates", self.project/"report/templates")
        self.cfg = read_json(PROJECT/"configs/project.json")
        self.cfg.update(data_root=str(self.root/"data"), work_root=str(self.root/"runs"), output_root=str(self.root/"results"), seeds=[42])
        self.p = paths(self.cfg, self.project)
        self.team_path = self.project/"configs/report.json"
        atomic_json(self.team_path, read_json(PROJECT/"configs/report.json"))
        self.output = self.p['output_root']/"report"

    def tearDown(self): self.temp.cleanup()

    def build(self, **kwargs):
        return build_report(self.project, self.cfg, self.p, **kwargs)

    def evidence(self, synthetic=True, scores=None):
        scores = scores or {}
        scheduled = [dict(name=f'{label}_seed{seed}', label=label, seed=seed)
            for label in 'ABCD'
            for seed in (self.cfg['seeds'] if self.cfg['seed_policy']=='full' or label in 'AD' else self.cfg['seeds'][:1])]
        run_names = [item['name'] for item in scheduled]
        protocol = dict(config=self.cfg, data_sha256="UNIT-TEST-FIXTURE", synthetic=synthetic,
            gradient_weight=.05, runs=scheduled)
        protocol['protocol_sha256'] = fingerprint(protocol)
        atomic_json(self.p['work_root']/"protocol.json",protocol)
        inputs, groups = {}, {}
        for name in ['NOISY','NLM',*run_names]:
            method = name.split('_seed')[0]
            # A deliberate D decline verifies that a report does not assume success.
            value = scores.get(name, 19.5 if method=='D' else 20.)
            means=[]
            for dataset in ('cbsd68','kodak24'):
                values=dict(dataset=dataset,sigma=25.,psnr=value,ssim=.8,edge_mae=.02,flat_std=.01,flat_bias=.0)
                means.append(values)
                groups.setdefault((method,dataset), []).append(values)
            record=dict(identity=dict(protocol_sha256=protocol['protocol_sha256'],data_sha256=protocol['data_sha256'],
                synthetic=synthetic,checkpoint_sha256="TEST",mode='oracle'),means=means)
            path=self.p['output_root']/"test"/name/"metrics.json"
            atomic_json(path,record);inputs[str(path)]=digest(path)
        rows = []
        for (method,dataset), values in sorted(groups.items()):
            row = dict(method=method,dataset=dataset,sigma=25.,training_runs=len(values),images=2)
            for key in ('psnr','ssim','edge_mae','flat_std','flat_bias'):
                numbers = [item[key] for item in values]
                row[key] = statistics.mean(numbers)
                row[key+'_seed_std'] = statistics.stdev(numbers) if len(numbers)>1 else None
            rows.append(row)
        exports=self.p['output_root']/"exports"
        atomic_json(exports/'summary.json',dict(rows=rows,synthetic=synthetic,protocol_sha256=protocol['protocol_sha256']))
        provenance=dict(inputs=inputs,files={'summary.json':digest(exports/'summary.json')},protocol_sha256=protocol['protocol_sha256'])
        atomic_json(exports/'provenance.json',provenance)
        return protocol

    def test_source_only_draft_has_no_scores_or_fake_members(self):
        record=self.build()
        self.assertFalse(record['measured_results'])
        self.assertIsNone(record['pdf_sha256'])
        self.assertIn('-- / --',(self.output/'generated/main_results.tex').read_text())
        self.assertIn('name pending',(self.output/'generated/authors.tex').read_text())
        self.assertIn('no result is claimed',(self.output/'generated/abstract_results.tex').read_text())
        self.assertTrue((self.output/'cvpr.sty').is_file())

    def test_cli_report_does_not_import_torch_or_require_training(self):
        # This guard also works in CI machines that happen to have torch installed.
        code=("import sys,runpy;sys.modules['torch']=None;sys.path.insert(0,"+repr(str(PROJECT))+");"
              "sys.argv=['denoise_lab','--project',"+repr(str(self.project))+",'report'];runpy.run_module('denoise_lab',run_name='__main__')")
        atomic_json(self.project/'configs/project.json', self.cfg)
        result=subprocess.run([sys.executable,'-c',code],cwd=self.project,capture_output=True,text=True)
        self.assertEqual(result.returncode,0,result.stdout+result.stderr)
        self.assertTrue((self.output/'main.tex').is_file())

    def test_measurements_are_used_and_negative_results_stay_negative(self):
        self.evidence()
        record=self.build()
        self.assertTrue(record['measured_results'])
        self.assertTrue(record['synthetic'])
        self.assertIn('Synthetic software-check',(self.output/'generated/macros.tex').read_text())
        self.assertIn('-0.500',(self.output/'generated/result_interpretation.tex').read_text())
        self.assertIn('20.00 / 0.800',(self.output/'generated/main_results.tex').read_text())

    def test_modified_exports_are_rejected(self):
        self.evidence()
        path=self.p['output_root']/'exports/summary.json'
        record=read_json(path);record['rows'][0]['psnr']=50.;atomic_json(path,record)
        with self.assertRaisesRegex(ValueError,'Export changed'):self.build()

    def test_economy_ablation_uses_common_seeds_instead_of_unbalanced_means(self):
        self.cfg['seeds'] = [42,43]
        self.evidence(scores={'A_seed43':40., 'D_seed43':50.})
        self.build()
        # Main table retains all runs: A=30, D=34.75. The matched seed says D-A=-0.5.
        main = (self.output/'generated/main_results.tex').read_text()
        self.assertIn('30.00 / 0.800',main)
        self.assertIn('34.75 / 0.800',main)
        ablation = (self.output/'generated/ablation.tex').read_text()
        self.assertIn('Matched training seeds: 42',ablation)
        self.assertIn('D & 1 & -0.500',ablation)
        self.assertNotIn('4.750',ablation)

    def test_full_ablation_uses_all_shared_seeds(self):
        self.cfg.update(seeds=[42,43], seed_policy='full')
        self.evidence(scores={'A_seed43':40., 'D_seed43':50.})
        self.build()
        ablation = (self.output/'generated/ablation.tex').read_text()
        self.assertIn('Matched training seeds: 42, 43',ablation)
        self.assertIn('D & 2 & 4.750',ablation)

    def test_modified_metric_inputs_are_rejected(self):
        self.evidence()
        path=self.p['output_root']/'test/A_seed42/metrics.json'
        record=read_json(path);record['means'][0]['psnr']=99.;atomic_json(path,record)
        with self.assertRaisesRegex(ValueError,'Metric evidence changed'):self.build()

    def test_copied_result_paths_are_resolved_within_current_output_root(self):
        self.evidence()
        path=self.p['output_root']/'exports/provenance.json';record=read_json(path)
        record['inputs']={'Z:\\old_laptop\\results\\test\\'+key.replace('\\','/').split('/test/')[1].replace('/','\\'):value for key,value in record['inputs'].items()}
        atomic_json(path,record)
        self.assertTrue(self.build()['measured_results'])

    def test_rebuild_preserves_manual_sections_and_review_notes(self):
        self.build()
        section=self.output/'sections/01_introduction.tex'
        section.write_text('% Group edited this prose.\n',encoding='utf-8')
        notes=read_json(self.output/'analysis_notes.json')
        notes['qualitative']='The observed image has softer text and a faint boundary artifact.'
        atomic_json(self.output/'analysis_notes.json',notes)
        self.build()
        self.assertEqual(section.read_text(),'% Group edited this prose.\n')
        self.assertIn('softer text',(self.output/'generated/qualitative_note.tex').read_text())
        self.assertEqual(read_json(self.output/'analysis_notes.json'),notes)

    def test_actual_member_information_is_escaped(self):
        team=read_json(self.team_path)
        team['members'][0].update(name='A & B',student_id='12_34',contribution='Implemented loss & checked metrics.')
        atomic_json(self.team_path,team);self.build()
        author=(self.output/'generated/authors.tex').read_text()
        self.assertIn(r'A \& B',author);self.assertIn(r'12\_34',author)
        self.assertEqual(escape_tex(r'\input{attack}%'),r'\textbackslash{}input\{attack\}\%')

    def test_unknown_destination_and_modified_style_are_protected(self):
        self.output.mkdir(parents=True)
        (self.output/'main.tex').write_text('Existing unrelated document')
        with self.assertRaisesRegex(ValueError,'not a managed'):self.build()
        (self.output/'main.tex').unlink();self.build()
        (self.output/'cvpr.sty').write_text('Modified style')
        with self.assertRaisesRegex(ValueError,'style was modified'):self.build()

    def test_compile_failure_keeps_sources_and_invalidates_pdf_receipt(self):
        self.build()
        (self.output/'report.pdf').write_bytes(b'%PDF-OLD-TEST-ONLY')
        with patch('denoise_lab.report.compile_draft',side_effect=ValueError('test compiler failure')):
            with self.assertRaisesRegex(ValueError,'test compiler'):self.build(compile_pdf=True)
        record=read_json(self.output/'report_manifest.json')
        self.assertIsNone(record['pdf_sha256']);self.assertIn('compile_error',record)
        self.assertTrue((self.output/'main.tex').is_file())
        self.assertEqual((self.output/'report.pdf').read_bytes(),b'%PDF-OLD-TEST-ONLY')

    def test_report_does_not_change_training_fingerprint(self):
        # Updating reporting cannot invalidate an already trained checkpoint.
        from denoise_lab.common import training_code_hash
        expected=training_code_hash();self.build();self.assertEqual(training_code_hash(),expected)

    def test_report_paths_cannot_escape_artifact_directory(self):
        with self.assertRaises(ValueError):safe_child(self.output,'../outside')
        team=read_json(self.team_path);team['members']=team['members'][:1];atomic_json(self.team_path,team)
        with self.assertRaisesRegex(ValueError,'3-4'):self.build()


if __name__=='__main__':unittest.main()
