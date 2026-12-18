"""Local-path integration checks independent of CUDA availability."""
import json
from pathlib import Path
import sys
import tempfile
import unittest
from unittest.mock import patch
import yaml

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
import run_local


class LocalPathsTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.root = Path(self.temp.name)
        self.data = self.root / 'dataset with spaces'
        self.data.mkdir()

    def tearDown(self):
        self.temp.cleanup()

    def make_data(self, value):
        path = self.data / 'data.yaml'
        path.write_text(yaml.safe_dump(value), encoding='utf-8')
        return path

    def test_images_layout_keeps_source_unchanged(self):
        for split in ('train', 'val'):
            (self.data / 'images' / split).mkdir(parents=True)
        source = self.make_data({'path': '.', 'train': 'images/train', 'val': 'images/val',
                                 'names': {0: 'fire', 1: 'human'}})
        before = source.read_bytes()
        prepared, info = run_local.prepare_dataset(source, self.root / 'cache')
        self.assertEqual(Path(yaml.safe_load(prepared.read_text())['train']), self.data / 'images/train')
        self.assertEqual(info['classes'], 2)
        self.assertEqual(before, source.read_bytes())

    def test_roboflow_relative_parent_paths(self):
        for split in ('train', 'valid'):
            (self.data / split / 'images').mkdir(parents=True)
        nested = self.data / 'config'
        nested.mkdir()
        source = nested / 'data.yaml'
        source.write_text(yaml.safe_dump({'train': '../train/images', 'val': '../valid/images', 'names': ['smoke']}))
        prepared, _ = run_local.prepare_dataset(source, self.root / 'cache')
        self.assertEqual(Path(yaml.safe_load(prepared.read_text())['val']), self.data / 'valid/images')

    def test_optional_test_required_only_for_test_evaluation(self):
        for split in ('train', 'valid'):
            (self.data / split).mkdir()
        source = self.make_data({'train': str(self.data / 'train'), 'val': str(self.data / 'valid'),
                                 'test': 'missing_test', 'names': ['a']})
        run_local.prepare_dataset(source, self.root / 'cache')
        with self.assertRaises(FileNotFoundError):
            run_local.prepare_dataset(source, self.root / 'cache', required_test=True)

    def test_missing_train_identifies_resolved_path(self):
        source = self.make_data({'train': 'missing', 'val': 'valid', 'names': ['a']})
        with self.assertRaisesRegex(FileNotFoundError, 'missing'):
            run_local.prepare_dataset(source, self.root / 'cache')

    def test_bad_ids_or_nc_rejected(self):
        for names, nc in (({0: 'a', 2: 'b'}, 2), (['a', 'b'], 3)):
            source = self.make_data({'train': '.', 'val': '.', 'names': names, 'nc': nc})
            with self.assertRaises(ValueError):
                run_local.prepare_dataset(source, self.root / 'cache')

    def test_config_paths_relative_to_config(self):
        config = self.root / 'local_config.yaml'
        config.write_text("data_yaml: 'dataset with spaces/data.yaml'\ndevice: cpu\n")
        settings = run_local.load_settings(config)
        self.assertEqual(settings['data_yaml'], self.data / 'data.yaml')
        self.assertEqual(settings['project'], self.root / 'runs/train')

    def test_dry_run_passes_actual_arguments_without_training(self):
        self.make_data({'train': '.', 'val': '.', 'names': ['a']})
        config = self.root / 'local_config.yaml'
        config.write_text(yaml.safe_dump({'data_yaml': str(self.data / 'data.yaml'),
                                          'device': 'cpu', 'epochs': 2, 'batch': 2}))
        with patch.object(run_local, 'ROOT', self.root), patch.object(run_local, 'STATE', self.root / 'last.json'), patch.object(run_local, 'execute') as execute:
            run_local.main(['train', '--config', str(config), '--variant', 'uib', '--dry-run'])
        command, dry_run = execute.call_args.args
        self.assertTrue(dry_run)
        self.assertEqual(command[command.index('--variant') + 1], 'uib')
        self.assertEqual(command[command.index('--epochs') + 1], '2')
        self.assertIn('--result-file', command)

    def test_last_run_uses_recorded_directory(self):
        actual = self.root / 'nano_s422'
        actual.mkdir()
        state = self.root / 'last.json'
        state.write_text(json.dumps({'run_dir': str(actual)}))
        with patch.object(run_local, 'STATE', state):
            self.assertEqual(run_local.find_run(), actual)


if __name__ == '__main__':
    unittest.main()
