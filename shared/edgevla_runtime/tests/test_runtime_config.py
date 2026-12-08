import copy
from pathlib import Path
import tempfile
import unittest
import yaml

from edgevla_runtime import load_runtime_config

ROOT = Path(__file__).resolve().parents[3]

class RuntimeConfigTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        config_dir = Path(self.tmp.name) / 'config'
        config_dir.mkdir()
        self.path = config_dir / 'runtime.yaml'
        self.data = yaml.safe_load((ROOT / 'robotlab_ws/src/panda_mock/config/runtime.yaml').read_text())

    def load(self):
        self.path.write_text(yaml.safe_dump(self.data))
        return load_runtime_config(self.path)

    def test_qwen_goal_requires_its_observer_and_excludes_rule_agent(self):
        path = ROOT / 'config/closed_loop_qwen_agent.yaml'
        self.data = yaml.safe_load(path.read_text())
        self.assertIn('碗', self.load().data['libero']['agent_goal'])
        for update in ({'qwen_observer': False}, {'rule_agent': True}, {'agent_goal': ' '}):
            with self.subTest(update=update):
                self.data = yaml.safe_load(path.read_text())
                self.data['libero'].update(update)
                with self.assertRaises(ValueError):
                    self.load()

    def test_observer_action_threshold(self):
        self.data = yaml.safe_load((ROOT / 'config/closed_loop_qwen_agent.yaml').read_text())
        self.data['libero']['qwen_min_actions'] = 8
        self.assertEqual(self.load().data['libero']['qwen_min_actions'], 8)
        for invalid in (11, -1, True):
            with self.subTest(invalid=invalid), self.assertRaises(ValueError):
                self.data['libero']['qwen_min_actions'] = invalid
                self.load()

    def test_derived_period_and_endpoints(self):
        self.data['timing']['action_hz'] = 20.0
        self.data['transport']['spark']['port'] = 6000
        cfg = self.load()
        self.assertEqual(cfg.action_step_ns, 50_000_000)
        self.assertEqual(cfg.spark_connect_endpoint, 'tcp://192.168.5.36:6000')
        self.assertEqual(cfg.robot_parameters()['action_step_ns'], cfg.action_step_ns)
        self.assertEqual(cfg.robot_parameters()['server_ip'], cfg.spark_connect_endpoint)

    def test_paths_relative_to_yaml_and_snapshot(self):
        cfg = self.load()
        expected = (self.path.parent / '../runs/baseline/libero.csv').resolve()
        self.assertEqual(cfg.metrics_path('libero'), expected)
        cfg.prepare_run('libero')
        snapshot = yaml.safe_load((expected.parent / 'config.libero.yaml').read_text())
        self.assertEqual(snapshot, self.data)

    def test_trt_engine_path_is_only_resolved_on_spark(self):
        self.data['policy'].update(backend='tensorrt', engine_path='../runs/act.plan')
        cfg = self.load()
        self.assertEqual(cfg.engine_path, self.path.parent.parent / 'runs/act.plan')
        self.assertEqual(cfg.robot_parameters()['backend_name'], 'tensorrt')
        self.data['policy']['device'] = 'cpu'
        with self.assertRaises(ValueError):
            self.load()

    def test_switch_backend_while_keeping_engine_path(self):
        self.data['policy']['engine_path'] = '../runs/act.plan'
        for backend in ('pytorch', 'tensorrt'):
            self.data['policy']['backend'] = backend
            self.assertEqual(self.load().robot_parameters()['backend_name'], backend)

    def test_smolvla_closed_loop_config(self):
        path = ROOT / 'config/closed_loop_smolvla.yaml'
        alias = ROOT / 'spark_inference/edgevla_client/config' / path.name
        self.assertEqual(load_runtime_config(alias).digest, load_runtime_config(path).digest)
        self.data = yaml.safe_load(path.read_text())
        self.assertEqual(self.load().robot_parameters()['policy_name'], 'smolvla')
        del self.data['policy']['n_action_steps']
        self.load()
        for invalid in (True, 0, 201):
            self.data['policy']['n_action_steps'] = invalid
            with self.assertRaises(ValueError):
                self.load()
        self.data['policy'].update(backend='tensorrt', engine_path='bad.plan', n_action_steps=10)
        with self.assertRaisesRegex(ValueError, 'Unsupported policy/backend'):
            self.load()

    def test_agent_yaml_and_cli_overrides(self):
        self.data = yaml.safe_load((ROOT / 'config/closed_loop_smolvla.yaml').read_text())
        cfg = self.load()
        self.assertIs(cfg.data['libero']['rule_agent'], True)
        self.assertEqual(cfg.data['libero']['agent_capture_every'], 10)
        cfg = load_runtime_config(self.path, libero_overrides={'rule_agent': False, 'seed': 3})
        cfg.prepare_run('libero')
        snapshot = yaml.safe_load((cfg.metrics_path('libero').parent / 'config.libero.yaml').read_text())
        self.assertEqual(snapshot['libero'], {**self.data['libero'], 'rule_agent': False, 'seed': 3})
        self.data['libero']['agent_capture_every'] = None
        with self.assertRaisesRegex(ValueError, 'agent_capture_every'):
            self.load()
        self.data['libero']['qwen_observer'] = False
        self.load()
        for key, value in [('rule_agent', 'true'), ('agent_capture_every', 0),
                           ('agent_capture_every', True), ('agent_timeout_s', 0)]:
            with self.subTest(key=key, value=value), self.assertRaises(ValueError):
                load_runtime_config(self.path, libero_overrides={key: value})

    def test_direct_bowl_trial_cannot_dispatch_another_skill(self):
        self.data = yaml.safe_load((ROOT / 'config/closed_loop_bowl_placement.yaml').read_text())
        self.load()
        for key, value in [('rule_agent', True), ('qwen_observer', True), ('task_id', 1)]:
            with self.subTest(key=key), self.assertRaisesRegex(ValueError, 'preopened_bowl_test'):
                load_runtime_config(self.path, libero_overrides={key: value})

    def test_optional_reset_settings(self):
        settings = self.data['libero']
        for key, invalid in [('seed', 2**32), ('init_state_id', -1)]:
            for value in (None, 0, 1):
                settings[key] = value
                self.assertEqual(self.load().data['libero'][key], value)
            for value in (invalid, True, '0'):
                settings[key] = value
                with self.assertRaises(ValueError):
                    self.load()
            del settings[key]
            self.load()

    def test_invalid_config(self):
        cases = [('timing', 'action_hz', 0), ('timing', 'action_hz', float('nan')),
                 ('timing', 'action_hz', True), ('policy', 'backend', 'tensorrt'),
                 ('policy', 'backend', 'unknown'), ('policy', 'warmup_count', -1), ('policy', 'warmup_count', 1.5),
                 ('experiment', 'name', '../escape'), ('libero', 'show_gui', 'false'),
                 ('libero', 'num_episodes', 0)]
        original = copy.deepcopy(self.data)
        for section, key, value in cases:
            with self.subTest(key=key, value=value):
                self.data = copy.deepcopy(original)
                self.data[section][key] = value
                with self.assertRaises(ValueError):
                    self.load()

    def test_reject_duplicate_endpoints(self):
        self.data['transport']['ipc']['observations'] = self.data['transport']['ipc']['actions']
        with self.assertRaises(ValueError):
            self.load()

    def test_reject_unknown_or_missing_key(self):
        self.data['policy']['warmup_cout'] = 3
        with self.assertRaises(ValueError):
            self.load()
        del self.data['policy']['warmup_cout']
        del self.data['timing']['action_hz']
        with self.assertRaises(ValueError):
            self.load()

if __name__ == '__main__':
    unittest.main()
