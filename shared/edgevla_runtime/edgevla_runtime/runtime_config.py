"""Startup-only configuration shared by Spark, LIBERO and ROS launch.

No ML/ROS imports. All runtime values come from the supplied YAML.
"""
from __future__ import annotations

from dataclasses import dataclass
import hashlib
import math
from pathlib import Path
import re
from typing import Any

import yaml

# Leaf rules: type, inclusive minimum, inclusive maximum (None = unbounded).
SCHEMA = {
    'schema_version': (int, 1, 1),
    'experiment': {'name': str},
    'timing': {'action_hz': (float, 0.001, 1e9)},
    'transport': {
        'spark': {'host': str, 'bind_host': str, 'port': (int, 1, 65535), 'ready_port': (int, 1, 65535)},
        'ipc': {'actions': str, 'observations': str},
    },
    'policy': {'name': str, 'backend': str, 'device': str, 'checkpoint': str,
               'warmup_count': (int, 0, None)},
    'spark': {'inject_delay_ms': (float, 0, None)},
    'libero': {
        'task_suite': str, 'task_id': (int, 0, None),
        'max_steps': (int, 1, None), 'num_episodes': (int, 1, None), 'show_gui': bool,
        'camera': {'height': (int, 1, None), 'width': (int, 1, None),
                   'jpeg_quality': (int, 1, 100)},
        'executor': {'temporal_ensemble_k': (float, 0, None)},
    },
    'robot': {
        'safety_check_hz': (float, 0.001, 1e9),
        'watchdog': {'spark_timeout_ms': (int, 1, None),
                     'libero_timeout_ms': (int, 1, None)},
        'max_chunk_horizon': (int, 1, 2**31 - 1), 'network_poll_ms': (int, 1, 2**31 - 1),
    },
    'metrics': {'directory': str, 'spark_flush_rows': (int, 1, None)},
}


def _validate(value, rule, path='runtime'):
    if isinstance(rule, dict):
        if not isinstance(value, dict):
            raise ValueError(f'{path}: expected mapping')
        missing, unknown = rule.keys() - value.keys(), value.keys() - rule.keys()
        if missing or unknown:
            raise ValueError(f'{path}: missing={missing}, unknown={unknown}')
        for key, child in rule.items():
            _validate(value[key], child, f'{path}.{key}')
    elif isinstance(rule, tuple):
        kind, low, high = rule
        valid_type = type(value) is int if kind is int else type(value) in (int, float)
        if not valid_type or not math.isfinite(value) or value < low or (high is not None and value > high):
            raise ValueError(f'{path}: invalid numeric value {value!r}')
    elif type(value) is not rule or (rule is str and not value.strip()):
        raise ValueError(f'{path}: expected nonempty {rule.__name__}')


@dataclass(frozen=True)
class RuntimeConfig:
    source: Path
    data: dict[str, Any]

    @property
    def action_step_ns(self):
        return round(1e9 / self.data['timing']['action_hz'])

    @property
    def spark_connect_endpoint(self):
        s = self.data['transport']['spark']
        return f"tcp://{s['host']}:{s['port']}"

    @property
    def digest(self):
        return hashlib.sha256(yaml.safe_dump(self.data, sort_keys=True).encode()).hexdigest()

    @property
    def engine_path(self):
        path = Path(self.data['policy']['engine_path']).expanduser()
        return (self.source.parent / path).resolve()

    def metrics_path(self, role):
        if role not in ('spark', 'libero', 'robot'):
            raise ValueError(f'Unknown role: {role}')
        directory = Path(self.data['metrics']['directory']).expanduser()
        if not directory.is_absolute():
            directory = self.source.parent / directory
        return (directory / self.data['experiment']['name'] / f'{role}.csv').resolve()

    def prepare_run(self, role):
        directory = self.metrics_path(role).parent
        directory.mkdir(parents=True, exist_ok=True)
        (directory / f'config.{role}.yaml').write_text(yaml.safe_dump(self.data, sort_keys=False))
        print(f'Runtime config: {self.source} | sha256={self.digest} | metrics={self.metrics_path(role)}')

    def robot_parameters(self):
        r = self.data['robot']
        ipc = self.data['transport']['ipc']
        return {
            'server_ip': self.spark_connect_endpoint,
            'ready_endpoint': "tcp://{host}:{ready_port}".format(**self.data['transport']['spark']),
            'policy_name': self.data['policy']['name'],
            'backend_name': self.data['policy']['backend'],
            'action_step_ns': self.action_step_ns,
            'libero_action_endpoint': ipc['actions'],
            'libero_observation_endpoint': ipc['observations'],
            'metrics_path': str(self.metrics_path('robot')),
            'safety_check_period_ns': round(1e9 / r['safety_check_hz']),
            'spark_timeout_ms': r['watchdog']['spark_timeout_ms'],
            'libero_timeout_ms': r['watchdog']['libero_timeout_ms'],
            'max_chunk_horizon': r['max_chunk_horizon'],
            'network_poll_ms': r['network_poll_ms'],
        }


def load_runtime_config(path, *, libero_overrides=None):
    source = Path(path).expanduser().resolve(strict=True)
    with source.open() as stream:
        data = yaml.safe_load(stream)
    schema = SCHEMA
    policy = data.get('policy') if isinstance(data, dict) else None
    if isinstance(policy, dict) and ('engine_path' in policy or policy.get('backend') == 'tensorrt'):
        schema = {**SCHEMA, 'policy': {**SCHEMA['policy'], 'engine_path': str}}
    if isinstance(policy, dict) and policy.get('name') == 'smolvla' and 'n_action_steps' in policy:
        schema = {**schema, 'policy': {**schema['policy'], 'n_action_steps': (int, 1, None)}}
    libero = data.get('libero') if isinstance(data, dict) else None
    if isinstance(libero, dict):
        if libero_overrides:
            libero.update(libero_overrides)
        executor = libero.get('executor')
        if isinstance(executor, dict) and isinstance(policy, dict) and policy.get('name') == 'smolvla':
            executor.setdefault('refill_fraction', 0.7)
            executor.setdefault('joint_distance_threshold', 0.001)
            rules = {'refill_fraction': (float, 0, 1), 'joint_distance_threshold': (float, 0, None)}
            if 'temporal_ensemble_k' in executor:  # Older SmolVLA YAML shared the ACT executor schema.
                rules.update(SCHEMA['libero']['executor'])
            schema = {**schema, 'libero': {**schema['libero'], 'executor': rules}}
        optional_rules = {'qwen_defer_during_refill': bool, 'qwen_min_actions': (int, 0, None), 'guard_bowl_and_middle': bool, 'ordered_drawer_trial': bool, 'agent_goal': str, 'preopened_bowl_test': bool, 'qwen_observer': bool, 'rule_agent': bool, 'agent_timeout_s': (float, 0, None),
                          'agent_capture_every': type(None) if libero.get('agent_capture_every') is None else (int, 1, None)}
        reset_rules = {key: rule for key, rule in optional_rules.items() if key in libero}
        for key, upper in (('init_state_id', None), ('seed', 2**32 - 1)):
            if key in libero:
                reset_rules[key] = type(None) if libero[key] is None else (int, 0, upper)
        schema = {**schema, 'libero': {**schema['libero'], **reset_rules}}
    _validate(data, schema)
    if libero.get('qwen_min_actions') and (
        not libero.get('qwen_observer') or libero['qwen_min_actions'] > policy.get('n_action_steps', data['robot']['max_chunk_horizon'])
    ):
        raise ValueError('qwen_min_actions requires qwen_observer and cannot exceed the action prefix')
    if libero.get('guard_bowl_and_middle') and (
        libero['task_suite'] != 'libero_goal' or libero['task_id'] != 3 or policy['name'] != 'smolvla'
        or libero.get('agent_goal') or libero.get('rule_agent') or libero.get('preopened_bowl_test')
    ):
        raise ValueError('guard_bowl_and_middle requires direct SmolVLA execution on libero_goal task 3')
    if libero.get('ordered_drawer_trial') and (
        not libero.get('agent_goal') or libero['task_suite'] != 'libero_goal' or libero['task_id'] != 3
    ):
        raise ValueError('ordered_drawer_trial requires agent_goal and libero_goal task 3')
    if 'agent_goal' in libero and (not libero.get('qwen_observer') or libero.get('rule_agent') or libero.get('preopened_bowl_test')):
        raise ValueError('agent_goal requires qwen_observer with rule_agent and preopened_bowl_test disabled')
    if libero.get('preopened_bowl_test') and (
        policy['name'] != 'smolvla' or libero['task_suite'] != 'libero_goal' or libero['task_id'] != 0
        or libero.get('rule_agent') or libero.get('qwen_observer')
    ):
        raise ValueError('preopened_bowl_test requires libero_goal task 0, SmolVLA and both agents off')
    if libero.get('qwen_observer') and (not libero.get('agent_capture_every') or policy['name'] != 'smolvla'):
        raise ValueError('libero.qwen_observer requires SmolVLA and agent_capture_every')
    if libero.get('rule_agent') and policy['name'] != 'smolvla':
        raise ValueError('libero.rule_agent requires SmolVLA')
    if libero.get('agent_timeout_s') == 0:
        raise ValueError('libero.agent_timeout_s must be positive')
    spark = data['transport']['spark']
    if spark['ready_port'] == spark['port']:
        raise ValueError('Spark readiness and policy ports must be distinct')
    if not re.fullmatch(r'[A-Za-z0-9][A-Za-z0-9_.-]*', data['experiment']['name']):
        raise ValueError('experiment.name: use a simple directory name')
    if (policy['name'], policy['backend']) not in {
        ('act', 'pytorch'), ('act', 'tensorrt'), ('smolvla', 'pytorch'),
    }:
        raise ValueError(f"Unsupported policy/backend: {policy['name']}/{policy['backend']}")
    if policy['name'] == 'smolvla' and libero['executor']['refill_fraction'] == 0:
        raise ValueError('SmolVLA refill_fraction must be positive')
    if policy.get('n_action_steps', 1) > data['robot']['max_chunk_horizon']:
        raise ValueError('policy.n_action_steps exceeds robot.max_chunk_horizon')
    if policy['backend'] == 'tensorrt' and not re.fullmatch(r'cuda(:[0-9]+)?', policy['device']):
        raise ValueError('TensorRT requires a CUDA policy.device')
    ipc = data['transport']['ipc']
    if ipc['actions'] == ipc['observations']:
        raise ValueError('IPC endpoints must be distinct')
    for endpoint in ipc.values():
        if not endpoint.startswith('ipc:///') or len(endpoint) <= len('ipc:///'):
            raise ValueError('IPC endpoints must use absolute paths: ipc:///...')
    for host in data['transport']['spark']['host'], data['transport']['spark']['bind_host']:
        if any(c.isspace() for c in host) or '/' in host or ':' in host:
            raise ValueError('Spark hosts must be IPv4 addresses or hostnames without a port')
    if data['transport']['spark']['host'] in ('*', '0.0.0.0'):
        raise ValueError('Spark connect host must be a reachable address, not a wildcard')
    return RuntimeConfig(source, data)
