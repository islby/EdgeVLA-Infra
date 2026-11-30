"""Loopback integration test. Source robotlab_ws/install/setup.bash before running."""
from contextlib import ExitStack
from pathlib import Path
import os
import socket
import subprocess
import tempfile
import time
import unittest

import yaml
import zmq

from edgevla_runtime import load_runtime_config
from edgevla_client.transport.ZmqPolicyServer import ZmqPolicyServer
from edgevla_client.transport import action_chunk_pb2, observation_pb2


class RuntimeReadyTest(unittest.TestCase):
    def test_gate_and_spark_restart(self):
        root = Path(__file__).resolve().parents[2]
        with ExitStack() as stack:
            tmp = Path(stack.enter_context(tempfile.TemporaryDirectory()))
            config = yaml.safe_load((root / 'config/runtime.yaml').read_text())
            with socket.socket() as data, socket.socket() as control:
                data.bind(('127.0.0.1', 0))
                control.bind(('127.0.0.1', 0))
                port, ready_port = data.getsockname()[1], control.getsockname()[1]
            config['transport']['spark'].update(host='127.0.0.1', bind_host='127.0.0.1',
                                                port=port, ready_port=ready_port)
            ipc = config['transport']['ipc']
            ipc.update(actions=f'ipc://{tmp}/actions', observations=f'ipc://{tmp}/obs')
            config['metrics']['directory'] = str(tmp)
            path = tmp / 'runtime.yaml'
            path.write_text(yaml.safe_dump(config))
            cfg = load_runtime_config(path)
            params = tmp / 'params.yaml'
            params.write_text(yaml.safe_dump({'traj_bridge': {'ros__parameters': cfg.robot_parameters()}}))
            exe = root / 'robotlab_ws/install/panda_mock/lib/panda_mock/traj_bridge_node'
            process = subprocess.Popen([str(exe), '--ros-args', '--params-file', str(params)],
                                       env={**os.environ, 'ROS_LOCALHOST_ONLY': '1', 'ROS_LOG_DIR': str(tmp)})
            stack.callback(process.wait, 5)
            stack.callback(process.terminate)
            ctx = zmq.Context()
            stack.callback(ctx.destroy, linger=0)
            pub = ctx.socket(zmq.PUB)
            sub = ctx.socket(zmq.SUB)
            pub.connect(ipc['observations'])
            sub.subscribe(b'')
            sub.connect(ipc['actions'])

            def server(period):
                return ZmqPolicyServer(bind_ip='127.0.0.1', port=port, ready_port=ready_port,
                                       policy_name='act', backend_name='pytorch', action_step_ns=period)

            def publish(i):
                obs = observation_pb2.RobotObservation()
                obs.header.message_id = i
                pub.send(obs.SerializeToString())

            # Withhold READY, then advertise an incompatible action period.
            bad = server(1)
            try:
                for phase in range(2):
                    if phase:
                        bad.start()
                    for i in range(16):
                        publish(i + 1)
                        self.assertFalse(bad.socket.poll(60), 'forwarded without compatible READY')
            finally:
                bad.stop()

            # Restart the service on the same ports twice; verify a full reply on both sessions.
            previous_session = None
            for start_id in (100, 200):
                good = server(cfg.action_step_ns)
                try:
                    self.assertNotEqual(good.session, previous_session)
                    previous_session = good.session
                    good.start()
                    deadline = time.monotonic() + 5
                    i = start_id
                    while time.monotonic() < deadline:
                        publish(i)
                        if good.socket.poll(50):
                            client, token, payload = good.socket.recv_multipart()
                            if token == good.session:
                                break
                        i += 1
                    else:
                        self.fail('no observation for new READY session')
                    obs_id = observation_pb2.RobotObservation.FromString(payload).header.message_id
                    self.assertGreaterEqual(obs_id, start_id)
                    chunk = action_chunk_pb2.ActionChunk(observation_id=obs_id, horizon=1, action_dim=7,
                                                        actions=[0.0]*7, action_step_ns=cfg.action_step_ns)
                    chunk.header.message_id = obs_id
                    good.send_action(client, chunk.SerializeToString())
                    self.assertTrue(sub.poll(1000))
                    self.assertEqual(action_chunk_pb2.ActionChunk.FromString(sub.recv()).header.message_id, obs_id)
                finally:
                    good.stop()
            self.assertIsNone(process.poll())


if __name__ == '__main__':
    unittest.main()
