"""Locate the visual mesh of the upper handle in this fixed task scene."""
import json
from pathlib import Path

import numpy as np
from libero_simulator.environment import LiberoSimulator

trial = LiberoSimulator(smolvla_observation=True)
trial.reset(task_id=3, init_state_id=1, seed=0)
sim = trial.env.sim
with np.load(Path(__file__).with_name("handoff.npz")) as saved:
    sim.set_state_from_flattened(saved["physics"])
sim.forward()
model = sim.model
mesh, = [i for i in range(model.nmesh)
         if model.mesh_id2name(i).endswith("wooden_cabinet_top_handle_vis")]
geom, = np.flatnonzero((model.geom_type == 7) & (model.geom_dataid == mesh))
print(json.dumps({"handle_mesh_origin_m": sim.data.geom_xpos[geom].tolist()}))
trial.env.close()
