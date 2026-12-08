"""Run beside the archived direct/run_eval.py or point BASELINE_DRIVER at it."""
import os
import random
import sys
from pathlib import Path
from unittest.mock import patch

import numpy as np
import torch

sys.path.insert(0, str(Path(os.environ["BASELINE_DRIVER"]).resolve().parent))
import run_eval as baseline

root = Path.cwd()
original_reset = baseline.LiberoEnv.reset
for policy_seed in (0, 1, 2):
    for wait in (10, 0):
        directory = root / f"seed{policy_seed}_wait{wait}"
        directory.mkdir(exist_ok=True)
        os.chdir(directory)
        random.seed(policy_seed)
        np.random.seed(policy_seed)
        torch.manual_seed(policy_seed)
        def reset(env, *args, **kwargs):
            env.num_steps_wait = wait
            return original_reset(env, *args, **kwargs)
        with patch.object(baseline.LiberoEnv, "reset", reset):
            baseline.main()
