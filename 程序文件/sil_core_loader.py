"""Loader for pure SIL Iter 01-05 core modules (bundled on NX or sourced locally).

Avoids duplicating exploration_policy.py and smooth_trajectory.py while keeping
1.软件在环/ and 3.实飞测试/ untouched.
"""
import importlib
import importlib.util
from pathlib import Path

_HERE = Path(__file__).resolve().parent
_SIL_CORE = _HERE.parents[1] / '1.软件在环/程序文件/core'


def _load(bundled_name, sil_filename):
    try:
        return importlib.import_module(bundled_name)
    except ImportError:
        path = _SIL_CORE / sil_filename
        if not path.is_file():
            raise ImportError(f'Missing {bundled_name} and fallback {path}') from None
        spec = importlib.util.spec_from_file_location(bundled_name, path)
        mod = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(mod)
        return mod


exploration_policy_mod = _load('sil_exploration_policy', 'exploration_policy.py')
smooth_trajectory_mod = _load('sil_smooth_trajectory', 'smooth_trajectory.py')

FrontierPolicy = exploration_policy_mod.FrontierPolicy
PlanCancelled = exploration_policy_mod.PlanCancelled
SmoothTrajectory = smooth_trajectory_mod.SmoothTrajectory
hull_free = smooth_trajectory_mod.hull_free
evaluate_bezier = smooth_trajectory_mod.evaluate
