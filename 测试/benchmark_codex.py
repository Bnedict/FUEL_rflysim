"""CX8-3.2: reproducible warm synthetic-map timings; never controls ROS or hardware."""
import json
import platform
from pathlib import Path
import sys
import time

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT/'程序文件'), str(ROOT.parent/'3.实飞测试/程序文件')]
from test_replay_207_maps import _build_207_snapshot
from sil_handover_planner import worker_plan_route, sil_worker_init


def main():
    sil_worker_init()
    results = []
    for refine, yaw in ((False,False), (True,False), (False,True), (True,True)):
        _, _, grid = _build_207_snapshot('pillar_room')
        grid.s['max_vel'] = 0.2
        grid.s['local_view_refinement']['enabled'] = refine
        grid.s['yaw_planner']['enabled'] = yaw
        samples = []
        refinement_samples = []
        fit_samples = []
        reasons = {}
        for i in range(23):
            payload = {'grid':grid.to_worker_payload(), 'start':[-.8,-.4], 'target':None,
                       'epoch':i, 'heading_hint':0.0,
                       'motion':{'height':.4,'max_vel':.2,'max_acc':.25,'yaw_state':[0,0,0]}}
            started = time.perf_counter()
            result = worker_plan_route(payload)
            elapsed = (time.perf_counter()-started)*1000.0
            if not result.get('traj_payload'):
                raise RuntimeError('trajectory generation failed')
            if i >= 3:
                samples.append(elapsed)
                fit_samples.append(result.get('position_yaw_build_ms',0.0))
                info = result.get('policy_status',{}).get('local_refinement',{})
                refinement_samples.append(info.get('elapsed_ms',0.0))
                reason = info.get('reason','DISABLED')
                reasons[reason] = reasons.get(reason,0)+1
        results.append({'refinement':refine,'yaw':yaw,'n':len(samples),
                        'p50_ms':round(float(np.percentile(samples,50)),3),
                        'p95_ms':round(float(np.percentile(samples,95)),3),
                        'max_ms':round(float(max(samples)),3),
                        'position_yaw_build_p95_ms':round(float(np.percentile(fit_samples,95)),3),
                        'refinement_p95_ms':round(float(np.percentile(refinement_samples,95)),3),
                        'refinement_outcomes':reasons})
    report = {'platform':platform.platform(),'python':platform.python_version(),
              'scope':'4x4m synthetic pillar map, 5cm cells, route + start position/yaw fit; excludes ROS, IPC and NX contention',
              'results':results}
    target = ROOT/'运行记录/codex_compute_baseline.json'
    target.parent.mkdir(exist_ok=True)
    target.write_text(json.dumps(report,ensure_ascii=False,indent=2)+'\n',encoding='utf8')
    print(json.dumps(report,ensure_ascii=False,indent=2))


if __name__ == '__main__':
    main()
