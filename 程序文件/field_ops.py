"""Isolated packager & Windows lifecycle wrapper for 8.实飞测试_重构_codex优化.

Reuses Experiment 1 shared runtime, Experiment 2 real-flight perception/safety,
and Experiment 2 SIL Iter 01-05 core algorithms without modifying either original
directory. Enforces Fix-10:
- Generates core_shared.py, ego_launch_shared.py, ground_mapping_shared.py
- Locks web_port += 3 (default 8175) and remote_relative = drone_ws/j200_search_exp2_codex
- Keeps search.target == 'ET10' for deploy_search_nx.sh manifest verification
"""
import base64
import importlib.util
import io
import json
import shlex
import subprocess
import sys
import tarfile
import time
import urllib.request
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
EXP2_ROOT = ROOT.parent
EXP2_RF = EXP2_ROOT / '3.实飞测试'
EXP2_SIL = EXP2_ROOT / '1.软件在环'
BASE = EXP2_ROOT.parent / '实验一视觉下单机自主避障导航/3.实飞测试'

LOCKED_REMOTE_RELATIVE = 'drone_ws/j200_search_exp2_codex'
WEB_PORT_OFFSET = 3

if str(BASE / '程序文件') not in sys.path:
    sys.path.insert(0, str(BASE / '程序文件'))
_spec = importlib.util.spec_from_file_location('shared_field_ops_sil_rf', BASE / '程序文件/field_ops.py')
shared = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(shared)
shared.ROOT = ROOT
shared.LOG = ROOT / '运行记录'
shared.STATE = shared.LOG / 'windows_state.json'
shared.SELECTION = shared.LOG / 'last_aircraft.json'
base_config = shared.config


def search_config(aircraft_id=None):
    c = base_config(aircraft_id)
    network = shared.read_env(shared.network_file())
    c['runtime']['web_port'] = int(network.get('NAV_WEB_PORT', 8172)) + WEB_PORT_OFFSET
    if c['runtime']['web_port'] > 65535:
        raise ValueError('实验二 SIL 连续交接实飞网页端口超出范围')
    c['runtime']['remote_relative'] = LOCKED_REMOTE_RELATIVE
    c['runtime']['controller_script'] = 'sil_realflight_node.py'
    trial = c.get('search', {}).get('supervised_trial', {})
    profile = trial.get('aircraft_profiles', {}).get(c['runtime']['nx_ip'])
    if isinstance(profile, dict) and profile.get('operator_request'):
        trial.update(aircraft_ip=c['runtime']['nx_ip'], operator_request=profile['operator_request'])
    safety = c['safety']
    if (safety.get('incident_recovery_by_confirmation') is True
            and safety.get('flight_hold_reason')
            and safety['flight_hold_reason'] != safety.get('incident_recovery_reason')):
        raise ValueError('定位恢复配置不一致：flight_hold_reason 与 incident_recovery_reason 必须对应同一项')
    if c.get('search', {}).get('target') != 'ET10':
        raise ValueError('配置项 search.target 必须保持 ET10 以满足 deploy_search_nx.sh 校验')
    return c


shared.config = search_config
_shared_start = shared.start
_shared_kill_tunnel = shared.kill_tunnel


def process_running(pid):
    ctypes = shared.ctypes
    k = ctypes.WinDLL('kernel32', use_last_error=True)
    k.OpenProcess.restype = ctypes.c_void_p
    k.OpenProcess.argtypes = [ctypes.c_ulong, ctypes.c_int, ctypes.c_ulong]
    k.GetExitCodeProcess.argtypes = [ctypes.c_void_p, ctypes.POINTER(ctypes.c_ulong)]
    k.CloseHandle.argtypes = [ctypes.c_void_p]
    handle = k.OpenProcess(0x1000, False, int(pid))
    if not handle:
        return False
    code = ctypes.c_ulong()
    try:
        return bool(k.GetExitCodeProcess(handle, ctypes.byref(code)) and code.value == 259)
    finally:
        k.CloseHandle(handle)


def search_kill_tunnel(saved):
    if not saved.get('tunnel_pid') or not process_running(saved['tunnel_pid']):
        return
    try:
        _shared_kill_tunnel(saved)
    except subprocess.CalledProcessError:
        if process_running(saved['tunnel_pid']):
            raise


shared.kill_tunnel = search_kill_tunnel


def prepare_sensor_irq(runtime):
    source = (EXP2_RF / '程序文件/sensor_irq.py').read_bytes()
    code = (
        "import base64,sys;sys.argv=['sensor_irq.py'];"
        "exec(compile(base64.b64decode(" + repr(base64.b64encode(source).decode()) + "),'sensor_irq.py','exec'))"
    )
    command = 'python3 -c ' + shlex.quote(code)
    p = subprocess.run(
        [shared.need('ssh'), *shared.options(r=runtime), shared.target(runtime), command],
        capture_output=True, text=True, encoding='utf8', env=shared.auth_env(), stdin=subprocess.DEVNULL,
    )
    if p.returncode:
        raise RuntimeError('USB 中断检查失败：' + (p.stderr or p.stdout).strip())
    record = json.loads(p.stdout.strip())
    if record['state'] == 'NEEDS_APPLY':
        apply_code = code.replace("sys.argv=['sensor_irq.py']", "sys.argv=['sensor_irq.py','--apply']")
        password = shared.credentials(shared.network_file())[1]
        if shared.ssh(runtime, 'sudo -S -p ' + shlex.quote('') + ' python3 -c ' + shlex.quote(apply_code),
                      data=(password + '\n').encode()):
            raise RuntimeError('地面 USB 中断分离失败；尚未启动新的实验程序')
        print('已将相机 USB 中断与无线网卡中断分开；重启 NX 后一键启动会重新应用。', flush=True)
    elif record['state'] == 'READY':
        print('相机 USB 中断分离已生效。', flush=True)


def ensure_search_web(runtime):
    saved = shared.state()
    if not saved:
        raise RuntimeError('未找到本轮网页隧道记录；保留机载程序')
    actual = saved['runtime']
    for key in ('nx_ip', 'nx_user', 'remote_relative', 'web_port', 'aircraft_id'):
        if actual.get(key) != runtime.get(key):
            raise RuntimeError('网页隧道与所选飞机不匹配；未修改连接')
    opener = urllib.request.build_opener(urllib.request.ProxyHandler({}))
    url = 'http://127.0.0.1:%d/api/health' % actual.get('local_web_port', actual['web_port'])

    def healthy():
        try:
            with opener.open(url, timeout=2) as response:
                s = json.load(response)
            return isinstance(s.get('updated_wall'), (int, float))
        except (OSError, ValueError):
            return False

    if healthy():
        return actual
    print('网页隧道未响应，重建本实验的本机连接；不重启机载程序。', flush=True)
    shared.kill_tunnel(saved)
    command = [sys.executable, '-B', str(BASE / '程序文件/tunnel_watch.py'), '--runtime-json', json.dumps(actual)]
    with (shared.LOG / 'ssh_tunnel.log').open('ab') as log:
        watcher = subprocess.Popen(
            command, stdin=subprocess.DEVNULL, stdout=log, stderr=log,
            creationflags=subprocess.CREATE_NO_WINDOW, env=shared.auth_env(),
        )
    saved.update(tunnel_pid=watcher.pid, tunnel_created=shared.identity(watcher.pid), tunnel_supervised=True)
    tmp = shared.STATE.with_suffix('.tmp')
    tmp.write_text(json.dumps(saved), encoding='utf8')
    tmp.replace(shared.STATE)
    deadline = time.monotonic() + 20
    while time.monotonic() < deadline:
        if healthy():
            return actual
        if watcher.poll() is not None:
            break
        time.sleep(0.5)
    raise RuntimeError('网页隧道尚未恢复；保留机载程序和连接记录，请检查 SSH 隧道日志')


def prepare_search_start(runtime):
    print('先安全关闭所选飞机上的 SIL 连续交接实飞旧会话，再启动新会话。', flush=True)
    shared.stop(runtime, before_start=True)
    prepare_sensor_irq(runtime)


def search_start(runtime):
    _shared_start(runtime, prelaunch=prepare_search_start)
    if str(EXP2_RF / '程序文件') not in sys.path:
        sys.path.insert(0, str(EXP2_RF / '程序文件'))
    from startup_initialization import prepare_initialization
    actual = ensure_search_web(runtime)
    result = prepare_initialization(actual, shared.config()['commissioning']['expected_fcu_id'])
    shared.LOG.mkdir(exist_ok=True)
    (shared.LOG / 'startup_check_latest.json').write_text(
        json.dumps(result, ensure_ascii=False, indent=2), encoding='utf8'
    )


shared.start = search_start


def bundle(path):
    """Build deployment tar.gz merging Exp1 base, Exp2 RF hardware/safety, SIL core, and local fusion code."""
    with tarfile.open(path, 'w:gz') as tar:
        payload = json.dumps(shared.config(), ensure_ascii=False, indent=2).encode('utf-8')
        item = tarfile.TarInfo('配置.json')
        item.size = len(payload)
        item.mode = 0o600
        item.mtime = int(time.time())
        tar.addfile(item, io.BytesIO(payload))

        # 1. Layer Experiment 1 base -> Experiment 2 RF -> local SIL-handover RF overlay.
        merged = {p.name: p for p in (BASE / '程序文件').iterdir() if p.is_file()}
        merged.update({
            p.name: p for p in (EXP2_RF / '程序文件').iterdir()
            if p.is_file() and p.name != 'field_ops.py'
        })
        merged.update({
            p.name: p for p in (ROOT / '程序文件').iterdir()
            if p.is_file() and p.name != 'field_ops.py'
        })

        # 2. Fix-10: Exact Experiment 1 aliases required by REALFLIGHT_Common/deploy_search_nx.sh
        tar.add(BASE / '程序文件/core.py', arcname='程序文件/core_shared.py')
        tar.add(BASE / '程序文件/ego_launch.py', arcname='程序文件/ego_launch_shared.py')
        tar.add(BASE / '程序文件/ground_mapping.py', arcname='程序文件/ground_mapping_shared.py')

        # 3. Pure SIL core algorithm modules (prefer local refactored versions in ROOT/程序文件).
        if 'sil_exploration_policy.py' not in merged:
            tar.add(EXP2_SIL / '程序文件/core/exploration_policy.py', arcname='程序文件/sil_exploration_policy.py')
        if 'sil_smooth_trajectory.py' not in merged:
            tar.add(EXP2_SIL / '程序文件/core/smooth_trajectory.py', arcname='程序文件/sil_smooth_trajectory.py')

        for name, p in sorted(merged.items()):
            if p.suffix in ['.py', '.sh', '.json', '.html', '.css', '.js']:
                tar.add(p, arcname='程序文件/' + name)

        # 3b. Bundle Stage-1 C++17 planner kernel sources (zero external header dependencies).
        cpp_dir = ROOT / '程序文件/cpp'
        if cpp_dir.is_dir():
            for p in sorted(cpp_dir.iterdir()):
                if p.is_file() and p.suffix in ('.h', '.hpp', '.cpp'):
                    tar.add(p, arcname='程序文件/cpp/' + p.name)

        # 4. Reuse verified ET10 recognition models from 3.实飞测试/程序文件/models.
        models = EXP2_RF / '程序文件/models'
        if models.is_dir():
            for p in models.rglob('*'):
                allowed = ('.onnx', '.engine', '.json')
                if 'joint' in p.relative_to(models).parts:
                    allowed += ('.pt', '.safetensors', '.md', '.jpg', '.png')
                if p.parent == models and p.name.startswith('down_geometry'):
                    allowed += ('.jpg',)
                if p.is_file() and not p.is_symlink() and p.suffix in allowed:
                    tar.add(p, arcname=p.relative_to(EXP2_RF).as_posix())

        tar.add(shared.deployment_dir() / 'deploy_search_nx.sh', arcname='部署/deploy_nx.sh')
        tar.add(
            BASE.parent / '1.软件在环/源代码/src',
            arcname='ego_ws/src',
            filter=lambda i: None if '__pycache__' in i.name else i,
        )


shared.make_bundle = bundle


def __getattr__(name):
    return getattr(shared, name)


if __name__ == '__main__':
    try:
        shared.main()
    except Exception as exc:
        print('[失败]', str(exc), file=sys.stderr)
        sys.exit(1)
