#!/usr/bin/env python3
"""Embedded HTTP Web dashboard (:8175) for NX HITL SIL continuous-handover tests.

Provides:
- 5 explicit flight-control buttons: 起飞悬停 / 开始探索 / 终止探索 / 降落 / 复位
- Layered 2D occupancy map (real obstacle boxes vs EGO inflation vs unknown envelope vs safe free)
- Live 3D velocity & speed-scale readout
- Live Front Depth + Downward camera preview streams
"""
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import json
import threading

_HTML = """<!doctype html>
<html lang="zh-CN">
<head>
<meta charset="utf-8"/>
<meta name="viewport" content="width=device-width,initial-scale=1"/>
<title>NX HITL · SIL 连续交接控制台 (:8175)</title>
<style>
  :root{--bg:#0f172a;--card:#1e293b;--border:#334155;--text:#e2e8f0;--muted:#94a3b8;--ok:#22c55e;--warn:#f59e0b;--err:#ef4444;--accent:#38bdf8;}
  *{box-sizing:border-box;margin:0;padding:0}
  body{background:var(--bg);color:var(--text);font:14px/1.45 system-ui,-apple-system,sans-serif;padding:14px}
  header{display:flex;justify-content:space-between;align-items:center;flex-wrap:wrap;gap:10px;margin-bottom:12px;padding-bottom:10px;border-bottom:1px solid var(--border)}
  h1{font-size:18px;font-weight:600}
  .badge{display:inline-block;padding:3px 10px;border-radius:999px;font-size:12px;font-weight:600;background:#1e3a8a;color:#93c5fd}
  .badge.ok{background:#14532d;color:#86efac}.badge.warn{background:#78350f;color:#fde68a}.badge.err{background:#7f1d1d;color:#fca5a5}
  .toolbar{display:flex;gap:8px;flex-wrap:wrap;margin-bottom:10px;background:var(--card);border:1px solid var(--border);border-radius:10px;padding:10px 12px;align-items:center}
  select{background:#0f172a;color:var(--text);border:1px solid var(--border);border-radius:8px;padding:6px 10px;font-size:13px;cursor:pointer}
  .cfg-bar{display:flex;gap:12px;flex-wrap:wrap;margin-bottom:12px;background:var(--card);border:1px solid var(--border);border-radius:10px;padding:8px 12px;align-items:center;font-size:13px}
  .cfg-bar label{color:var(--muted);display:flex;align-items:center;gap:6px}
  button{border:none;border-radius:8px;padding:8px 14px;font-weight:600;cursor:pointer;color:#fff;font-size:13px;transition:opacity .15s}
  button:hover{opacity:.88}
  .btn-takeoff{background:#0284c7}
  .btn-start{background:#16a34a}
  .btn-stop{background:#ea580c}
  .btn-land{background:#d97706}
  .btn-reset{background:#475569}
  .grid{display:grid;grid-template-columns:1.15fr 1fr;gap:12px;align-items:start}
  @media(max-width:1020px){.grid{grid-template-columns:1fr}}
  .card{background:var(--card);border:1px solid var(--border);border-radius:10px;padding:12px;margin-bottom:12px}
  .card h2{font-size:13px;color:var(--muted);margin-bottom:8px;text-transform:uppercase;letter-spacing:.04em}
  canvas{width:100%;max-width:560px;aspect-ratio:1/1;background:#020617;border:1px solid var(--border);border-radius:8px;display:block;margin:0 auto}
  .kv{display:grid;grid-template-columns:repeat(2,1fr);gap:8px}
  .box{background:#0f172a;border:1px solid var(--border);border-radius:8px;padding:8px 10px}
  .box .k{font-size:11px;color:var(--muted)}
  .box .v{font-size:15px;font-weight:600;margin-top:2px;font-variant-numeric:tabular-nums}
  .box.vel-hi{border-color:#0284c7}
  .box.vel-hi .v{font-size:17px;color:#38bdf8}
  .cams{display:grid;grid-template-columns:1fr 1fr;gap:8px}
  .cam-wrap{background:#020617;border:1px solid var(--border);border-radius:8px;overflow:hidden;text-align:center}
  .cam-wrap img{width:100%;display:block;aspect-ratio:4/3;object-fit:contain;background:#020617}
  .cam-cap{font-size:11px;color:var(--muted);padding:4px 6px;border-top:1px solid var(--border)}
  .legend{display:flex;gap:10px;flex-wrap:wrap;justify-content:center;margin-top:8px;font-size:12px;color:var(--muted)}
  .dot{display:inline-block;width:10px;height:10px;border-radius:2px;margin-right:4px;vertical-align:middle}
  pre{background:#020617;border:1px solid var(--border);border-radius:8px;padding:8px;font-size:12px;max-height:145px;overflow:auto;color:#cbd5e1;margin-top:8px}
</style>
</head>
<body>
<header>
  <div>
    <h1>NX HITL · 8.实飞测试_重构_codex优化</h1>
    <div style="font-size:12px;color:var(--muted)">真实 PX4 MAVROS + 虚拟双目视觉 + NX C++ EGO + SIL C2 连续交接</div>
  </div>
  <div>
    <span id="phaseBadge" class="badge">CONNECTING</span>
    <span id="modeBadge" class="badge" style="margin-left:6px">-</span>
    <span id="scaleBadge" class="badge ok" style="margin-left:6px">1.00x</span>
  </div>
</header>

<div class="toolbar">
  <button class="btn-takeoff" onclick="sendCmd('takeoff_hover')">起飞悬停</button>
  <button class="btn-start" onclick="sendCmd('start_explore')">开始探索</button>
  <button class="btn-stop" onclick="sendCmd('stop_explore')">终止探索</button>
  <button class="btn-land" onclick="sendCmd('land')">降落</button>
  <button class="btn-reset" onclick="sendCmd('reset')">复位</button>
  <span id="cmdMsg" style="font-size:12px;color:var(--muted);margin-left:8px">待命：点击“起飞悬停”后，再手动点击“开始探索”</span>
</div>

<div class="cfg-bar">
  <label>速度档位
    <select id="selTier" onchange="applyCfg()">
      <option value="tier1">低速首飞 · 0.20 m/s (a=0.25, H=2.5m)</option>
      <option value="tier2" selected>中速巡航 · 0.35 m/s (a=0.40, H=3.2m)</option>
      <option value="tier3">进阶连续 · 0.50 m/s (a=0.55, H=3.8m)</option>
      <option value="tier4">HITL高速 · 0.80 m/s (a=0.90, H=4.5m)</option>
    </select>
  </label>
  <label>规划模式
    <select id="selMode" onchange="applyCfg()">
      <option value="preplan" selected>异步连续 (C2交接)</option>
      <option value="sync">同步规划 (逐段停稳再规划)</option>
    </select>
  </label>
  <label>任务模式
    <select id="selTask" onchange="applyCfg()">
      <option value="et10" selected>完整搜寻 (ET10 前视抢占 + 下视居中)</option>
      <option value="pure">纯探索模式 (忽略目标)</option>
    </select>
  </label>
  <button id="btnYawMode" class="btn-reset" onclick="toggleYawMode()">航向: 偏航转头</button>
  <span id="et10Badge" class="badge">ET10: 未发现</span>
</div>

<div class="grid">
  <div class="card">
    <h2>2D 实时建图 &amp; B 样条连续轨迹</h2>
    <canvas id="mapCanvas" width="480" height="480"></canvas>
    <div class="legend">
      <span><i class="dot" style="background:#1e293b"></i>未知</span>
      <span><i class="dot" style="background:#e2e8f0"></i>安全自由</span>
      <span><i class="dot" style="background:#fde047"></i>未知安全包络</span>
      <span><i class="dot" style="background:#fb923c"></i>EGO 膨胀区</span>
      <span><i class="dot" style="background:#991b1b"></i>实体障碍物</span>
      <span><i class="dot" style="background:#38bdf8"></i>B 样条</span>
      <span><i class="dot" style="background:#22c55e"></i>飞机</span>
    </div>
  </div>

  <div>
    <div class="card">
      <h2>双相机实时画面</h2>
      <div class="cams">
        <div class="cam-wrap">
          <img id="camFront" src="/api/cam/front.jpg" alt="前视深度相机"/>
          <div class="cam-cap">前视深度相机（伪彩）</div>
        </div>
        <div class="cam-wrap">
          <img id="camDown" src="/api/cam/down.jpg" alt="下视相机"/>
          <div class="cam-cap">下视虚拟相机（俯视）</div>
        </div>
      </div>
    </div>

    <div class="card">
      <h2>飞机速度与核心遥测</h2>
      <div class="kv">
        <div class="box vel-hi"><div class="k">实时速度 |v_xy| (倍率)</div><div class="v" id="velMain">-</div></div>
        <div class="box vel-hi"><div class="k">任务平均速度 (均值 / 峰值)</div><div class="v" id="velAvg">-</div></div>
        <div class="box"><div class="k">任务路程 / 探索耗时</div><div class="v" id="missionDist">-</div></div>
        <div class="box"><div class="k">速度分量 (vx, vy, vz)</div><div class="v" id="velVec">-</div></div>
        <div class="box"><div class="k">位置 (x, y, z) / 航向</div><div class="v" id="pos">-</div></div>
        <div class="box"><div class="k">最大跟踪误差 / 规划 p95</div><div class="v" id="errPlan">-</div></div>
        <div class="box"><div class="k">已知覆盖 / 自由占比</div><div class="v" id="cov">-</div></div>
        <div class="box"><div class="k">C2 交接 (成功 / 尝试)</div><div class="v" id="ho">-</div></div>
        <div class="box"><div class="k">50 Hz 抖动 (p95 / p99 / max)</div><div class="v" id="jit">-</div></div>
        <div class="box"><div class="k">软降速帧 / 硬刹 / 电池</div><div class="v" id="defBatt">-</div></div>
      </div>
      <pre id="events">等待数据...</pre>
    </div>
  </div>
</div>

<script>
const canvas = document.getElementById('mapCanvas');
const ctx = canvas.getContext('2d');
let lastMap = null;

async function sendCmd(action, extra) {
  try {
    const body = Object.assign({action}, extra || {});
    const r = await fetch('/api/cmd', {method:'POST', headers:{'Content-Type':'application/json'}, body:JSON.stringify(body)});
    const j = await r.json();
    document.getElementById('cmdMsg').textContent = j.msg || (j.ok ? ('已执行: ' + action) : ('拒绝: ' + (j.error||'')));
  } catch(e) { console.error(e); }
}

let yawPlannerEnabled = true;

function applyCfg() {
  sendCmd('set_config', {
    speed_tier: document.getElementById('selTier').value,
    planning_mode: document.getElementById('selMode').value,
    pure_exploration: document.getElementById('selTask').value === 'pure'
  });
}

function toggleYawMode() {
  sendCmd('set_config', { yaw_planner: !yawPlannerEnabled });
}

function drawMap(st, mp) {
  ctx.fillStyle = '#020617';
  ctx.fillRect(0, 0, canvas.width, canvas.height);
  if (!mp || !mp.w || !mp.h) return;
  const w = mp.w, h = mp.h, cells = mp.cells;
  const img = ctx.createImageData(w, h);
  const d = img.data;
  for (let ix = 0; ix < w; ix++) {
    for (let iy = 0; iy < h; iy++) {
      const v = cells[ix * h + iy];
      const py = h - 1 - iy;
      const idx = (py * w + ix) * 4;
      if (v === 0) { d[idx]=226; d[idx+1]=232; d[idx+2]=240; d[idx+3]=255; }
      else if (v === 1) { d[idx]=251; d[idx+1]=146; d[idx+2]=60; d[idx+3]=255; }
      else if (v === 2) { d[idx]=253; d[idx+1]=224; d[idx+2]=71; d[idx+3]=255; }
      else { d[idx]=30; d[idx+1]=41; d[idx+2]=59; d[idx+3]=255; }
    }
  }
  const off = document.createElement('canvas');
  off.width = w; off.height = h;
  off.getContext('2d').putImageData(img, 0, 0);
  ctx.imageSmoothingEnabled = false;
  ctx.drawImage(off, 0, 0, canvas.width, canvas.height);

  const b = mp.bounds;
  const toPx = (x, y) => [
    (x - b[0]) / Math.max(1e-6, b[2] - b[0]) * canvas.width,
    canvas.height - (y - b[1]) / Math.max(1e-6, b[3] - b[1]) * canvas.height
  ];

  if (mp.boxes && mp.boxes.length) {
    ctx.fillStyle = 'rgba(153,27,27,0.92)';
    ctx.strokeStyle = '#7f1d1d';
    ctx.lineWidth = 1.5;
    mp.boxes.forEach(bx => {
      const [x1, y2] = toPx(bx[0], bx[1]);
      const [x2, y1] = toPx(bx[2], bx[3]);
      ctx.fillRect(x1, y1, x2 - x1, y2 - y1);
      ctx.strokeRect(x1, y1, x2 - x1, y2 - y1);
    });
  }
  if (st.trail && st.trail.length > 1) {
    ctx.strokeStyle = 'rgba(34,197,94,0.6)';
    ctx.lineWidth = 2;
    ctx.beginPath();
    st.trail.forEach((pt, i) => {
      const [px, py] = toPx(pt[0], pt[1]);
      if (i === 0) ctx.moveTo(px, py); else ctx.lineTo(px, py);
    });
    ctx.stroke();
  }
  if (st.traj_pts && st.traj_pts.length > 1) {
    ctx.strokeStyle = '#38bdf8';
    ctx.lineWidth = 3;
    ctx.beginPath();
    st.traj_pts.forEach((pt, i) => {
      const [px, py] = toPx(pt[0], pt[1]);
      if (i === 0) ctx.moveTo(px, py); else ctx.lineTo(px, py);
    });
    ctx.stroke();
  }
  if (st.target_hint) {
    const [tx, ty] = toPx(st.target_hint[0], st.target_hint[1]);
    ctx.strokeStyle = '#a855f7'; ctx.lineWidth = 2.5;
    ctx.beginPath(); ctx.arc(tx, ty, 10, 0, Math.PI * 2); ctx.stroke();
    ctx.fillStyle = '#a855f7';
    ctx.beginPath(); ctx.arc(tx, ty, 4, 0, Math.PI * 2); ctx.fill();
  }
  if (st.p) {
    const [dx, dy] = toPx(st.p[0], st.p[1]);
    ctx.fillStyle = '#22c55e';
    ctx.beginPath(); ctx.arc(dx, dy, 6, 0, Math.PI * 2); ctx.fill();
    ctx.strokeStyle = '#ffffff'; ctx.lineWidth = 2;
    ctx.beginPath();
    ctx.moveTo(dx, dy);
    ctx.lineTo(dx + Math.cos(st.yaw || 0) * 14, dy - Math.sin(st.yaw || 0) * 14);
    ctx.stroke();
  }
}

async function pollState() {
  try {
    const r = await fetch('/api/state');
    const st = await r.json();
    const pb = document.getElementById('phaseBadge');
    pb.textContent = st.phase || '-';
    pb.className = 'badge ' + (st.phase === 'EXPLORING' ? 'ok' : (st.braking ? 'err' : 'warn'));
    document.getElementById('modeBadge').textContent = (st.mav_mode || '-') + (st.mav_armed ? ' · ARMED' : ' · DISARMED');
    const sc = st.speed_scale || 1.0;
    const sb = document.getElementById('scaleBadge');
    sb.textContent = sc < 0.95 ? `${sc.toFixed(2)}x 软降速` : '1.00x 全速';
    sb.className = 'badge ' + (sc < 0.95 ? 'warn' : 'ok');

    const locked = !(st.phase === 'IDLE' || st.phase === 'HOVER');
    ['selTier','selMode','selTask','btnYawMode'].forEach(id => { document.getElementById(id).disabled = locked; });
    if (st.speed_tier && document.activeElement !== document.getElementById('selTier')) document.getElementById('selTier').value = st.speed_tier;
    if (st.planning_mode && document.activeElement !== document.getElementById('selMode')) document.getElementById('selMode').value = st.planning_mode;
    if (typeof st.pure_exploration === 'boolean' && document.activeElement !== document.getElementById('selTask')) {
      document.getElementById('selTask').value = st.pure_exploration ? 'pure' : 'et10';
    }
    const eb = document.getElementById('et10Badge');
    if (st.target_found) { eb.textContent = 'ET10: 已锁定居中!'; eb.className = 'badge ok'; }
    else if (st.target_hint) { eb.textContent = `ET10: 已发现 (${st.target_hint[0]}, ${st.target_hint[1]})`; eb.className = 'badge warn'; }
    else { eb.textContent = st.pure_exploration ? 'ET10: 已关闭(纯探索)' : 'ET10: 搜寻中'; eb.className = 'badge'; }

    document.getElementById('velMain').textContent = `${(st.speed||0).toFixed(2)} m/s (${sc.toFixed(2)}x)`;
    document.getElementById('velAvg').textContent = `${(st.avg_speed||0).toFixed(2)} / ${(st.max_speed||0).toFixed(2)} m/s`;
    document.getElementById('missionDist').textContent = `${(st.mission_dist_m||0).toFixed(1)} m / ${(st.elapsed_s||0).toFixed(1)} s`;
    const vv = st.v || [0,0,0];
    document.getElementById('velVec').textContent = `${vv[0].toFixed(2)}, ${vv[1].toFixed(2)}, ${vv[2].toFixed(2)} m/s`;
    yawPlannerEnabled = Boolean(st.yaw_planner?.enabled);
    const yb = document.getElementById('btnYawMode');
    yb.textContent = yawPlannerEnabled ? '航向: 偏航转头' : '航向: 跟航线方向';
    yb.className = yawPlannerEnabled ? 'btn-takeoff' : 'btn-reset';
    const yawDeg = ((st.yaw || 0) * 180 / Math.PI).toFixed(0);
    document.getElementById('pos').textContent = st.p ? `${st.p.map(x=>x.toFixed(2)).join(', ')} / ${yawDeg}°` : '-';
    document.getElementById('errPlan').textContent = `${(st.max_track_err_m||0).toFixed(3)} m / ${(st.plan_p95_ms||0).toFixed(0)} ms`;
    document.getElementById('cov').textContent = `${(st.known_pct||0).toFixed(1)}% / ${(st.free_pct||0).toFixed(1)}%`;
    const hs = st.handover_stats || {};
    document.getElementById('ho').textContent = `${hs.committed||0} / ${hs.attempted||0}`;
    const j = st.publish_jitter || {};
    document.getElementById('jit').textContent = `${j.p95_ms||'-'} / ${j.p99_ms||'-'} / ${j.max_ms||'-'} ms`;
    document.getElementById('defBatt').textContent = `${st.soft_slowdown_ticks||0} / ${st.false_corridor_trips||0} / ${(st.batt_v||0).toFixed(1)}V`;
    document.getElementById('events').textContent = (st.recent_events || []).join('\\n') || '待命...';
    drawMap(st, lastMap);
  } catch(e) {}
}

async function pollMap() {
  try {
    const r = await fetch('/api/map');
    lastMap = await r.json();
  } catch(e) {}
}

function refreshCams() {
  const ts = Date.now();
  document.getElementById('camFront').src = '/api/cam/front.jpg?t=' + ts;
  document.getElementById('camDown').src = '/api/cam/down.jpg?t=' + ts;
}

setInterval(pollState, 250);
setInterval(pollMap, 1000);
setInterval(refreshCams, 250);
pollMap(); pollState();
</script>
</body>
</html>
"""


class NxHitlWebServer:
    """Non-blocking background HTTP server for NX HITL (:8175)."""

    def __init__(self, get_state_fn, get_map_fn, handle_cmd_fn, get_cam_fn=None, host='0.0.0.0', port=8175):
        self.host = host
        self.port = int(port)
        self._get_state = get_state_fn
        self._get_map = get_map_fn
        self._handle_cmd = handle_cmd_fn
        self._get_cam = get_cam_fn or (lambda _name: None)
        self._httpd = None
        self._thread = None

    def start(self):
        parent = self

        class Handler(BaseHTTPRequestHandler):
            def log_message(self, format, *args):
                return

            def _send_json(self, code, obj):
                body = json.dumps(obj, ensure_ascii=False).encode('utf-8')
                try:
                    self.send_response(code)
                    self.send_header('Content-Type', 'application/json; charset=utf-8')
                    self.send_header('Content-Length', str(len(body)))
                    self.end_headers()
                    self.wfile.write(body)
                except (BrokenPipeError, ConnectionResetError):
                    return

            def _send_jpeg(self, data):
                try:
                    if not data:
                        self.send_response(204)
                        self.end_headers()
                        return
                    self.send_response(200)
                    self.send_header('Content-Type', 'image/jpeg')
                    self.send_header('Cache-Control', 'no-store')
                    self.send_header('Content-Length', str(len(data)))
                    self.end_headers()
                    self.wfile.write(data)
                except (BrokenPipeError, ConnectionResetError):
                    return

            def do_GET(self):
                path = self.path.split('?', 1)[0]
                if path in ('/', '/index.html'):
                    body = _HTML.encode('utf-8')
                    self.send_response(200)
                    self.send_header('Content-Type', 'text/html; charset=utf-8')
                    self.send_header('Cache-Control', 'no-store')
                    self.send_header('Content-Length', str(len(body)))
                    self.end_headers()
                    self.wfile.write(body)
                elif path == '/api/health':
                    self._send_json(200, {'ok': True})
                elif path == '/api/state':
                    self._send_json(200, parent._get_state())
                elif path == '/api/map':
                    self._send_json(200, parent._get_map())
                elif path == '/api/cam/front.jpg':
                    self._send_jpeg(parent._get_cam('front'))
                elif path == '/api/cam/down.jpg':
                    self._send_jpeg(parent._get_cam('down'))
                else:
                    self.send_response(404)
                    self.end_headers()

            def do_POST(self):
                path = self.path.split('?', 1)[0]
                if path == '/api/cmd':
                    n = int(self.headers.get('Content-Length', '0'))
                    raw = self.rfile.read(n) if n > 0 else b'{}'
                    try:
                        req = json.loads(raw.decode('utf-8'))
                    except Exception:
                        req = {}
                    res = parent._handle_cmd(req)
                    self._send_json(200, res)
                else:
                    self.send_response(404)
                    self.end_headers()

        ThreadingHTTPServer.allow_reuse_address = True
        self._httpd = ThreadingHTTPServer((self.host, self.port), Handler)
        self._thread = threading.Thread(target=self._httpd.serve_forever, daemon=True, name='nx_hitl_web')
        self._thread.start()

    def stop(self):
        if self._httpd is not None:
            try:
                self._httpd.shutdown()
                self._httpd.server_close()
            except Exception:
                pass
            self._httpd = None
