/* Ground-only SIL handover mode switches & live telemetry overlay (:8175). */
(function () {
  const $ = (id) => document.getElementById(id);

  async function postAction(body) {
    const res = await fetch('/api/action', {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify({ request_id: 'sil-' + Date.now(), ...body }),
    });
    return res.json();
  }

  async function applySilMode() {
    const mode = $('silPlanMode').value;
    const traj = $('silTrajType').value;
    const pure = $('silPureMode').value === 'true';
    const msg = $('silModeMsg');
    msg.textContent = '正在应用内核设置...';
    try {
      const r1 = await postAction({
        action: 'set_sil_planner',
        planning_mode: mode,
        trajectory_type: traj,
        handover: mode === 'preplan',
        no_directed_scan: mode === 'preplan',
      });
      const r2 = await postAction({
        action: 'set_pure_exploration',
        enabled: pure,
      });
      if (r1.accepted === false || r2.accepted === false) {
        msg.textContent = '切换被拒绝：' + (r1.reason || r2.reason || '仅地面未解锁时可修改');
      } else {
        msg.textContent = `已应用：${mode}/${traj} · ${pure ? '纯探索首飞' : '完整ET10搜寻'}`;
      }
    } catch (err) {
      msg.textContent = '请求失败：' + err;
    }
  }

  let yawPlannerEnabled = true;
  let refineEnabled = true;
  function renderTelemetry(state) {
    const sh = state && state.sil_handover;
    if (!sh) return;
    refineEnabled = Boolean(sh.local_view_refinement?.enabled);
    yawPlannerEnabled = Boolean(sh.yaw_planner?.enabled);
    const yawBtn = $('btnYawMode');
    if (yawBtn) {
      yawBtn.textContent = yawPlannerEnabled ? '航向模式：偏航转头' : '航向模式：跟随航线方向';
    }
    const armed = Boolean(state.armed);
    const groundEditable = !armed && (state.phase === 'READY' || state.phase === 'LANDED');
    ['silPlanMode', 'silTrajType', 'silPureMode', 'applySilMode', 'btnYawMode'].forEach((id) => {
      const el = $(id);
      if (el) el.disabled = !groundEditable;
    });
    const banner = $('pureBanner');
    if (banner) banner.classList.toggle('on', Boolean(sh.pure_exploration_mode));

    const infCm = sh.obstacle_inflation_m != null ? Math.round(sh.obstacle_inflation_m * 100) : '--';
    const unkCm = sh.unknown_envelope_m != null ? Math.round(sh.unknown_envelope_m * 100) : '--';
    if ($('silClearance')) $('silClearance').textContent = `${infCm} / ${unkCm} cm`;

    const hs = sh.handover_stats || {};
    if ($('silHandoverStat')) $('silHandoverStat').textContent = `${hs.committed || 0} / ${hs.attempted || 0}`;
    if ($('silPlanMs')) $('silPlanMs').textContent = sh.last_plan_ms != null ? `${sh.last_plan_ms.toFixed(1)} ms` : '-- ms';
    const pj = sh.publish_jitter || {};
    if ($('silJitterMs')) {
      const p99 = pj.p99_ms != null ? pj.p99_ms.toFixed(1) : '--';
      const mx = pj.max_ms != null ? pj.max_ms.toFixed(1) : '--';
      $('silJitterMs').textContent = `${p99} / ${mx} ms`;
    }
  }

  async function pollSilState() {
    try {
      const res = await fetch('/api/state', { cache: 'no-store' });
      if (res.ok) renderTelemetry(await res.json());
    } catch (_) {
      // Main nav.js handles offline banner.
    }
  }

  window.addEventListener('DOMContentLoaded', () => {
    const yawBtn = $('btnYawMode');
    if (yawBtn) {
      yawBtn.addEventListener('click', async () => {
        const nextYaw = !yawPlannerEnabled;
        try {
          const result = await postAction({ action: 'set_codex_options', local_view_refinement: refineEnabled, yaw_planner: nextYaw });
          if ($('yawModeMsg')) {
            $('yawModeMsg').textContent = result.queued
              ? (`已提交切换：${nextYaw ? '偏航转头（观测视点）' : '跟随航线方向'}`)
              : (result.reason || '请求失败');
          }
        } catch (error) {
          if ($('yawModeMsg')) $('yawModeMsg').textContent = '请求失败：' + error;
        }
      });
    }
    const btn = $('applySilMode');
    if (btn) btn.addEventListener('click', applySilMode);
    setInterval(pollSilState, 800);
  });
})();
