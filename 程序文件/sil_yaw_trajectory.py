"""Small scalar cubic B-spline yaw planner sharing the position trajectory clock."""
import math
import numpy as np


def wrap(angle):
    return math.atan2(math.sin(angle), math.cos(angle))


class YawTrajectory:
    def __init__(self, control, dt, *, target_fraction=1.0, view_targets=()):
        self.control = np.asarray(control, dtype=float)
        self.dt = float(dt)
        if (self.control.ndim != 1 or len(self.control) < 7 or self.dt <= 0
                or not math.isfinite(self.dt) or not np.all(np.isfinite(self.control))):
            raise ValueError('invalid yaw spline')
        self.duration = (len(self.control) - 3) * self.dt
        self.target_fraction = float(target_fraction)
        self.view_targets = list(view_targets)

    def sample(self, elapsed):
        t = float(np.clip(elapsed, 0.0, self.duration))
        i = min(len(self.control) - 4, int(t / self.dt))
        u = float(np.clip((t - i * self.dt) / self.dt, 0.0, 1.0))
        q0, q1, q2, q3 = self.control[i:i + 4]
        b = np.array([(q0 + 4*q1 + q2)/6, (4*q1 + 2*q2)/6,
                      (2*q1 + 4*q2)/6, (q1 + 4*q2 + q3)/6])
        d = 3*np.diff(b)/self.dt
        a = 2*np.diff(d)/self.dt
        value = (1-u)**3*b[0] + 3*(1-u)**2*u*b[1] + 3*(1-u)*u*u*b[2] + u**3*b[3]
        rate = (1-u)**2*d[0] + 2*(1-u)*u*d[1] + u*u*d[2]
        acceleration = (1-u)*a[0] + u*a[1]
        return float(value), float(rate), float(acceleration)

    def bounds(self):
        # Exact continuous global extrema across all cubic B-spline spans:
        # velocity is piecewise quadratic (closed-form endpoints + interior vertex),
        # acceleration is piecewise linear (exact at knot endpoints).
        q = self.control
        dt = self.dt
        d0 = (q[2:-1] - q[:-3]) / (2.0 * dt)
        d1 = (q[2:-1] - q[1:-2]) / dt
        d2 = (q[3:] - q[1:-2]) / (2.0 * dt)
        max_rate = float(max(np.max(np.abs(d0)), np.max(np.abs(d2))))
        denom = d0 - 2.0 * d1 + d2
        nz = np.abs(denom) > 1e-12
        if np.any(nz):
            u_star = np.where(nz, (d0 - d1) / np.where(nz, denom, 1.0), -1.0)
            inside = nz & (u_star > 0.0) & (u_star < 1.0)
            if np.any(inside):
                v_star = d0[inside] + u_star[inside] * (d1[inside] - d0[inside])
                max_rate = max(max_rate, float(np.max(np.abs(v_star))))
        max_acc = float(np.max(np.abs(np.diff(q, n=2) / (dt * dt))))
        return max_rate, max_acc

    def payload(self):
        return {'control': self.control.tolist(), 'dt': self.dt,
                'target_fraction': self.target_fraction, 'view_targets': self.view_targets}

    @classmethod
    def from_payload(cls, payload):
        return cls(payload['control'], payload['dt'],
                   target_fraction=payload.get('target_fraction', 1.0),
                   view_targets=payload.get('view_targets', []))


def reached_view_targets(position, targets, tolerance=0.12):
    """Keep route anchors only when the fitted position spline actually reaches them."""
    if not targets:
        return []
    times = np.linspace(0.0, position.duration, 65)
    if hasattr(position, 'sample_positions'):
        points = position.sample_positions(times)[:, :2]
    else:
        points = np.array([position.sample(t)[0][:2] for t in times])
    result = []
    previous = 0
    for target in targets:
        point = np.asarray(target['point'], dtype=float)[:2]
        distances = np.linalg.norm(points[previous:] - point, axis=1)
        i = previous + int(np.argmin(distances))
        if float(np.linalg.norm(points[i] - point)) <= tolerance:
            result.append({**target, 'time_s': float(times[i])})
            previous = i
    return result


def build_yaw_trajectory(position, start_state, targets, cfg):
    """Fit bounded yaw, softening observation goals before changing any position timing."""
    if not cfg.get('enabled', False):
        return None
    state = np.asarray(start_state, dtype=float)
    rate_limit = float(cfg.get('max_rate_rad_s', 0.65))
    acc_limit = float(cfg.get('max_acc_rad_s2', 0.8))
    if (state.shape != (3,) or not np.all(np.isfinite(state))
            or rate_limit <= 0 or acc_limit <= 0
            or abs(state[1]) > rate_limit + 1e-6 or abs(state[2]) > acc_limit + 1e-6):
        raise ValueError('invalid yaw boundary or limits')
    duration = float(position.duration)
    target_dt = max(0.15, float(cfg.get('dt_s', 0.28)))
    segments = min(40, max(6, int(round(duration / target_dt))))
    dt = duration / segments
    if dt <= 1e-6:
        raise ValueError('yaw duration too short')
    count = segments + 3
    anchors = reached_view_targets(position, targets)
    sample_times = np.arange(2, segments - 1, dtype=float) * dt
    reference = []
    previous = float(state[0])
    lookahead = max(0.05, float(cfg.get('lookahead_s', 0.45)))
    if len(sample_times) > 0:
        if hasattr(position, 'sample_positions'):
            p_arr = position.sample_positions(sample_times)[:, :2]
            a_arr = position.sample_positions(np.minimum(duration, sample_times + lookahead))[:, :2]
            dirs = a_arr - p_arr
        else:
            dirs = np.array([
                position.sample(min(duration, float(t) + lookahead))[0][:2] - position.sample(float(t))[0][:2]
                for t in sample_times
            ])
        norms = np.hypot(dirs[:, 0], dirs[:, 1])
        window = min(1.2, max(0.3, duration * 0.25))
        for idx_t, t in enumerate(sample_times.tolist()):
            desired = math.atan2(float(dirs[idx_t, 1]), float(dirs[idx_t, 0])) if norms[idx_t] > 0.015 else previous
            for anchor in anchors:
                distance_t = abs(t - anchor['time_s'])
                weight = max(0.0, 1.0 - distance_t / window)
                if weight > 0.0:
                    desired += weight * wrap(float(anchor['yaw']) - desired)
            previous += wrap(desired - previous)
            reference.append(previous)
    end_velocity = position.sample(duration)[1][:2]
    end_desired = reference[-1] if reference else float(state[0])
    terminal = [a for a in anchors if np.linalg.norm(np.asarray(a['point'])[:2] - position.end[:2]) <= 0.12]
    if terminal:
        end_desired += wrap(float(terminal[-1]['yaw']) - end_desired)
    elif np.linalg.norm(end_velocity) > 0.035:
        end_desired += wrap(math.atan2(end_velocity[1], end_velocity[0]) - end_desired)
    reference = np.asarray(reference, dtype=float)
    identity = np.eye(count)
    d2 = np.diff(identity, n=2, axis=0) / (dt * dt)
    d3 = np.diff(identity, n=3, axis=0) / (dt * dt * dt)
    # Continuous-time dt-invariant smoothness integral: int (w_j * jerk^2 + w_a * acc^2) dt.
    hessian = (0.04 * dt) * (d3.T @ d3) + (0.45 * dt) * (d2.T @ d2)
    free = np.arange(3, segments)
    fixed = np.r_[0:3, segments:count]
    # Boundary controls lock yaw/rate/acceleration exactly at the shared handover time.
    psi, rate, acceleration = state
    q0 = psi - dt*rate + dt*dt*acceleration/3
    q1 = psi - dt*dt*acceleration/6
    q2 = psi + dt*rate + dt*dt*acceleration/3

    # Minimum-effort coasting stop from current angular rate (never overshoots in wrong direction).
    stop_dist = rate * abs(rate) / (2.0 * max(1e-6, acc_limit))
    max_coast = 0.35 * rate * duration
    coast_offset = max(-abs(max_coast), min(abs(max_coast), stop_dist)) if abs(max_coast) > 0 else 0.0
    if rate * coast_offset < 0.0:
        coast_offset = 0.0
    coast_end = psi + coast_offset

    # FUEL-style reference shaping: follow the forward flight tangent (raw_pts) during
    # cruise for front-camera obstacle safety, and only start turning toward a differing
    # terminal observation yaw inside the backward kinematic reachability cone before end.
    def _shape_targets(frac):
        end_target = coast_end + frac * (end_desired - coast_end)
        if len(free) == 0:
            return end_target, np.empty(0, dtype=float)
        base_u = np.arange(2, segments - 1, dtype=float) / float(segments)
        if frac <= 1e-9:
            return end_target, psi + (end_target - psi) * base_u
        raw_pts = coast_end + frac * (reference - coast_end)
        # Backward kinematic cone from end_target: keeps mid-flight aligned with forward
        # tangent while guaranteeing smooth arrival at end_target within rate_limit.
        cone_rate = 0.78 * rate_limit
        guided = raw_pts.copy()
        for k in range(len(free) - 1, -1, -1):
            t_rem = max(dt, duration - float(sample_times[k]))
            max_dev = cone_rate * t_rem
            lo_k = end_target - max_dev
            hi_k = end_target + max_dev
            if guided[k] < lo_k:
                guided[k] = lo_k
            elif guided[k] > hi_k:
                guided[k] = hi_k
        cur_p = float(psi) + float(rate) * dt
        cur_v = float(rate)
        v_cap = 0.94 * rate_limit
        a_cap = 0.88 * acc_limit
        shaped = np.empty(len(free), dtype=float)
        for idx_k, target_p in enumerate(guided):
            err = float(target_p) - cur_p
            v_des = max(-v_cap, min(v_cap, err / max(dt, 1e-6)))
            dv = max(-a_cap * dt, min(a_cap * dt, v_des - cur_v))
            cur_v = max(-v_cap, min(v_cap, cur_v + dv))
            cur_p += cur_v * dt
            shaped[idx_k] = cur_p
        return end_target, shaped

    h_ff = hessian[np.ix_(free, free)]
    h_fb = hessian[np.ix_(free, fixed)]
    w_track = 0.25 * dt
    mat_track = h_ff + w_track * np.eye(len(free))

    def _solve_fraction(frac, track_weight=w_track):
        end_val, wanted = _shape_targets(frac)
        controls = np.empty(count, dtype=float)
        controls[fixed] = [q0, q1, q2, end_val, end_val, end_val]
        if len(free) > 0:
            if track_weight > 0.0:
                rhs = -h_fb @ controls[fixed] + track_weight * wanted
                controls[free] = np.linalg.solve(mat_track if track_weight == w_track else (h_ff + track_weight * np.eye(len(free))), rhs)
            else:
                controls[free] = np.linalg.solve(h_ff, -h_fb @ controls[fixed])
        traj = YawTrajectory(controls, dt, target_fraction=frac, view_targets=anchors)
        r_b, a_b = traj.bounds()
        if r_b <= rate_limit + 1e-7 and a_b <= acc_limit + 1e-7:
            return traj
        return None

    # Fast path: try full target first (succeeds on most turns with shaped reference).
    full_traj = _solve_fraction(1.0)
    if full_traj is not None:
        return full_traj

    # Continuous bisection for maximum feasible fraction in [0.0, 1.0] (avoids 0.10 cliff).
    best_traj = _solve_fraction(0.0)
    if best_traj is None:
        best_traj = _solve_fraction(0.0, track_weight=0.0)
    lo_f, hi_f = 0.0, 1.0
    for _ in range(6):
        mid_f = 0.5 * (lo_f + hi_f)
        cand = _solve_fraction(mid_f)
        if cand is not None:
            best_traj = cand
            lo_f = mid_f
        else:
            hi_f = mid_f
    if best_traj is not None:
        return best_traj

    # Free-terminal-rate C2 fallback: when fixed zero-terminal-rate [end, end, end] is
    # kinematically infeasible on a short reversal handover, lock only the start boundary
    # Q[0..2] (exact C2 join) and solve minimum-acceleration free controls Q[3..count-1].
    fixed_start = np.arange(0, 3)
    free_all = np.arange(3, count)
    h_aa = hessian[np.ix_(free_all, free_all)]
    h_ab = hessian[np.ix_(free_all, fixed_start)]
    q_start = np.array([q0, q1, q2], dtype=float)
    target_vec = np.full(len(free_all), end_desired, dtype=float)
    for w_end in (0.15, 0.05, 0.01, 0.0):
        controls = np.empty(count, dtype=float)
        controls[fixed_start] = q_start
        if w_end > 0.0:
            mat = h_aa + w_end * np.eye(len(free_all))
            rhs = -h_ab @ q_start + w_end * target_vec
        else:
            mat = h_aa + 1e-9 * np.eye(len(free_all))
            rhs = -h_ab @ q_start
        controls[free_all] = np.linalg.solve(mat, rhs)
        traj = YawTrajectory(controls, dt, target_fraction=0.0, view_targets=anchors)
        r_b, a_b = traj.bounds()
        if r_b <= rate_limit + 1e-7 and a_b <= acc_limit + 1e-7:
            return traj
    raise ValueError('no feasible C2 yaw spline')


def yaw_join_errors(old, old_elapsed, new):
    a = old.sample(old_elapsed)
    b = new.sample(0.0)
    return abs(wrap(a[0] - b[0])), abs(a[1] - b[1]), abs(a[2] - b[2])
