"""C2 quintic Bezier motion, certified inside observed inflated free cells.

Control-hull containment certifies the whole curve, not only drawn samples.
Derivative control polygons bound speed/acceleration/jerk for all time.
"""
import math
import cv2
import numpy as np

try:
    import sil_cpp_runtime as _sil_cpp
except ImportError:
    _sil_cpp = None


def _cpp_backend():
    return None if _sil_cpp is None else _sil_cpp.get_backend()


def evaluate(control,u):
    """使用 De Casteljau 算法在归一化参数 ``u`` 处求值贝塞尔控制多边形。

    Args:
        control: 控制点数组，形状 ``(deg+1, D)``。
        u: 归一化参数 ``[0, 1]``。

    Returns:
        np.ndarray: 曲线在 ``u`` 处的坐标或导数值。
    """
    points=np.array(control,dtype=float)
    for _ in range(len(points)-1):points=(1-u)*points[:-1]+u*points[1:]
    return points[0]


def norm_bound(control, limit=None):
    """通过向量化递归细分控制多边形，计算贝塞尔向量多项式欧氏模长的紧致上界。

    Args:
        control: 导数控制点数组，形状 ``(N, D)``。
        limit: 可选上界阈值；若未细分控制点已满足 ``<= limit`` 则直接短路返回。

    Returns:
        float: 曲线在 ``u in [0, 1]`` 上范数的严格上界。
    """
    n = len(control)
    if n == 0:
        return 0.0
    cpp = _cpp_backend()
    if cpp is not None:
        return cpp.bezier_norm_bound(control, limit=limit)
    c0 = np.asarray(control, dtype=float)
    raw_max = float(np.sqrt(np.max(np.sum(c0 * c0, axis=1))))
    if n <= 2 or (limit is not None and raw_max <= float(limit) + 1e-9):
        return raw_max
    # Vectorized 4-level de Casteljau subdivision (16 pieces) with zero Python per-piece allocations.
    pieces = c0[None, :, :]
    if n == 3:
        for _ in range(4):
            p0, p1, p2 = pieces[:, 0], pieces[:, 1], pieces[:, 2]
            m01 = 0.5 * (p0 + p1)
            m12 = 0.5 * (p1 + p2)
            m = 0.5 * (m01 + m12)
            left = np.stack((p0, m01, m), axis=1)
            right = np.stack((m, m12, p2), axis=1)
            pieces = np.concatenate((left, right), axis=0)
        return float(np.sqrt(np.max(np.sum(pieces * pieces, axis=2))))
    for _ in range(4):
        left = np.empty_like(pieces)
        right = np.empty_like(pieces)
        work = pieces
        left[:, 0] = work[:, 0]
        right[:, -1] = work[:, -1]
        for k in range(1, n):
            work = 0.5 * (work[:, :-1] + work[:, 1:])
            left[:, k] = work[:, 0]
            right[:, n - 1 - k] = work[:, -1]
        pieces = np.concatenate((left, right), axis=0)
    return float(np.sqrt(np.max(np.sum(pieces * pieces, axis=2))))


def hull_free(control, grid, safe):
    """利用分离轴定理（SAT）认证控制点二维凸包完全落入安全栅格内。

    Args:
        control: 控制点数组，至少包含前两维 ``(x, y)``。
        grid: ``Grid`` 地图对象。
        safe: 布尔安全掩码数组。

    Returns:
        bool: 若整个凸包不与任何不安全栅格相交（闭集）则返回 ``True``。
    """
    cpp = _cpp_backend()
    if cpp is not None:
        return cpp.hull_free(control, safe, float(grid.res), float(grid.lo[0]), float(grid.lo[1]))
    pts = np.asarray(control[:, :2], dtype=float)
    xs = pts[:, 0]
    ys = pts[:, 1]
    inv_res = 1.0 / float(grid.res)
    lo0 = int(math.floor((float(xs.min()) - float(grid.lo[0])) * inv_res - 1e-8))
    lo1 = int(math.floor((float(ys.min()) - float(grid.lo[1])) * inv_res - 1e-8))
    hi0 = int(math.floor((float(xs.max()) - float(grid.lo[0])) * inv_res + 1e-8))
    hi1 = int(math.floor((float(ys.max()) - float(grid.lo[1])) * inv_res + 1e-8))
    if lo0 < 0 or lo1 < 0 or hi0 >= int(grid.n[0]) or hi1 >= int(grid.n[1]):
        return False
    # Fast AABB certificate: if every cell in the bounding box is safe, the convex hull is strictly safe.
    sub = safe[lo0:hi0 + 1, lo1:hi1 + 1]
    if bool(sub.all()):
        return True
    hull = cv2.convexHull(pts.astype('float32')).reshape(-1, 2).astype(float)
    axes = [(1.0, 0.0), (0.0, 1.0)]
    nh = len(hull)
    for idx_h in range(nh):
        a = hull[idx_h]
        b = hull[(idx_h + 1) % nh]
        dx = float(b[0] - a[0])
        dy = float(b[1] - a[1])
        if dx * dx + dy * dy > 1e-16:
            axes.append((-dy, dx))
    cells = np.argwhere(~sub)
    if not len(cells):
        return True
    cells[:, 0] += lo0
    cells[:, 1] += lo1
    axes = np.asarray(axes, dtype=float)
    bottoms = grid.lo + cells * grid.res
    projected = bottoms @ axes.T
    square_min = projected + np.minimum(axes * grid.res, 0.0).sum(axis=1)
    square_max = projected + np.maximum(axes * grid.res, 0.0).sum(axis=1)
    polygon = hull @ axes.T
    intersects = np.all((square_max >= polygon.min(axis=0) - 1e-8) &
                        (square_min <= polygon.max(axis=0) + 1e-8), axis=1)
    return not bool(intersects.any())


def _solve_handover_piece0(p0,v0,a0,p1,w1,grid,safe,max_vel,max_acc,max_jerk):
    """求解从当前运动状态 ``(p0, v0, a0)`` 衔接到下一路点 ``(p1, w1)`` 的五次贝塞尔首段。

    Args:
        p0: 交接起点位置。
        v0: 交接起点速度。
        a0: 交接起点加速度。
        p1: 首段终点位置。
        w1: 首段终点期望速度。
        grid: ``Grid`` 地图对象。
        safe: 安全掩码。
        max_vel: 最大速度约束（m/s）。
        max_acc: 最大加速度约束（m/s²）。
        max_jerk: 最大加加速度约束（m/s³）。

    Returns:
        tuple[float | None, np.ndarray | None]: ``(最优时长 T, 五次贝塞尔控制点)``；无解返回 ``(None, None)``。
    """
    length0=float(np.linalg.norm(p1-p0))
    t_lo=max(.25,length0/max_vel*.75)
    t_hi=min(8.0,max(t_lo*4.0,length0/max(.05,.30*max_vel)+1.5,4.0))
    if t_hi<=t_lo: t_hi=t_lo*2.0

    def try_build(T):
        c=np.array([
            p0,
            p0+v0*T/5.,
            p0+2.*v0*T/5.+a0*(T*T)/20.,
            p1-2.*w1*T/5.,
            p1-w1*T/5.,
            p1,
        ],dtype=float)
        d1=5.*np.diff(c,axis=0)/T; d2=4.*np.diff(d1,axis=0)/T; d3=3.*np.diff(d2,axis=0)/T
        if norm_bound(d1)>max_vel+1e-6 or norm_bound(d2)>max_acc+1e-6 or norm_bound(d3)>max_jerk+1e-6:
            return None
        if not hull_free(c,grid,safe):
            return None
        return c

    grid_T=np.geomspace(t_lo,t_hi,28)
    best_idx=None; best_c=None
    for idx,T in enumerate(grid_T):
        c=try_build(float(T))
        if c is not None:
            best_idx=idx; best_c=c
            break
    if best_c is None: return None,None
    best_T=float(grid_T[best_idx])
    if best_idx>0:
        lo_T=float(grid_T[best_idx-1]); hi_T=best_T
        for _ in range(4):
            mid=.5*(lo_T+hi_T)
            c=try_build(mid)
            if c is not None: best_T,best_c,hi_T=mid,c,mid
            else: lo_T=mid
    return best_T,best_c


def _sample_polyline(points,num_samples):
    segs=np.linalg.norm(np.diff(points[:,:2],axis=0),axis=1)
    cum=np.concatenate([[0.],np.cumsum(segs)])
    total=float(cum[-1])
    if total<1e-9:
        return np.repeat(points[:1],num_samples,axis=0)
    targets=np.linspace(0.,total,num_samples)
    out=np.empty((num_samples,3),dtype=float)
    for k,s in enumerate(targets):
        idx=int(np.searchsorted(cum,s,side='right'))-1
        idx=max(0,min(len(segs)-1,idx))
        t=(s-cum[idx])/segs[idx] if segs[idx]>1e-9 else 0.
        out[k]=(1.-t)*points[idx]+t*points[idx+1]
    return out


def _bspline_to_bezier_spans(Q):
    """将均匀三次 B 样条控制点 ``Q``（形状 ``(M+3, 3)``）精确等价转换为 ``M`` 段三次贝塞尔曲线。

    Args:
        Q: 均匀三次 B 样条控制点数组。

    Returns:
        list[np.ndarray]: 长度为 ``M`` 的三次贝塞尔控制点数组列表（每段 4 个控制点）。
    """
    q0 = Q[:-3]
    q1 = Q[1:-2]
    q2 = Q[2:-1]
    q3 = Q[3:]
    inv6 = 1.0 / 6.0
    arr = np.stack((
        (q0 + 4.0 * q1 + q2) * inv6,
        (4.0 * q1 + 2.0 * q2) * inv6,
        (2.0 * q1 + 4.0 * q2) * inv6,
        (q1 + 4.0 * q2 + q3) * inv6,
    ), axis=1)
    return list(arr)


def _bspline_kinematic_ratios(spans, dt, max_vel, max_acc, max_jerk, *, check_only=False):
    r_v = r_a = r_j = 0.0
    inv_dt = 1.0 / dt
    v_lim = max_vel if check_only else None
    for c in spans:
        d1 = (3.0 * inv_dt) * np.diff(c, axis=0)
        d2 = (2.0 * inv_dt) * np.diff(d1, axis=0)
        d3 = inv_dt * np.diff(d2, axis=0)
        ra_c = float(np.sqrt(np.max(np.sum(d2 * d2, axis=1)))) / max_acc
        rj_c = float(math.sqrt(float(np.dot(d3[0], d3[0])))) / max_jerk
        if ra_c > r_a:
            r_a = ra_c
        if rj_c > r_j:
            r_j = rj_c
        if check_only and (r_a > 1.0 + 1e-6 or r_j > 1.0 + 1e-6):
            return 2.0, r_a, r_j
        rv_c = norm_bound(d1, limit=v_lim) / max_vel
        if rv_c > r_v:
            r_v = rv_c
        if check_only and r_v > 1.0 + 1e-6:
            return r_v, r_a, r_j
    return r_v, r_a, r_j


def _bspline_smoothness_matrices(M,w_jerk=4.0,w_acc=1.0):
    N=M+3
    D3=np.zeros((M,N),dtype=float)
    for i in range(M):
        D3[i,i]=1.; D3[i,i+1]=-3.; D3[i,i+2]=3.; D3[i,i+3]=-1.
    D2=np.zeros((M+1,N),dtype=float)
    for i in range(M+1):
        D2[i,i]=1.; D2[i,i+1]=-2.; D2[i,i+2]=1.
    H=w_jerk*(D3.T@D3)+w_acc*(D2.T@D2)
    free_idx=np.arange(3,M)
    fixed_idx=np.array([0,1,2,M,M+1,M+2],dtype=int)
    return H[np.ix_(free_idx,free_idx)],H[np.ix_(free_idx,fixed_idx)]


def _grid_sdf_field(grid,safe):
    if hasattr(grid,'sdf'):
        return grid.sdf()
    safe_u8=np.asarray(safe,dtype='uint8')
    has_safe=bool(safe_u8.any())
    has_obs=bool((safe_u8==0).any())
    if has_safe and has_obs:
        d_in=cv2.distanceTransform(safe_u8,cv2.DIST_L2,5).astype(np.float32)*np.float32(grid.res)
        d_out=cv2.distanceTransform(1-safe_u8,cv2.DIST_L2,5).astype(np.float32)*np.float32(grid.res)
        sdf=d_in-d_out
    elif has_safe:
        sdf=np.full(safe_u8.shape,10.0,dtype=np.float32)
    else:
        sdf=np.full(safe_u8.shape,-10.0,dtype=np.float32)
    gx,gy=np.gradient(sdf,float(grid.res))
    return sdf,gx.astype(np.float32),gy.astype(np.float32)


def _sample_sdf_and_grad(pt,grid,sdf,gx,gy):
    fx=(float(pt[0])-float(grid.lo[0]))/float(grid.res)-.5
    fy=(float(pt[1])-float(grid.lo[1]))/float(grid.res)-.5
    nx,ny=sdf.shape
    fx=max(0.,min(nx-1.-1e-6,fx))
    fy=max(0.,min(ny-1.-1e-6,fy))
    ix=int(fx); iy=int(fy)
    tx=fx-ix; ty=fy-iy
    ix1=min(nx-1,ix+1); iy1=min(ny-1,iy+1)
    w00=(1.-tx)*(1.-ty); w10=tx*(1.-ty); w01=(1.-tx)*ty; w11=tx*ty
    d=float(w00*sdf[ix,iy]+w10*sdf[ix1,iy]+w01*sdf[ix,iy1]+w11*sdf[ix1,iy1])
    g0=float(w00*gx[ix,iy]+w10*gx[ix1,iy]+w01*gx[ix,iy1]+w11*gx[ix1,iy1])
    g1=float(w00*gy[ix,iy]+w10*gy[ix1,iy]+w01*gy[ix,iy1]+w11*gy[ix1,iy1])
    return d,np.array([g0,g1],dtype=float)


def _solve_bspline_prefix(sub_points,v0,a0,is_handover,grid,safe,max_vel,max_acc,max_jerk,min_duration=0.0):
    """求解满足边界 C2 连续、凸包安全且动力学可行的均匀三次 B 样条轨迹前缀。

    通过带 SDF 梯度推离的迭代二次规划拟合参考折线，并在时间轴上二分搜索满足
    ``min_duration``（用于配合航向旋转同步）的最短可行节点步长 ``dt``。

    Args:
        sub_points: 候选折线航路点前缀，形状 ``(K, 3)``。
        v0: 起始速度（m/s）。
        a0: 起始加速度（m/s²）。
        is_handover: 是否为飞行中动态交接（决定首段前三控制点是否锁定）。
        grid: ``Grid`` 地图对象。
        safe: 安全掩码。
        max_vel: 最大速度约束（m/s）。
        max_acc: 最大加速度约束（m/s²）。
        max_jerk: 最大加加速度约束（m/s³）。
        min_duration: 期望的最小总轨迹时长（秒），用于保证航向角有足够时间转到位。

    Returns:
        tuple[float, np.ndarray, list[np.ndarray]] | None:
            ``(节点步长 dt, B样条控制点 Q, 等价贝塞尔段列表)``；无解返回 ``None``。
    """
    arc=float(np.sum(np.linalg.norm(np.diff(sub_points[:,:2],axis=0),axis=1)))
    if arc<1e-6: return None
    M=max(5,min(22,int(round(arc/.28))+2))
    N=M+3; n_f=M-3
    H_ff,H_fb=_bspline_smoothness_matrices(M)
    # Greville abscissae for interior Q_3..Q_{M-1} are u_k = (k - 1) / M in (0, 1).
    u_ref=np.linspace(0.,1.,M+1)
    poly_ref=_sample_polyline(sub_points,M+1)
    R_f=poly_ref[2:M-1,:2]  # indices k-1 for k=3..M-1 -> 2..M-2
    height=float(sub_points[0,2])
    p0=sub_points[0,:2]; pend=sub_points[-1,:2]
    sdf_bundle=[None]
    d_target=max(.14,2.5*float(grid.res))
    max_push_off=.45
    dt_lb=(float(min_duration)/M) if (min_duration and min_duration>0.) else 0.

    def _get_sdf():
        if sdf_bundle[0] is None:
            sdf_bundle[0]=_grid_sdf_field(grid,safe)
        return sdf_bundle[0]

    cpp = _cpp_backend()
    if cpp is not None:
        eng, job_epoch = _sil_cpp.get_thread_cancel_context()
        rc, dt_c, q_c = cpp.solve_bspline_prefix(
            sub_points, v0, a0, is_handover, safe,
            float(grid.res), float(grid.lo[0]), float(grid.lo[1]),
            max_vel, max_acc, max_jerk, min_duration=min_duration,
            sdf_bundle=None, engine=eng, job_epoch=job_epoch,
        )
        if rc == _sil_cpp.SIL_NEED_SDF:
            rc, dt_c, q_c = cpp.solve_bspline_prefix(
                sub_points, v0, a0, is_handover, safe,
                float(grid.res), float(grid.lo[0]), float(grid.lo[1]),
                max_vel, max_acc, max_jerk, min_duration=min_duration,
                sdf_bundle=_get_sdf(), engine=eng, job_epoch=job_epoch,
            )
        if rc == _sil_cpp.SIL_CANCELLED:
            from sil_core_loader import PlanCancelled
            raise PlanCancelled()
        if rc == _sil_cpp.SIL_OK and q_c is not None:
            return dt_c, q_c, _bspline_to_bezier_spans(q_c)
        return None

    def solve_for_dt(dt):
        if is_handover:
            q1=p0-(dt*dt/6.)*a0[:2]
            q0=p0-dt*v0[:2]+(dt*dt/3.)*a0[:2]
            q2=p0+dt*v0[:2]+(dt*dt/3.)*a0[:2]
            # Span 0's first 3 Bezier vertices depend ONLY on fixed (p0, v0, a0, dt).
            # By convexity, if that triangle hits an unsafe cell, no choice of free Q_f
            # can ever certify span 0 across the 8-iteration pull-in loop.
            b_fixed=np.array([p0,(4.*q1+2.*q2)/6.,(2.*q1+4.*q2)/6.],dtype=float)
            if not hull_free(b_fixed,grid,safe):
                return None,None
        else:
            q0=q1=q2=p0
        Q_b=np.array([q0,q1,q2,pend,pend,pend],dtype=float)
        base_rhs=-H_fb@Q_b
        w_r=np.full(n_f,.08,dtype=float)
        R_cur=R_f.copy()
        Q_full=np.empty((N,3),dtype=float)
        Q_full[:,2]=height
        Q_full[0,:2]=q0; Q_full[1,:2]=q1; Q_full[2,:2]=q2
        Q_full[M,:2]=pend; Q_full[M+1,:2]=pend; Q_full[M+2,:2]=pend
        for it in range(8):
            A=H_ff+np.diag(w_r)
            rhs=base_rhs+w_r[:,None]*R_cur
            try:
                Q_f=np.linalg.solve(A,rhs)
            except np.linalg.LinAlgError:
                return None,None
            Q_full[3:M,:2]=Q_f
            spans=_bspline_to_bezier_spans(Q_full)
            bad=[i for i,c in enumerate(spans) if not hull_free(c,grid,safe)]
            if not bad:
                return Q_full,spans
            touched=set()
            for i in bad:
                for idx in (i,i+1,i+2,i+3):
                    if 3<=idx<M:
                        touched.add(idx)
            if it==6:
                # Final fallback iteration: snap colliding controls hard back onto the certified polyline.
                R_cur=R_f.copy()
                for idx in touched:
                    w_r[idx-3]=1e6
            else:
                sdf,gx,gy=_get_sdf()
                for idx in touched:
                    fi=idx-3
                    q_pt=Q_full[idx,:2]
                    d_q,g_q=_sample_sdf_and_grad(q_pt,grid,sdf,gx,gy)
                    gn=float(np.linalg.norm(g_q))
                    if d_q<d_target and gn>1e-4:
                        g_hat=g_q/gn
                        step=min(.20,max(.05,(d_target-d_q)*.90))
                        base_pt=q_pt if d_q<.04 else R_cur[fi]
                        cand=base_pt+g_hat*step
                        off=cand-R_f[fi]
                        off_n=float(np.linalg.norm(off))
                        if off_n>max_push_off:
                            cand=R_f[fi]+off*(max_push_off/off_n)
                        c_cell=grid.cell(cand)
                        if grid.inside(c_cell) and safe[c_cell]:
                            d_cur,_=_sample_sdf_and_grad(R_cur[fi],grid,sdf,gx,gy)
                            d_cand,_=_sample_sdf_and_grad(cand,grid,sdf,gx,gy)
                            if d_cand>d_cur+1e-4:
                                R_cur[fi]=cand
                    w_r[fi]=min(2e4,max(2.5,w_r[fi]*4.5))
        return None,None

    if not is_handover:
        Q_full,spans=solve_for_dt(1.)
        if spans is None: return None
        r_v,r_a,r_j=_bspline_kinematic_ratios(spans,1.,max_vel,max_acc,max_jerk)
        dt=max(.08,r_v,math.sqrt(r_a),r_j**(1./3.),dt_lb)
        return dt,Q_full,spans

    dt_lo=max(.10,arc/(M*max_vel)*.60)
    dt_hi=min(1.6,max(dt_lo*5.,arc/(M*max(.08,.25*max_vel))+.35))
    if dt_lb>0.:
        dt_hi=min(2.0,max(dt_hi,dt_lb*1.15))
    dt_sync_lo = max(dt_lo, dt_lb) if dt_lb > 0. else dt_lo
    # FUEL-style time_lb sync: search [max(dt_lo, dt_lb), dt_hi] first with 8 log-spaced steps
    # + 2 bisection steps, falling back below dt_lb only when obstacles block larger dt.
    grid_sync = np.geomspace(dt_sync_lo, max(dt_sync_lo, dt_hi), 8) if dt_hi > dt_sync_lo + 1e-6 else np.array([dt_sync_lo])
    best_sync_idx = None
    best_sync_res = None
    for idx, dt_cand in enumerate(grid_sync):
        dt_val = float(dt_cand)
        Q_full, spans = solve_for_dt(dt_val)
        if spans is None:
            continue
        r_v, r_a, r_j = _bspline_kinematic_ratios(spans, dt_val, max_vel, max_acc, max_jerk, check_only=True)
        if r_v <= 1. + 1e-6 and r_a <= 1. + 1e-6 and r_j <= 1. + 1e-6:
            best_sync_idx = idx
            best_sync_res = (dt_val, Q_full, spans)
            break
    if best_sync_res is None:
        if dt_lb > dt_lo + 1e-6:
            for dt_cand in np.geomspace(dt_lo, dt_sync_lo, 5)[-2::-1]:
                dt_val = float(dt_cand)
                Q_full, spans = solve_for_dt(dt_val)
                if spans is None:
                    continue
                r_v, r_a, r_j = _bspline_kinematic_ratios(spans, dt_val, max_vel, max_acc, max_jerk, check_only=True)
                if r_v <= 1. + 1e-6 and r_a <= 1. + 1e-6 and r_j <= 1. + 1e-6:
                    return (dt_val, Q_full, spans)
        return None
    best_res = best_sync_res
    if best_sync_idx > 0:
        lo_dt = float(grid_sync[best_sync_idx - 1])
        hi_dt = best_res[0]
        if hi_dt - lo_dt > 1e-4:
            for _ in range(2):
                mid = 0.5 * (lo_dt + hi_dt)
                Q_full, spans = solve_for_dt(mid)
                if spans is not None:
                    r_v, r_a, r_j = _bspline_kinematic_ratios(spans, mid, max_vel, max_acc, max_jerk, check_only=True)
                    if r_v <= 1. + 1e-6 and r_a <= 1. + 1e-6 and r_j <= 1. + 1e-6:
                        best_res = (mid, Q_full, spans)
                        hi_dt = mid
                        continue
                lo_dt = mid
    return best_res


class SmoothTrajectory:
    """支持五次贝塞尔与均匀三次 B 样条的 C2 连续安全轨迹生成器与采样器。"""

    def __init__(self,points,grid,max_vel,max_acc,max_jerk=.8,*,start_vel=None,start_acc=None,trajectory_type='bezier',min_duration=0.0):
        """根据折线航路点构造通过凸包安全认证与动力学限幅的平滑轨迹。

        Args:
            points: 航路点序列，形状 ``(N, 3)``。
            grid: ``Grid`` 地图对象。
            max_vel: 最大速度约束（m/s）。
            max_acc: 最大加速度约束（m/s²）。
            max_jerk: 最大加加速度约束（m/s³）。
            start_vel: 可选的动态交接起始速度（m/s）；与 ``start_acc`` 同为 ``None`` 时按静止起停规划。
            start_acc: 可选的动态交接起始加速度（m/s²）。
            trajectory_type: 轨迹类型，``'bezier'`` 或 ``'bspline'``。
            min_duration: 最小轨迹时长提示（秒），目前用于 B 样条航向同步。

        Raises:
            ValueError: 当输入点非法、起始状态超限或无法找到安全凸包轨迹时抛出。
        """
        points=np.asarray(points,dtype=float);self.grid=grid
        self.points=points;self.pieces=[];self.duration=0.;self.join_speeds=[]
        self.trajectory_type='bspline' if trajectory_type=='bspline' else 'bezier'
        length=np.linalg.norm(np.diff(points,axis=0),axis=1)
        if self.trajectory_type=='bspline':
            is_handover=not (start_vel is None and start_acc is None)
            v0=np.zeros(3,dtype=float) if start_vel is None else np.asarray(start_vel,dtype=float).copy()
            a0=np.zeros(3,dtype=float) if start_acc is None else np.asarray(start_acc,dtype=float).copy()
            if v0.shape!=(3,) or a0.shape!=(3,) or not np.all(np.isfinite(v0)) or not np.all(np.isfinite(a0)):
                raise ValueError('Invalid handover start boundary')
            v0[2]=0.; a0[2]=0.
            if len(points)<2 or np.any(length<1e-6):
                raise ValueError('Invalid trajectory points')
            if is_handover and (np.linalg.norm(v0)>max_vel+1e-4 or np.linalg.norm(a0)>max_acc+1e-4):
                raise ValueError('Handover start boundary exceeds kinematic limits')
            safe=grid.safe()
            solved=None; end=None
            for cand_end in range(len(points)-1,0,-1):
                res=_solve_bspline_prefix(points[:cand_end+1],v0,a0,is_handover,grid,safe,max_vel,max_acc,max_jerk,min_duration=min_duration)
                if res is not None:
                    solved=res; end=cand_end; break
            if solved is None:
                raise ValueError('No safe C2 B-spline trajectory')
            dt,Q_full,spans=solved
            self.consumed=end
            self.bspline_control=Q_full
            self.bspline_dt=float(dt)
            for idx,c in enumerate(spans):
                self.pieces.append((idx*float(dt),float(dt),c))
            self.duration=float(len(spans)*dt)
            self.join_speeds=[float(np.linalg.norm((Q_full[i+2]-Q_full[i])[:2]/(2.*dt))) for i in range(1,len(spans))]
            self.end=points[end].copy()
            self.verify_c2(points[0],v0 if is_handover else np.zeros(3),a0 if is_handover else np.zeros(3))
            return
        times=np.maximum.reduce([
            np.full_like(length,.35),
            length/max_vel*1.5,
            np.sqrt(5.8*length/max_acc),
            (60.*length/max_jerk)**(1./3.),
        ])
        if start_vel is None and start_acc is None:
            safe=grid.safe()
            def _solve_stop_to_stop(ts):
                velocity=np.zeros_like(points)
                for i in range(1,len(points)-1):
                    a=points[i]-points[i-1];b=points[i+1]-points[i]
                    a/=np.linalg.norm(a);b/=np.linalg.norm(b);direction=a+b
                    cos_turn=float(np.clip(np.dot(a,b),-1.,1.))
                    if cos_turn>-.15 and np.linalg.norm(direction)>1e-6:
                        turn_scale=math.sqrt(max(0.,(1.+cos_turn)*.5))
                        # Keep Bezier handles inside each leg (2/5 * v * T <= 0.35 * L) to prevent control-point inversion/overshoot.
                        v_geom=.875*min(length[i-1]/ts[i-1],length[i]/ts[i])
                        speed=min(max_vel*.65*turn_scale,v_geom)
                        velocity[i]=direction/np.linalg.norm(direction)*speed
                for it in range(9):
                    controls=[];bad=[]
                    for i,T in enumerate(ts):
                        p,q=points[i:i+2];v,w=velocity[i:i+2]
                        c=np.array([p,p+v*T/5,p+2*v*T/5,q-2*w*T/5,q-w*T/5,q])
                        controls.append(c)
                        if not hull_free(c,grid,safe):bad.append(i)
                    if not bad:break
                    for i in bad:
                        velocity[i]*=.5;velocity[i+1]*=.5
                    if it==6:
                        for i in bad:velocity[i]=0.;velocity[i+1]=0.
                else:raise ValueError('No safe Bezier control hull')
                # End the current continuous part at a corner that requires stopping.
                end=len(points)-1
                for i in range(1,end):
                    if np.linalg.norm(velocity[i])<max_vel*.04:end=i;break
                controls=controls[:end];ts_e=ts[:end]
                scales=[]
                for c,T in zip(controls,ts_e):
                    d1=5*np.diff(c,axis=0)/T;d2=4*np.diff(d1,axis=0)/T;d3=3*np.diff(d2,axis=0)/T
                    scales.append(max(1.,norm_bound(d1)/max_vel,
                                      math.sqrt(norm_bound(d2)/max_acc),
                                      (norm_bound(d3)/max_jerk)**(1/3)))
                return controls,velocity,end,scales

            controls,velocity,end,scales=_solve_stop_to_stop(times)
            if end>=2 and max(scales)>1.15*min(scales):
                ts_rebal=times.copy()
                ts_rebal[:end]=ts_rebal[:end]*np.asarray(scales,dtype=float)
                try:
                    controls,velocity,end,scales=_solve_stop_to_stop(ts_rebal)
                    times=ts_rebal
                except ValueError:
                    pass
            self.consumed=end
            scale=max(1.,max(scales))
            for c,T in zip(controls,times[:end]*scale):
                self.pieces.append((self.duration,float(T),c))
                self.duration+=float(T)
            self.join_speeds=[float(np.linalg.norm(v)/scale) for v in velocity[1:end]]
            self.end=points[end].copy()
            return

        v0=np.zeros(3,dtype=float) if start_vel is None else np.asarray(start_vel,dtype=float).copy()
        a0=np.zeros(3,dtype=float) if start_acc is None else np.asarray(start_acc,dtype=float).copy()
        if v0.shape!=(3,) or a0.shape!=(3,) or not np.all(np.isfinite(v0)) or not np.all(np.isfinite(a0)):
            raise ValueError('Invalid handover start boundary')
        v0[2]=0.; a0[2]=0.
        if len(points)<2 or np.any(length<1e-6):
            raise ValueError('Invalid trajectory points')
        if np.linalg.norm(v0)>max_vel+1e-4 or np.linalg.norm(a0)>max_acc+1e-4:
            raise ValueError('Handover start boundary exceeds kinematic limits')
        safe=grid.safe()
        def _solve_handover_tail(ts,v1_scale=1.):
            velocity=np.zeros_like(points)
            for i in range(1,len(points)-1):
                a=points[i]-points[i-1];b=points[i+1]-points[i]
                a/=np.linalg.norm(a);b/=np.linalg.norm(b);direction=a+b
                cos_turn=float(np.clip(np.dot(a,b),-1.,1.))
                if cos_turn>-.15 and np.linalg.norm(direction)>1e-6:
                    turn_scale=math.sqrt(max(0.,(1.+cos_turn)*.5))
                    if i==1:
                        # Piece 0 begins with live velocity v0 (not from rest), so do not throttle
                        # node 1 by a rest-to-rest duration estimate on a short transition leg.
                        v_geom=.875*(length[1]/ts[1])
                        speed=min(max_vel*.80*turn_scale,v_geom)*v1_scale
                    else:
                        v_geom=.875*min(length[i-1]/ts[i-1],length[i]/ts[i])
                        speed=min(max_vel*.65*turn_scale,v_geom)
                    velocity[i]=direction/np.linalg.norm(direction)*speed
            tail_limit=len(points)-1
            tail_controls=[]
            if tail_limit>=2:
                for _ in range(9):
                    tail_controls=[]; bad=[]
                    for i in range(1,tail_limit):
                        T=ts[i]; p,q=points[i:i+2]; v,w=velocity[i:i+2]
                        c=np.array([p,p+v*T/5,p+2*v*T/5,q-2*w*T/5,q-w*T/5,q])
                        tail_controls.append((i,c))
                        if not hull_free(c,grid,safe): bad.append(i)
                    if not bad: break
                    for i in bad:
                        velocity[i]*=.5
                        if i+1<len(velocity)-1: velocity[i+1]*=.5
                    if _==6:
                        for i in bad:
                            velocity[i]=0.
                            if i+1<len(velocity)-1: velocity[i+1]=0.
                else:
                    tail_limit=max(1,bad[0]); tail_controls=[]
                    if tail_limit>=2:
                        velocity[tail_limit]=0.
                        for i in range(1,tail_limit):
                            T=ts[i]; p,q=points[i:i+2]; v,w=velocity[i:i+2]
                            c=np.array([p,p+v*T/5,p+2*v*T/5,q-2*w*T/5,q-w*T/5,q])
                            if not hull_free(c,grid,safe):
                                tail_limit=1; tail_controls=[]; break
                            tail_controls.append((i,c))
            end=tail_limit
            for i in range(1,tail_limit):
                if np.linalg.norm(velocity[i])<max_vel*.04: end=i; break
            if end>1:
                tc=[c for idx,c in tail_controls if idx<end]
                tt=ts[1:end]
                tail_scales=[]
                for c,T in zip(tc,tt):
                    d1=5*np.diff(c,axis=0)/T; d2=4*np.diff(d1,axis=0)/T; d3=3*np.diff(d2,axis=0)/T
                    tail_scales.append(max(1.,norm_bound(d1)/max_vel,
                                           math.sqrt(norm_bound(d2)/max_acc),
                                           (norm_bound(d3)/max_jerk)**(1/3)))
                return tc,tt,velocity,end,tail_scales
            return [],np.array([]),velocity,1,[]

        best_sol=None; best_key=None
        if len(points)>=3:
            for v1_scale in (1.,.65,.40):
                tail_controls,tail_times,velocity,end,tail_scales=_solve_handover_tail(times,v1_scale)
                if end>=3 and tail_scales and max(tail_scales)>1.15*min(tail_scales):
                    ts_rebal=times.copy()
                    ts_rebal[1:end]=ts_rebal[1:end]*np.asarray(tail_scales,dtype=float)
                    tc2,tt2,vel2,end2,ts2=_solve_handover_tail(ts_rebal,v1_scale)
                    if end2>=end:
                        tail_controls,tail_times,velocity,end,tail_scales=tc2,tt2,vel2,end2,ts2
                if end>1:
                    scale_rest=max(1.,max(tail_scales))
                    tail_times_final=[float(T*scale_rest) for T in tail_times]
                    w1_tail=velocity[1]/scale_rest
                    tail_join_speeds=[float(np.linalg.norm(v)/scale_rest) for v in velocity[1:end]]
                else:
                    tail_controls=[]; tail_times_final=[]; w1_tail=np.zeros(3,dtype=float); tail_join_speeds=[]
                T0,c0=_solve_handover_piece0(points[0],v0,a0,points[1],w1_tail,grid,safe,max_vel,max_acc,max_jerk)
                if c0 is None: continue
                d1_0=5.*np.diff(c0,axis=0)/T0
                min_v0=min(float(np.linalg.norm(evaluate(d1_0,u)[:2])) for u in np.linspace(0.,1.,13))
                cand_key=(end>1,min_v0,-(float(T0)+sum(tail_times_final)))
                if best_key is None or cand_key>best_key:
                    best_key=cand_key
                    best_sol=(end,T0,c0,tail_controls,tail_times_final,tail_join_speeds)
                if (end>1 and min_v0>=.75*min(float(np.linalg.norm(v0[:2])),float(np.linalg.norm(w1_tail[:2])))) or end==1:
                    break
        if best_sol is None:
            T0,c0=_solve_handover_piece0(points[0],v0,a0,points[1],np.zeros(3,dtype=float),grid,safe,max_vel,max_acc,max_jerk)
            if c0 is None:
                raise ValueError('No safe C2 handover trajectory')
            end=1; tail_controls=[]; tail_times_final=[]; tail_join_speeds=[]
        else:
            end,T0,c0,tail_controls,tail_times_final,tail_join_speeds=best_sol
        self.consumed=end
        self.pieces.append((0.0,float(T0),c0))
        self.duration=float(T0)
        for c,T in zip(tail_controls,tail_times_final):
            self.pieces.append((self.duration,T,c))
            self.duration+=T
        self.join_speeds=tail_join_speeds
        self.end=points[end].copy()
        self.verify_c2(points[0],v0,a0)

    def verify_c2(self,p0=None,v0=None,a0=None,tol=1e-5):
        """校验轨迹起点边界以及所有相邻段连接处的位置、速度、加速度 C2 连续性。

        Args:
            p0: 期望起点位置（可选）。
            v0: 期望起点速度（可选）。
            a0: 期望起点加速度（可选）。
            tol: 允许的最大数值误差容限。

        Returns:
            tuple[float, float, float]: ``(最大位置跳变, 最大速度跳变, 最大加速度跳变)``。

        Raises:
            ValueError: 任一跳变超过 ``tol`` 时抛出。
        """
        def derivs(c,T,u):
            deg=len(c)-1
            d1=deg*np.diff(c,axis=0)/T; d2=(deg-1)*np.diff(d1,axis=0)/T
            return evaluate(c,u),evaluate(d1,u),evaluate(d2,u)
        max_dp=max_dv=max_da=0.
        _,T0,c0=self.pieces[0]
        sp,sv,sa=derivs(c0,T0,0.)
        if p0 is not None: max_dp=max(max_dp,float(np.linalg.norm(sp-p0)))
        if v0 is not None: max_dv=max(max_dv,float(np.linalg.norm(sv-v0)))
        if a0 is not None: max_da=max(max_da,float(np.linalg.norm(sa-a0)))
        for idx in range(len(self.pieces)-1):
            _,Ta,ca=self.pieces[idx]; _,Tb,cb=self.pieces[idx+1]
            pa,va,aa=derivs(ca,Ta,1.); pb,vb,ab=derivs(cb,Tb,0.)
            max_dp=max(max_dp,float(np.linalg.norm(pa-pb)))
            max_dv=max(max_dv,float(np.linalg.norm(va-vb)))
            max_da=max(max_da,float(np.linalg.norm(aa-ab)))
        if max_dp>tol or max_dv>tol or max_da>tol:
            raise ValueError(f'C2 continuity violated: dp={max_dp}, dv={max_dv}, da={max_da}')
        return max_dp,max_dv,max_da

    def sample(self,t):
        """在时间 ``t`` 处采样轨迹的位置、速度与加速度参考量。

        Args:
            t: 相对于轨迹起点的耗时（秒）。

        Returns:
            tuple[np.ndarray, np.ndarray, np.ndarray]: ``(位置, 速度, 加速度)`` 三维向量。
        """
        for start,T,c in self.pieces:
            if t<=start+T:break
        u=float(np.clip((t-start)/T,0,1))
        deg=len(c)-1
        d1=deg*np.diff(c,axis=0)/T;d2=(deg-1)*np.diff(d1,axis=0)/T
        return evaluate(c,u),evaluate(d1,u),evaluate(d2,u)

    def sample_positions(self, times):
        """Vectorized batch position evaluation for an array of timestamps ``times``."""
        ts = np.asarray(times, dtype=float)
        if ts.size == 0:
            return np.empty((0, 3), dtype=float)
        n_pieces = len(self.pieces)
        if n_pieces == 0:
            return np.zeros((ts.size, 3), dtype=float)
        ends = np.array([s + T for s, T, _ in self.pieces], dtype=float)
        starts = np.array([s for s, _, _ in self.pieces], dtype=float)
        durs = np.array([T for _, T, _ in self.pieces], dtype=float)
        idx = np.searchsorted(ends, ts, side='left')
        idx = np.clip(idx, 0, n_pieces - 1)
        u = np.clip((ts - starts[idx]) / np.maximum(durs[idx], 1e-12), 0.0, 1.0)
        deg = len(self.pieces[0][2]) - 1
        ctrls = np.array([c for _, _, c in self.pieces], dtype=float)[idx]  # (K, deg+1, 3)
        om = 1.0 - u
        if deg == 3:
            b0 = (om * om * om)[:, None]
            b1 = (3.0 * om * om * u)[:, None]
            b2 = (3.0 * om * u * u)[:, None]
            b3 = (u * u * u)[:, None]
            return b0 * ctrls[:, 0] + b1 * ctrls[:, 1] + b2 * ctrls[:, 2] + b3 * ctrls[:, 3]
        if deg == 5:
            om2 = om * om
            u2 = u * u
            b0 = (om2 * om2 * om)[:, None]
            b1 = (5.0 * om2 * om2 * u)[:, None]
            b2 = (10.0 * om2 * om * u2)[:, None]
            b3 = (10.0 * om2 * u2 * u)[:, None]
            b4 = (5.0 * om * u2 * u2)[:, None]
            b5 = (u2 * u2 * u)[:, None]
            return (
                b0 * ctrls[:, 0] + b1 * ctrls[:, 1] + b2 * ctrls[:, 2]
                + b3 * ctrls[:, 3] + b4 * ctrls[:, 4] + b5 * ctrls[:, 5]
            )
        return np.array([self.sample(float(t))[0] for t in ts], dtype=float)

    def remaining_safe(self,t,safe=None):
        """检查从当前时刻 ``t`` 起尚未飞过的剩余轨迹段是否依然满足凸包安全认证。

        Args:
            t: 当前轨迹耗时（秒）。
            safe: 可选的安全掩码；为 ``None`` 时使用 ``self.grid.safe()``。

        Returns:
            bool: 剩余轨迹全部安全返回 ``True``，发现新障碍入侵时返回 ``False``。
        """
        safe=self.grid.safe() if safe is None else safe
        for start,T,c in self.pieces:
            if start+T<t:continue
            # Subdivide at current time so observations behind the aircraft do
            # not invalidate an already flown portion of the curve.
            u=float(np.clip((t-start)/T,0,1));right=[c[-1]];work=c.copy()
            while len(work)>1:
                work=(1-u)*work[:-1]+u*work[1:];right.append(work[-1])
            if not hull_free(np.array(right[::-1]),self.grid,safe):return False
        return True

    def preview(self):
        """生成用于前端画布渲染的离散轨迹预览点列表。

        Returns:
            list[list[float]]: 均匀采样得到的三维坐标列表。
        """
        return [self.sample(t)[0].tolist() for t in np.linspace(0,self.duration,max(3,int(self.duration*3)))]
