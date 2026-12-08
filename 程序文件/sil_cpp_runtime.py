"""Auto-built, SHA256-cached C++17 planner kernel runtime (ctypes, GIL-free).

Mirrors 3.实飞测试/程序文件/search_map_runtime.py:
- Compiles 程序文件/cpp/sil_planner_engine.cpp into <pkg_root>/.sil_cpp_runtime/<sha256[:20]>/
  with zero external dependencies beyond g++ (C++17).
- Automatically releases Python GIL on every ctypes call.
- Provides SilCppEngine wrapper with lock-free std::atomic<uint64_t> cooperative cancellation.
- Gracefully degrades to None when disabled (SIL_CPP_DISABLE=1) or compiler unavailable.
"""
from __future__ import annotations

import ctypes
import hashlib
import json
import math
import os
from pathlib import Path
import platform
import shutil
import subprocess
import sys
import threading
import time
import numpy as np

SIL_ABI_VERSION = 1

SIL_OK = 0
SIL_NO_SOLUTION = 1
SIL_CANCELLED = 2
SIL_NEED_SDF = 3
SIL_INVALID_ARG = -1
SIL_BUFFER_TOO_SMALL = -2

_HERE = Path(__file__).resolve().parent
_PKG_ROOT = _HERE.parent
_CPP_DIR = _HERE / 'cpp'
_CACHE_DIR = _PKG_ROOT / '.sil_cpp_runtime'


class SilGridView(ctypes.Structure):
    _fields_ = [
        ('nx', ctypes.c_int32),
        ('ny', ctypes.c_int32),
        ('res', ctypes.c_double),
        ('lo_x', ctypes.c_double),
        ('lo_y', ctypes.c_double),
        ('safe', ctypes.POINTER(ctypes.c_uint8)),
        ('esdf_obs', ctypes.POINTER(ctypes.c_float)),
    ]


class SilViewpointParams(ctypes.Structure):
    _fields_ = [
        ('view_range_m', ctypes.c_double),
        ('hfov_rad', ctypes.c_double),
        ('d_min', ctypes.c_double),
        ('d_max', ctypes.c_double),
        ('d_pref', ctypes.c_double),
        ('d_vp_safe', ctypes.c_double),
        ('d_bnd_safe', ctypes.c_double),
        ('min_travel', ctypes.c_double),
        ('min_view_gain', ctypes.c_double),
        ('is_floor', ctypes.c_int32),
    ]


class SilViewpointCand(ctypes.Structure):
    _fields_ = [
        ('cell_x', ctypes.c_int32),
        ('cell_y', ctypes.c_int32),
        ('px', ctypes.c_double),
        ('py', ctypes.c_double),
        ('best_yaw', ctypes.c_double),
        ('gain', ctypes.c_double),
        ('fov_cnt', ctypes.c_int32),
        ('obs_clr', ctypes.c_double),
        ('bound_clr', ctypes.c_double),
        ('standoff_m', ctypes.c_double),
        ('dist_eu', ctypes.c_double),
        ('revisit', ctypes.c_double),
    ]


class SilBsplineParams(ctypes.Structure):
    _fields_ = [
        ('max_vel', ctypes.c_double),
        ('max_acc', ctypes.c_double),
        ('max_jerk', ctypes.c_double),
        ('min_duration', ctypes.c_double),
        ('is_handover', ctypes.c_int32),
        ('v0', ctypes.c_double * 3),
        ('a0', ctypes.c_double * 3),
    ]


def _sha256_file(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _lib_filename() -> str:
    if sys.platform.startswith('win'):
        return 'libsil_planner.dll'
    if sys.platform == 'darwin':
        return 'libsil_planner.dylib'
    return 'libsil_planner.so'


def _find_compiler() -> tuple[str | None, str]:
    override = os.environ.get('SIL_CPP_COMPILER')
    candidates = [override] if override else ['g++', 'clang++']
    for cand in candidates:
        if not cand:
            continue
        exe = shutil.which(cand)
        if not exe:
            continue
        try:
            proc = subprocess.run(
                [exe, '--version'], capture_output=True, text=True, timeout=5, check=True,
            )
            first_line = (proc.stdout or proc.stderr or '').splitlines()[0].strip()
            return exe, first_line
        except Exception:
            continue
    return None, ''


def _source_hashes() -> dict[str, str]:
    if not _CPP_DIR.is_dir():
        return {}
    files = {}
    for p in sorted(_CPP_DIR.iterdir()):
        if p.is_file() and p.suffix in ('.h', '.hpp', '.cpp'):
            files[p.name] = _sha256_file(p)
    files['sil_cpp_runtime.py'] = _sha256_file(Path(__file__))
    return files


def compute_fingerprint(compiler_version: str) -> tuple[str, dict[str, str]]:
    hashes = _source_hashes()
    meta = {
        'abi': SIL_ABI_VERSION,
        'files': hashes,
        'compiler': compiler_version,
        'platform': sys.platform,
        'machine': platform.machine(),
        'bits': ctypes.sizeof(ctypes.c_void_p) * 8,
    }
    fp = hashlib.sha256(json.dumps(meta, sort_keys=True).encode('utf-8')).hexdigest()
    return fp, hashes


def ensure_built(*, allow_compile: bool = True) -> Path | None:
    """Return path to verified compiled shared library, compiling into .sil_cpp_runtime if needed."""
    if os.environ.get('SIL_CPP_DISABLE', '0').strip().lower() in ('1', 'true', 'yes'):
        return None
    src_cpp = _CPP_DIR / 'sil_planner_engine.cpp'
    if not src_cpp.is_file():
        return None

    compiler, comp_ver = _find_compiler()
    fp, hashes = compute_fingerprint(comp_ver)
    active_json = _CACHE_DIR / 'active.json'

    if active_json.is_file():
        try:
            rec = json.loads(active_json.read_text(encoding='utf-8'))
            lib_path = (_CACHE_DIR / rec['library']).resolve()
            if (
                _CACHE_DIR.resolve() in lib_path.parents
                and lib_path.is_file()
                and rec.get('abi') == SIL_ABI_VERSION
                and rec.get('source_sha256') == hashes
                and _sha256_file(lib_path) == rec.get('library_sha256')
                and (not comp_ver or rec.get('fingerprint') == fp)
            ):
                return lib_path
        except Exception:
            pass

    if not allow_compile or not compiler:
        return None

    job_dir = _CACHE_DIR / fp[:20]
    job_dir.mkdir(parents=True, exist_ok=True)
    out_lib = job_dir / _lib_filename()
    tmp_lib = job_dir / (_lib_filename() + f'.tmp.{os.getpid()}')

    cmd = [
        compiler,
        '-O3',
        '-std=c++17',
        '-fno-fast-math',
        '-shared',
        '-I', str(_CPP_DIR),
        str(src_cpp),
        '-o', str(tmp_lib),
    ]
    if sys.platform.startswith('win'):
        cmd.extend(['-static-libgcc', '-static-libstdc++'])
    else:
        cmd.extend(['-fPIC', '-fvisibility=hidden', '-lm'])

    try:
        subprocess.run(cmd, capture_output=True, text=True, timeout=60, check=True)
        os.replace(tmp_lib, out_lib)
    except Exception:
        try:
            if tmp_lib.exists():
                tmp_lib.unlink()
        except OSError:
            pass
        return None

    record = {
        'schema': 1,
        'abi': SIL_ABI_VERSION,
        'fingerprint': fp,
        'compiler': comp_ver,
        'source_sha256': hashes,
        'library': out_lib.relative_to(_CACHE_DIR).as_posix(),
        'library_sha256': _sha256_file(out_lib),
        'built_wall': time.time(),
    }
    tmp_meta = _CACHE_DIR / f'active.json.tmp.{os.getpid()}'
    tmp_meta.write_text(json.dumps(record, indent=2), encoding='utf-8')
    tmp_meta.replace(active_json)
    return out_lib


def _bind_library(lib: ctypes.CDLL) -> ctypes.CDLL:
    c_i32 = ctypes.c_int32
    c_u32 = ctypes.c_uint32
    c_u64 = ctypes.c_uint64
    c_dbl = ctypes.c_double
    c_vp = ctypes.c_void_p

    lib.sil_abi_version.argtypes = []
    lib.sil_abi_version.restype = c_u32

    lib.sil_engine_create.argtypes = []
    lib.sil_engine_create.restype = c_vp

    lib.sil_engine_destroy.argtypes = [c_vp]
    lib.sil_engine_destroy.restype = None

    lib.sil_engine_set_active_epoch.argtypes = [c_vp, c_u64]
    lib.sil_engine_set_active_epoch.restype = None

    lib.sil_engine_get_active_epoch.argtypes = [c_vp]
    lib.sil_engine_get_active_epoch.restype = c_u64

    lib.sil_shortest_safe_paths.argtypes = [
        c_vp, c_u64,
        ctypes.POINTER(SilGridView),
        c_i32, c_i32,
        ctypes.POINTER(c_i32), c_i32,
        ctypes.POINTER(c_dbl),
        ctypes.POINTER(c_i32),
    ]
    lib.sil_shortest_safe_paths.restype = c_i32

    lib.sil_shortest_safe_astar.argtypes = [
        c_vp, c_u64,
        ctypes.POINTER(SilGridView),
        c_i32, c_i32, c_i32, c_i32,
        ctypes.POINTER(c_dbl),
    ]
    lib.sil_shortest_safe_astar.restype = c_i32

    lib.sil_clearance_astar.argtypes = [
        c_vp, c_u64,
        ctypes.POINTER(SilGridView),
        c_i32, c_i32, c_i32, c_i32,
        c_dbl, c_dbl,
        ctypes.POINTER(c_i32), c_i32, ctypes.POINTER(c_i32),
    ]
    lib.sil_clearance_astar.restype = c_i32

    lib.sil_batch_los_visible.argtypes = [
        c_vp, c_u64,
        ctypes.POINTER(ctypes.c_int8), c_i32, c_i32,
        c_dbl, c_dbl, c_dbl,
        ctypes.POINTER(c_dbl), c_i32,
        ctypes.POINTER(c_dbl), c_i32,
        c_dbl,
        ctypes.POINTER(ctypes.c_uint8),
    ]
    lib.sil_batch_los_visible.restype = c_i32

    lib.sil_sample_cluster_viewpoints.argtypes = [
        c_vp, c_u64,
        ctypes.POINTER(SilGridView),
        ctypes.POINTER(ctypes.c_int8),
        ctypes.POINTER(ctypes.c_uint8),
        ctypes.POINTER(ctypes.c_int16),
        ctypes.POINTER(c_dbl),
        ctypes.POINTER(c_dbl),
        ctypes.POINTER(c_dbl),
        ctypes.POINTER(c_i32),
        ctypes.POINTER(c_dbl),
        c_i32, c_i32,
        ctypes.POINTER(c_dbl),
        ctypes.POINTER(ctypes.c_int64),
        ctypes.POINTER(c_i32),
        c_i32,
        ctypes.POINTER(ctypes.c_int64),
        c_i32,
        ctypes.POINTER(SilViewpointParams),
        ctypes.POINTER(SilViewpointCand),
        c_i32,
        ctypes.POINTER(c_i32),
    ]
    lib.sil_sample_cluster_viewpoints.restype = c_i32

    lib.sil_solve_held_karp_atsp.argtypes = [
        c_vp, c_u64,
        c_i32,
        ctypes.POINTER(c_dbl),
        ctypes.POINTER(c_dbl),
        ctypes.POINTER(c_dbl),
        ctypes.POINTER(c_i32),
        ctypes.POINTER(c_dbl),
    ]
    lib.sil_solve_held_karp_atsp.restype = c_i32

    lib.sil_hull_free.argtypes = [
        ctypes.POINTER(c_dbl), c_i32, c_i32,
        ctypes.POINTER(SilGridView),
    ]
    lib.sil_hull_free.restype = c_i32

    lib.sil_bezier_norm_bound.argtypes = [
        ctypes.POINTER(c_dbl), c_i32, c_dbl,
    ]
    lib.sil_bezier_norm_bound.restype = c_dbl

    lib.sil_solve_bspline_prefix.argtypes = [
        c_vp, c_u64,
        ctypes.POINTER(SilGridView),
        ctypes.POINTER(ctypes.c_float),
        ctypes.POINTER(ctypes.c_float),
        ctypes.POINTER(ctypes.c_float),
        ctypes.POINTER(c_dbl), c_i32,
        ctypes.POINTER(SilBsplineParams),
        ctypes.POINTER(c_dbl),
        ctypes.POINTER(c_dbl), c_i32, ctypes.POINTER(c_i32),
    ]
    lib.sil_solve_bspline_prefix.restype = c_i32
    return lib


def _make_grid_view(safe_u8: np.ndarray, res: float, lo_x: float, lo_y: float,
                    esdf_f32: np.ndarray | None = None) -> SilGridView:
    esdf_ptr = (
        esdf_f32.ctypes.data_as(ctypes.POINTER(ctypes.c_float))
        if esdf_f32 is not None
        else ctypes.POINTER(ctypes.c_float)()
    )
    return SilGridView(
        nx=int(safe_u8.shape[0]),
        ny=int(safe_u8.shape[1]),
        res=float(res),
        lo_x=float(lo_x),
        lo_y=float(lo_y),
        safe=safe_u8.ctypes.data_as(ctypes.POINTER(ctypes.c_uint8)),
        esdf_obs=esdf_ptr,
    )


def _as_u8_safe(safe: np.ndarray) -> np.ndarray:
    if safe.dtype == np.uint8 and safe.flags['C_CONTIGUOUS']:
        return safe
    if safe.dtype == np.bool_ and safe.flags['C_CONTIGUOUS']:
        return safe.view(np.uint8)
    return np.ascontiguousarray(safe, dtype=np.uint8)


class SilCppBackend:
    """Thread-safe wrapper around loaded libsil_planner shared library."""

    def __init__(self, lib_path: Path):
        self.lib_path = Path(lib_path)
        self._dll_dir_handles = []
        if sys.platform.startswith('win') and hasattr(os, 'add_dll_directory'):
            compiler, _ = _find_compiler()
            if compiler:
                try:
                    self._dll_dir_handles.append(os.add_dll_directory(str(Path(compiler).parent)))
                except OSError:
                    pass
        raw = ctypes.CDLL(str(self.lib_path))
        self.lib = _bind_library(raw)
        abi = int(self.lib.sil_abi_version())
        if abi != SIL_ABI_VERSION:
            raise RuntimeError(f'sil_planner ABI mismatch: got {abi}, expected {SIL_ABI_VERSION}')
        self._tls = threading.local()

    def create_engine(self) -> 'SilCppEngine':
        return SilCppEngine(self)

    def _thread_engine_ptr(self) -> int:
        eng = getattr(self._tls, 'engine', None)
        if eng is None:
            eng = self.create_engine()
            self._tls.engine = eng
        return eng.ptr

    def self_test(self) -> bool:
        """Fast smoke check verifying graph search and SAT hull_free."""
        safe = np.ones((8, 8), dtype=np.uint8)
        safe[3, 1:7] = 0
        dist = self.shortest_safe_astar(safe, 0.05, 0.0, 0.0, (1, 4), (6, 4))
        if dist is None or dist <= 0.25:
            return False
        pts = np.array([[0.05, 0.05], [0.10, 0.10]], dtype=np.float64)
        if not self.hull_free(pts, safe, 0.05, 0.0, 0.0):
            return False
        pts_hit = np.array([[0.10, 0.20], [0.25, 0.20]], dtype=np.float64)
        if self.hull_free(pts_hit, safe, 0.05, 0.0, 0.0):
            return False
        return True

    def shortest_safe_paths(self, safe, res, lo_x, lo_y, start_cell, goal_cells,
                            *, return_prev=False, engine=None, job_epoch=0):
        safe_u8 = _as_u8_safe(safe)
        gv = _make_grid_view(safe_u8, res, lo_x, lo_y)
        n_g = len(goal_cells)
        goals_arr = np.ascontiguousarray(goal_cells, dtype=np.int32).reshape(-1)
        out_dists = np.empty(n_g, dtype=np.float64)
        out_prev = np.empty(safe_u8.size, dtype=np.int32) if return_prev else None
        eng_ptr = engine.ptr if engine is not None else self._thread_engine_ptr()
        rc = self.lib.sil_shortest_safe_paths(
            eng_ptr, ctypes.c_uint64(int(job_epoch)),
            ctypes.byref(gv),
            int(start_cell[0]), int(start_cell[1]),
            goals_arr.ctypes.data_as(ctypes.POINTER(ctypes.c_int32)) if n_g else None,
            int(n_g),
            out_dists.ctypes.data_as(ctypes.POINTER(ctypes.c_double)) if n_g else None,
            out_prev.ctypes.data_as(ctypes.POINTER(ctypes.c_int32)) if return_prev else None,
        )
        if rc == SIL_CANCELLED:
            return SIL_CANCELLED, None, None
        if rc != SIL_OK:
            raise RuntimeError(f'sil_shortest_safe_paths failed: rc={rc}')
        return SIL_OK, out_dists, out_prev

    def shortest_safe_astar(self, safe, res, lo_x, lo_y, start_cell, goal_cell,
                            *, engine=None, job_epoch=0):
        safe_u8 = _as_u8_safe(safe)
        gv = _make_grid_view(safe_u8, res, lo_x, lo_y)
        out_d = ctypes.c_double(0.0)
        eng_ptr = engine.ptr if engine is not None else self._thread_engine_ptr()
        rc = self.lib.sil_shortest_safe_astar(
            eng_ptr, ctypes.c_uint64(int(job_epoch)),
            ctypes.byref(gv),
            int(start_cell[0]), int(start_cell[1]),
            int(goal_cell[0]), int(goal_cell[1]),
            ctypes.byref(out_d),
        )
        if rc == SIL_CANCELLED:
            return SIL_CANCELLED
        if rc == SIL_NO_SOLUTION:
            return None
        if rc != SIL_OK:
            raise RuntimeError(f'sil_shortest_safe_astar failed: rc={rc}')
        return float(out_d.value)

    def clearance_astar(self, safe, esdf_obs, res, lo_x, lo_y, start_cell, goal_cell,
                        margin_m, penalty_weight=0.22, *, engine=None, job_epoch=0):
        safe_u8 = _as_u8_safe(safe)
        esdf_f32 = np.ascontiguousarray(esdf_obs, dtype=np.float32)
        gv = _make_grid_view(safe_u8, res, lo_x, lo_y, esdf_f32)
        cap = max(256, int(safe_u8.shape[0] + safe_u8.shape[1]) * 4)
        buf = np.empty((cap, 2), dtype=np.int32)
        out_len = ctypes.c_int32(0)
        eng_ptr = engine.ptr if engine is not None else self._thread_engine_ptr()
        rc = self.lib.sil_clearance_astar(
            eng_ptr, ctypes.c_uint64(int(job_epoch)),
            ctypes.byref(gv),
            int(start_cell[0]), int(start_cell[1]),
            int(goal_cell[0]), int(goal_cell[1]),
            float(margin_m), float(penalty_weight),
            buf.ctypes.data_as(ctypes.POINTER(ctypes.c_int32)),
            int(cap),
            ctypes.byref(out_len),
        )
        if rc == SIL_BUFFER_TOO_SMALL:
            cap = int(out_len.value) + 16
            buf = np.empty((cap, 2), dtype=np.int32)
            rc = self.lib.sil_clearance_astar(
                eng_ptr, ctypes.c_uint64(int(job_epoch)),
                ctypes.byref(gv),
                int(start_cell[0]), int(start_cell[1]),
                int(goal_cell[0]), int(goal_cell[1]),
                float(margin_m), float(penalty_weight),
                buf.ctypes.data_as(ctypes.POINTER(ctypes.c_int32)),
                int(cap),
                ctypes.byref(out_len),
            )
        if rc == SIL_CANCELLED:
            return SIL_CANCELLED
        if rc == SIL_NO_SOLUTION:
            return None
        if rc != SIL_OK:
            raise RuntimeError(f'sil_clearance_astar failed: rc={rc}')
        return buf[:int(out_len.value)].copy()

    def batch_los_visible(self, occ_grid, res, lo_x, lo_y, vp_xy, target_xy, view_range_m,
                          *, engine=None, job_epoch=0):
        occ_i8 = np.ascontiguousarray(occ_grid, dtype=np.int8)
        vp = np.ascontiguousarray(vp_xy, dtype=np.float64).reshape(-1, 2)
        tg = np.ascontiguousarray(target_xy, dtype=np.float64).reshape(-1, 2)
        n_vp, n_tg = int(vp.shape[0]), int(tg.shape[0])
        if n_vp == 0 or n_tg == 0:
            return np.zeros((n_vp, n_tg), dtype=bool)
        out_u8 = np.empty((n_vp, n_tg), dtype=np.uint8)
        eng_ptr = engine.ptr if engine is not None else self._thread_engine_ptr()
        rc = self.lib.sil_batch_los_visible(
            eng_ptr, ctypes.c_uint64(int(job_epoch)),
            occ_i8.ctypes.data_as(ctypes.POINTER(ctypes.c_int8)),
            int(occ_i8.shape[0]), int(occ_i8.shape[1]),
            float(res), float(lo_x), float(lo_y),
            vp.ctypes.data_as(ctypes.POINTER(ctypes.c_double)), n_vp,
            tg.ctypes.data_as(ctypes.POINTER(ctypes.c_double)), n_tg,
            float(view_range_m),
            out_u8.ctypes.data_as(ctypes.POINTER(ctypes.c_uint8)),
        )
        if rc == SIL_CANCELLED:
            return SIL_CANCELLED
        if rc != SIL_OK:
            raise RuntimeError(f'sil_batch_los_visible failed: rc={rc}')
        return out_u8.view(np.bool_)

    def sample_cluster_viewpoints(
        self, safe, esdf_obs, occ_grid, reachable_mask, visits,
        res, lo_x, lo_y, bounds4, p2_xy, centroid_xy,
        target_cells_xy, target_pts_xy, total_cluster_cells,
        attempt_xy, attempt_seen_ids, attempt_offsets, dead_ids,
        params: SilViewpointParams, *, max_out=64, engine=None, job_epoch=0,
    ):
        safe_u8 = _as_u8_safe(safe)
        esdf_f32 = np.ascontiguousarray(esdf_obs, dtype=np.float32)
        occ_i8 = np.ascontiguousarray(occ_grid, dtype=np.int8)
        reach_u8 = _as_u8_safe(reachable_mask)
        vis_i16 = np.ascontiguousarray(visits, dtype=np.int16)
        b4 = np.ascontiguousarray(bounds4, dtype=np.float64)
        p2 = np.ascontiguousarray(p2_xy, dtype=np.float64)
        cen = np.ascontiguousarray(centroid_xy, dtype=np.float64)
        t_cells = np.ascontiguousarray(target_cells_xy, dtype=np.int32).reshape(-1, 2)
        t_pts = np.ascontiguousarray(target_pts_xy, dtype=np.float64).reshape(-1, 2)
        gv = _make_grid_view(safe_u8, res, lo_x, lo_y, esdf_f32)

        n_att = 0 if attempt_xy is None else int(len(attempt_xy))
        att_xy_ptr = attempt_xy.ctypes.data_as(ctypes.POINTER(ctypes.c_double)) if n_att else None
        att_ids_ptr = (
            attempt_seen_ids.ctypes.data_as(ctypes.POINTER(ctypes.c_int64))
            if (attempt_seen_ids is not None and len(attempt_seen_ids)) else None
        )
        att_off_ptr = attempt_offsets.ctypes.data_as(ctypes.POINTER(ctypes.c_int32)) if n_att else None
        n_dead = 0 if dead_ids is None else int(len(dead_ids))
        dead_ptr = dead_ids.ctypes.data_as(ctypes.POINTER(ctypes.c_int64)) if n_dead else None

        out_buf = (SilViewpointCand * int(max_out))()
        out_cnt = ctypes.c_int32(0)
        eng_ptr = engine.ptr if engine is not None else self._thread_engine_ptr()
        rc = self.lib.sil_sample_cluster_viewpoints(
            eng_ptr, ctypes.c_uint64(int(job_epoch)),
            ctypes.byref(gv),
            occ_i8.ctypes.data_as(ctypes.POINTER(ctypes.c_int8)),
            reach_u8.ctypes.data_as(ctypes.POINTER(ctypes.c_uint8)),
            vis_i16.ctypes.data_as(ctypes.POINTER(ctypes.c_int16)),
            b4.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
            p2.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
            cen.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
            t_cells.ctypes.data_as(ctypes.POINTER(ctypes.c_int32)),
            t_pts.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
            int(t_pts.shape[0]),
            int(total_cluster_cells),
            att_xy_ptr, att_ids_ptr, att_off_ptr, n_att,
            dead_ptr, n_dead,
            ctypes.byref(params),
            out_buf, int(max_out), ctypes.byref(out_cnt),
        )
        if rc == SIL_CANCELLED:
            return SIL_CANCELLED
        if rc == SIL_NO_SOLUTION:
            return []
        if rc != SIL_OK:
            raise RuntimeError(f'sil_sample_cluster_viewpoints failed: rc={rc}')
        return [out_buf[i] for i in range(int(out_cnt.value))]

    def solve_held_karp_atsp(self, c0, dist_matrix, gains, *, engine=None, job_epoch=0):
        c0_a = np.ascontiguousarray(c0, dtype=np.float64)
        dm_a = np.ascontiguousarray(dist_matrix, dtype=np.float64)
        g_a = np.ascontiguousarray(gains, dtype=np.float64)
        K = int(len(c0_a))
        order = np.empty(K, dtype=np.int32)
        best_cost = ctypes.c_double(0.0)
        eng_ptr = engine.ptr if engine is not None else self._thread_engine_ptr()
        rc = self.lib.sil_solve_held_karp_atsp(
            eng_ptr, ctypes.c_uint64(int(job_epoch)),
            K,
            c0_a.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
            dm_a.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
            g_a.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
            order.ctypes.data_as(ctypes.POINTER(ctypes.c_int32)),
            ctypes.byref(best_cost),
        )
        if rc == SIL_CANCELLED:
            return SIL_CANCELLED, None
        if rc != SIL_OK:
            raise RuntimeError(f'sil_solve_held_karp_atsp failed: rc={rc}')
        return order.tolist(), float(best_cost.value)

    def hull_free(self, control, safe, res, lo_x, lo_y) -> bool:
        pts = np.ascontiguousarray(control, dtype=np.float64)
        if pts.ndim != 2 or pts.shape[0] == 0 or pts.shape[1] < 2:
            return False
        safe_u8 = _as_u8_safe(safe)
        gv = _make_grid_view(safe_u8, res, lo_x, lo_y)
        res_i = self.lib.sil_hull_free(
            pts.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
            int(pts.shape[0]),
            int(pts.shape[1]),
            ctypes.byref(gv),
        )
        return bool(res_i)

    def bezier_norm_bound(self, control, limit=None) -> float:
        arr = np.ascontiguousarray(control, dtype=np.float64)
        if arr.size == 0:
            return 0.0
        if arr.ndim == 2 and arr.shape[1] == 2:
            pad = np.zeros((arr.shape[0], 3), dtype=np.float64)
            pad[:, :2] = arr
            arr = pad
        lim = -1.0 if limit is None else float(limit)
        return float(self.lib.sil_bezier_norm_bound(
            arr.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
            int(arr.shape[0]),
            lim,
        ))

    def solve_bspline_prefix(self, sub_points, v0, a0, is_handover, safe, res, lo_x, lo_y,
                             max_vel, max_acc, max_jerk, min_duration=0.0,
                             *, sdf_bundle=None, engine=None, job_epoch=0):
        pts = np.ascontiguousarray(sub_points, dtype=np.float64)
        safe_u8 = _as_u8_safe(safe)
        gv = _make_grid_view(safe_u8, res, lo_x, lo_y)
        params = SilBsplineParams(
            max_vel=float(max_vel),
            max_acc=float(max_acc),
            max_jerk=float(max_jerk),
            min_duration=float(min_duration or 0.0),
            is_handover=1 if is_handover else 0,
            v0=(ctypes.c_double * 3)(float(v0[0]), float(v0[1]), float(v0[2])),
            a0=(ctypes.c_double * 3)(float(a0[0]), float(a0[1]), float(a0[2])),
        )
        sdf_ptr = gx_ptr = gy_ptr = ctypes.POINTER(ctypes.c_float)()
        if sdf_bundle is not None:
            sdf_f = np.ascontiguousarray(sdf_bundle[0], dtype=np.float32)
            gx_f = np.ascontiguousarray(sdf_bundle[1], dtype=np.float32)
            gy_f = np.ascontiguousarray(sdf_bundle[2], dtype=np.float32)
            sdf_ptr = sdf_f.ctypes.data_as(ctypes.POINTER(ctypes.c_float))
            gx_ptr = gx_f.ctypes.data_as(ctypes.POINTER(ctypes.c_float))
            gy_ptr = gy_f.ctypes.data_as(ctypes.POINTER(ctypes.c_float))
        out_dt = ctypes.c_double(0.0)
        out_Q = np.empty((32, 3), dtype=np.float64)
        out_n = ctypes.c_int32(0)
        eng_ptr = engine.ptr if engine is not None else self._thread_engine_ptr()
        rc = self.lib.sil_solve_bspline_prefix(
            eng_ptr, ctypes.c_uint64(int(job_epoch)),
            ctypes.byref(gv),
            sdf_ptr, gx_ptr, gy_ptr,
            pts.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
            int(pts.shape[0]),
            ctypes.byref(params),
            ctypes.byref(out_dt),
            out_Q.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
            32,
            ctypes.byref(out_n),
        )
        if rc == SIL_NEED_SDF:
            return SIL_NEED_SDF, None, None
        if rc == SIL_CANCELLED:
            return SIL_CANCELLED, None, None
        if rc == SIL_NO_SOLUTION:
            return SIL_NO_SOLUTION, None, None
        if rc != SIL_OK:
            raise RuntimeError(f'sil_solve_bspline_prefix failed: rc={rc}')
        return SIL_OK, float(out_dt.value), out_Q[:int(out_n.value)].copy()


class SilCppEngine:
    """Owns a C++ SilEngine* handle with lock-free atomic epoch cancellation."""

    def __init__(self, backend: SilCppBackend):
        self.backend = backend
        self.ptr = backend.lib.sil_engine_create()
        if not self.ptr:
            raise MemoryError('sil_engine_create returned NULL')

    def set_active_epoch(self, epoch: int) -> None:
        if self.ptr:
            self.backend.lib.sil_engine_set_active_epoch(self.ptr, ctypes.c_uint64(int(epoch)))

    def get_active_epoch(self) -> int:
        if not self.ptr:
            return 0
        return int(self.backend.lib.sil_engine_get_active_epoch(self.ptr))

    def close(self) -> None:
        if self.ptr:
            self.backend.lib.sil_engine_destroy(self.ptr)
            self.ptr = None

    def __del__(self):
        try:
            self.close()
        except Exception:
            pass


_BACKEND_LOCK = threading.Lock()
_BACKEND_INITIALIZED = False
_BACKEND_INSTANCE: SilCppBackend | None = None
_BACKEND_ERROR: str | None = None

# Active per-thread cancellation context (engine, job_epoch) for seamless propagation
_ACTIVE_CTX = threading.local()


def set_thread_cancel_context(engine: SilCppEngine | None, job_epoch: int) -> None:
    _ACTIVE_CTX.engine = engine
    _ACTIVE_CTX.job_epoch = int(job_epoch)


def get_thread_cancel_context() -> tuple[SilCppEngine | None, int]:
    return getattr(_ACTIVE_CTX, 'engine', None), int(getattr(_ACTIVE_CTX, 'job_epoch', 0))


def get_backend(*, allow_compile: bool = True, force_reload: bool = False) -> SilCppBackend | None:
    """Return cached SilCppBackend singleton, or None if disabled/unavailable."""
    global _BACKEND_INITIALIZED, _BACKEND_INSTANCE, _BACKEND_ERROR
    if os.environ.get('SIL_CPP_DISABLE', '0').strip().lower() in ('1', 'true', 'yes'):
        return None
    if _BACKEND_INITIALIZED and not force_reload:
        return _BACKEND_INSTANCE
    with _BACKEND_LOCK:
        if _BACKEND_INITIALIZED and not force_reload:
            return _BACKEND_INSTANCE
        _BACKEND_ERROR = None
        try:
            lib_path = ensure_built(allow_compile=allow_compile)
            if lib_path is None:
                _BACKEND_INSTANCE = None
                _BACKEND_ERROR = 'compiler_or_source_unavailable'
            else:
                inst = SilCppBackend(lib_path)
                if not inst.self_test():
                    _BACKEND_INSTANCE = None
                    _BACKEND_ERROR = 'self_test_failed'
                else:
                    _BACKEND_INSTANCE = inst
        except Exception as exc:
            _BACKEND_INSTANCE = None
            _BACKEND_ERROR = str(exc)
        _BACKEND_INITIALIZED = True
        return _BACKEND_INSTANCE


def backend_error() -> str | None:
    return _BACKEND_ERROR


def main():
    build_only = '--build' in sys.argv
    backend = get_backend(allow_compile=True, force_reload=True)
    if backend is None:
        print(f'SIL_CPP_UNAVAILABLE: {backend_error()}', file=sys.stderr)
        sys.exit(1)
    print(f'SIL_CPP_READY: {backend.lib_path}')
    if build_only:
        sys.exit(0)


if __name__ == '__main__':
    main()
