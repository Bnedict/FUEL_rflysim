"""Unit tests for sil_grid_adapter.py (Fix-1, Fix-4, Fix-11)."""
from pathlib import Path
import sys
import unittest
import numpy as np

_ROOT = Path(__file__).resolve().parent.parent
_EXP2 = _ROOT.parent
for _p in (_EXP2 / '3.实飞测试/程序文件', _ROOT / '程序文件'):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))

from field_grid import ObservedGrid
from sil_grid_adapter import RealFlightSilGrid


def _make_obs_view(rows, origin, res=0.05, revision='rev1', height=0.4, inflation=0.15, stamp=10.0):
    return {
        'resolution': res,
        'height': height,
        'inflation': inflation,
        'search_grid': {
            'collision_model': 'inflated_center_v2',
            'memory_model': 'persistent_session_v1',
            'observation_model': 'centre_free_probability_v1',
            'revision': revision,
            'stamp': stamp,
            'origin': list(origin),
            'rows': rows,
        },
    }


class TestSilGridAdapter(unittest.TestCase):
    def test_fix1_safe_matches_observed_grid_and_no_double_inflation(self):
        # 60x60 grid (3m x 3m) centered at [-1.5, -1.5], res=0.05
        # Place a single inflated obstacle block ('#') in the interior and unknown band at top.
        w, h = 60, 60
        rows = []
        for ry in range(h):
            line = []
            for cx in range(w):
                if ry >= 52:
                    line.append('?')
                elif 28 <= cx <= 31 and 20 <= ry <= 23:
                    line.append('#')
                else:
                    line.append('.')
            rows.append(''.join(line))

        view = _make_obs_view(rows, origin=[-1.5, -1.5])
        obs = ObservedGrid(view, 'rev1', 0.4, 0.15, 10.1)

        settings = {
            'resolution': 0.05,
            'bounds_m': [-1.5, -1.5, 1.5, 1.5],
            'soft_clearance_m': 0.05,
        }
        sil_grid = RealFlightSilGrid(settings, height=0.4, body_radius=0.20)
        sil_grid.sync_from_observed_grid(obs)

        sil_safe = sil_grid.safe()
        obs_safe_T = obs.safe_mask(0.20).T  # ObservedGrid [y, x] -> SIL [x, y]
        self.assertTrue(np.array_equal(sil_safe, obs_safe_T), 'SIL safe() must match ObservedGrid.safe_mask(0.20) exactly')

        # Verify NO double inflation around obstacle '#': cell immediately adjacent to '#'
        # (cx=27, ry=21) is free ('.') and far from unknown ('?'), so it MUST remain safe!
        self.assertEqual(sil_grid.g[28, 21], 1)
        self.assertEqual(sil_grid.g[27, 21], 0)
        self.assertTrue(bool(sil_safe[27, 21]), 'Obstacle cell # must NOT be double-inflated')

        # Verify unknown '?' band (ry >= 52) IS dilated by edge-to-edge 0.20m (5 cells below ry=52 -> ry=47 unsafe, ry=46 safe)
        self.assertFalse(bool(sil_safe[15, 47]))
        self.assertTrue(bool(sil_safe[15, 46]))

        # Also verify standalone worker-reconstructed safe() matches without _obs_safe_mask_in_sil
        sil_grid._obs_safe_mask_in_sil = None
        sil_grid.version += 1
        self.assertTrue(np.array_equal(sil_grid.safe(), obs_safe_T))

    def test_fix4_asymmetric_L_three_frame_roundtrip(self):
        # Deliberately asymmetric L-shape + non-zero offset origin + different SIL bounds!
        # ObservedGrid covers x in [-0.75, 1.25) (w=40), y in [-0.35, 1.15) (h=30)
        ox, oy, res = -0.75, -0.35, 0.05
        w, h = 40, 30
        grid_chars = [['.' for _ in range(w)] for _ in range(h)]
        # Asymmetric L-shape obstacle in world coordinates:
        # vertical stem: x = 0.225 (cx=19), y in [0.10, 0.40) (ry=9..14)
        # horizontal foot: x in [0.225, 0.475] (cx=19..24), y = 0.125 (ry=9)
        l_obs_world = []
        for ry in range(9, 15):
            grid_chars[ry][19] = '#'
            l_obs_world.append((ox + (19 + 0.5) * res, oy + (ry + 0.5) * res))
        for cx in range(19, 25):
            grid_chars[9][cx] = '#'
            l_obs_world.append((ox + (cx + 0.5) * res, oy + (9 + 0.5) * res))

        rows = [''.join(r) for r in grid_chars]
        view = _make_obs_view(rows, origin=[ox, oy])
        obs = ObservedGrid(view, 'rev1', 0.4, 0.15, 10.1)

        # SIL grid has asymmetric shifted bounds [-1.0, -0.5, 1.0, 1.0]
        settings = {'resolution': res, 'bounds_m': [-1.0, -0.5, 1.0, 1.0]}
        sil_grid = RealFlightSilGrid(settings, height=0.4, body_radius=0.20)
        sil_grid.sync_from_observed_grid(obs)

        # Every L-shape world obstacle center must map to g == 1 at the EXACT world center in SIL grid!
        for wx, wy in l_obs_world:
            c = sil_grid.cell([wx, wy])
            self.assertEqual(sil_grid.g[c], 1, f'Missing obstacle at world ({wx:.3f}, {wy:.3f}) -> cell {c}')
            pt = sil_grid.point(c)
            self.assertAlmostEqual(pt[0], wx, places=6)
            self.assertAlmostEqual(pt[1], wy, places=6)

        # Verify transposed point is NOT an obstacle (catches row/col swap bugs!)
        # Stem top is at (0.225, 0.375); transposed (0.375, 0.225) must be free (0)
        self.assertEqual(sil_grid.g[sil_grid.cell([0.225, 0.375])], 1)
        self.assertEqual(sil_grid.g[sil_grid.cell([0.375, 0.225])], 0)

        # Single-cell GroundViews.covered world-origin integer key test:
        # Pick world key (kx=-3, ky=7) -> world center (-0.125, 0.375)
        kx, ky = -3, 7
        target_wx, target_wy = (kx + 0.5) * res, (ky + 0.5) * res
        changed = sil_grid.sync_cover_from_ground_views({(kx, ky)}, cell_size=res)
        self.assertTrue(changed)
        c_cov = sil_grid.cell([target_wx, target_wy])
        self.assertTrue(bool(sil_grid.cover[c_cov]))
        self.assertEqual(int(np.count_nonzero(sil_grid.cover)), 1)
        # Transposed key (7, -3) must NOT be marked covered
        self.assertFalse(bool(sil_grid.cover[sil_grid.cell([(7 + 0.5) * res, (-3 + 0.5) * res])]))

    def test_fix11_pure_exploration_and_start_edge_escape(self):
        # 40x40 open room with unknown right edge
        w, h = 40, 40
        rows = ['.' * 30 + '?' * 10 for _ in range(h)]
        view = _make_obs_view(rows, origin=[-1.0, -1.0])
        obs = ObservedGrid(view, 'rev1', 0.4, 0.15, 10.1)

        settings = {
            'resolution': 0.05,
            'bounds_m': [-1.0, -1.0, 1.0, 1.0],
            'pure_exploration_mode': True,
        }
        sil_grid = RealFlightSilGrid(settings, height=0.4, body_radius=0.20)
        sil_grid.sync_from_observed_grid(obs)

        # In pure exploration mode, all known-free cells must be marked covered so FrontierPolicy
        # does not chase phantom uncovered ground when camera model/axes are skipped.
        free_cells = (sil_grid.g == 0)
        self.assertTrue(np.all(sil_grid.cover[free_cells]))

        # Test start-edge escape: choose a point whose cell is 1 cell outside safe_mask
        # near the unknown boundary (col=24 -> x=0.225, col=25 -> x=0.275), where
        # cell 25 fails conservative cell-edge safe_mask (dist to col=30 is 4*0.05=0.20 <= 0.20)
        # while exact point at left side of cell 25 (x=0.255, dist to 0.50 is 0.245 > 0.20) passes obs.safe(p)!
        p_edge = np.array([0.255, 0.0])
        self.assertFalse(bool(sil_grid.safe()[sil_grid.cell(p_edge)]))
        self.assertTrue(obs.safe(p_edge, 0.20))
        escape = sil_grid.nearest_safe(p_edge, max_dist=0.12, obs_grid=obs)
        self.assertIsNotNone(escape, 'Start-edge escape must recover when ObservedGrid.safe(p) is True')
        self.assertTrue(bool(sil_grid.safe()[sil_grid.cell(escape)]))

    def test_worker_payload_roundtrip_and_plan(self):
        w, h = 60, 60
        rows = ['.' * 46 + '?' * 14 for _ in range(h)]
        view = _make_obs_view(rows, origin=[-1.5, -1.5])
        obs = ObservedGrid(view, 'rev1', 0.4, 0.15, 10.1)
        settings = {
            'resolution': 0.05,
            'bounds_m': [-1.5, -1.5, 1.5, 1.5],
            'pure_exploration_mode': True,
            'soft_clearance_m': 0.06,
        }
        sil_grid = RealFlightSilGrid(settings, height=0.4, body_radius=0.20)
        sil_grid.sync_from_observed_grid(obs)
        rebuilt = RealFlightSilGrid.from_worker_payload(sil_grid.to_worker_payload())
        self.assertTrue(np.array_equal(sil_grid.safe(), rebuilt.safe()))
        route, reason = rebuilt.plan([0.0, 0.0])
        self.assertIsNotNone(route)
        self.assertEqual(reason, 'FRONTIER_AND_COVERAGE')
        self.assertGreaterEqual(len(route), 1)
        # Verify esdf_obs and sdf work cleanly, and legacy soft_safe/nudge/chain are removed
        self.assertFalse(hasattr(rebuilt, 'soft_safe'))
        self.assertFalse(hasattr(rebuilt, '_nudge_low_clearance_dest'))
        self.assertFalse(hasattr(rebuilt, '_try_chain_second_viewpoint'))
        esdf_obs, egx, egy = rebuilt.esdf_obs()
        self.assertEqual(esdf_obs.shape, rebuilt.g.shape)
        self.assertEqual(egx.shape, rebuilt.g.shape)
        self.assertEqual(egy.shape, rebuilt.g.shape)
        # esdf_obs must NOT treat unknown (-1) as obstacle: cell adjacent to unknown far from bounds
        # still has large esdf_obs clearance (> 0.5m), while cell at arena boundary is 0.05m.
        self.assertGreater(float(esdf_obs[45, 30]), 0.50)
        self.assertAlmostEqual(float(esdf_obs[0, 30]), 0.05, places=3)
        sdf, gx, gy = rebuilt.sdf()
        self.assertEqual(sdf.shape, rebuilt.g.shape)
        self.assertEqual(gx.shape, rebuilt.g.shape)
        self.assertEqual(gy.shape, rebuilt.g.shape)

    def test_fix12_sliding_window_persistence_and_revision_reset(self):
        # 8m x 8m arena (160x160) with a 4m x 8m sliding ObservedGrid window (80x160).
        settings = {
            'resolution': 0.05,
            'bounds_m': [-4.0, -4.0, 4.0, 4.0],
            'pure_exploration_mode': True,
        }
        sil_grid = RealFlightSilGrid(settings, height=1.0, body_radius=0.20)

        # Window 1 covers western half [-4.0, 0.0] x [-4.0, 4.0] as free
        rows_west = ['.' * 80 for _ in range(160)]
        obs_west = ObservedGrid(_make_obs_view(rows_west, origin=[-4.0, -4.0], height=1.0, revision='revA'), 'revA', 1.0, 0.15, 10.1)
        sil_grid.sync_from_observed_grid(obs_west)
        free_after_west = int((sil_grid.g == 0).sum())
        self.assertEqual(free_after_west, 80 * 160)

        # Window 2 slides east to [0.0, 4.0] x [-4.0, 4.0] (same revision 'revA'):
        # western cells MUST persist as free rather than resetting to unknown (-1)!
        rows_east = ['.' * 80 for _ in range(160)]
        obs_east = ObservedGrid(_make_obs_view(rows_east, origin=[0.0, -4.0], height=1.0, revision='revA'), 'revA', 1.0, 0.15, 10.2)
        sil_grid.sync_from_observed_grid(obs_east)
        self.assertEqual(int((sil_grid.g == 0).sum()), 160 * 160)
        # Seam at x=0.0 must remain safely connected (no fake 20cm wall across window border)
        self.assertTrue(bool(sil_grid.safe()[sil_grid.cell([0.0, 0.0])]))

        # Revision change ('revB') MUST reset cells outside the new window back to unknown (-1)
        obs_rev_b = ObservedGrid(_make_obs_view(rows_east, origin=[0.0, -4.0], height=1.0, revision='revB'), 'revB', 1.0, 0.15, 10.3)
        sil_grid.sync_from_observed_grid(obs_rev_b)
        self.assertEqual(int((sil_grid.g == 0).sum()), 80 * 160)
        self.assertEqual(int((sil_grid.g == -1).sum()), 80 * 160)


if __name__ == '__main__':
    unittest.main()
