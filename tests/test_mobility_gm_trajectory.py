"""Gauss-Markov (mobility.md §4.5, T11), speed groups and CSV trajectories."""

import numpy as np
import pytest

from vektorran.core.interfaces import Layout
from vektorran.deployment.geometry import rectangle_polygon
from vektorran.mobility.models import GaussMarkov, Linear
from vektorran.mobility.trajectory import Trajectory, read_trajectory_csv


def _layout(pos, poly=None):
    n = pos.shape[0]
    return Layout(
        cell_pos_m=np.array([[0.0, 0.0, 10.0]]),
        cell_azimuth_deg=np.zeros(1),
        cell_site=np.zeros(1, dtype=int),
        ue_pos_m=pos,
        ue_indoor=np.zeros(n, bool),
        site_pos_m=np.array([[0.0, 0.0, 10.0]]),
        area_polygon_m=poly,
    )


def test_t11_gauss_markov_statistics():
    n = 4000
    pos = np.column_stack([np.zeros(n), np.zeros(n), np.full(n, 1.5)])
    m = GaussMarkov(gm_alpha=0.9, gm_step_s=0.1, speed_kmh=36.0, gm_sigma_speed_kmh=3.6, boundary="none")
    m.bind(_layout(pos))
    rng = np.random.default_rng(0)
    vel = m.init_velocity(pos, rng)
    p, speeds = pos, []
    for _ in range(300):  # 30 s, one GM update per step
        p, vel = m.update(p, vel, 0.1, rng)
        speeds.append(m.speed.copy())
    s = np.array(speeds[50:])  # [T, U] after burn-in
    assert abs(s.mean() - 10.0) < 0.05
    x = s - 10.0
    rho = np.sum(x[1:] * x[:-1]) / np.sum(x * x)
    assert abs(rho - 0.9) < 0.01
    assert abs(s.std() - 1.0) < 0.03
    assert np.all(vel[:, 2] == 0) and np.all(p[:, 2] == 1.5)


def test_gauss_markov_deterministic_and_bounded():
    rng0 = np.random.default_rng(1)
    pos = np.column_stack([rng0.uniform(0, 100, 50), rng0.uniform(0, 100, 50), np.full(50, 1.5)])

    def run():
        m = GaussMarkov(speed_kmh=20.0, gm_edge_m=10.0, boundary="reflect", gm_step_s=0.01)
        m.bind(_layout(pos, rectangle_polygon(0, 100, 0, 100)))
        rng = np.random.default_rng(2)
        v = m.init_velocity(pos, rng)
        p = pos
        for _ in range(2000):
            p, v = m.update(p, v, 0.01, rng)
        return p

    a, b = run(), run()
    assert np.array_equal(a, b)
    assert np.all((a[:, :2] >= 0) & (a[:, :2] <= 100))


def test_speed_groups():
    pos = np.zeros((9, 3))
    m = Linear(speed_dist="groups", speed_groups_kmh=[30, 60, 120], boundary="none")
    m.bind(_layout(pos))
    v = m.init_velocity(pos, np.random.default_rng(0))
    np.testing.assert_allclose(np.hypot(v[:, 0], v[:, 1]) * 3.6, np.tile([30.0, 60.0, 120.0], 3))
    with pytest.raises(ValueError):
        Linear(speed_dist="groups", speed_groups_kmh=[600.0])


CSV = """# test trace
t_s,ue,x_m,y_m
0.0,0,0.0,0.0
1.0,0,10.0,0.0
3.0,0,10.0,20.0
0.5,2,5.0,5.0
"""


def test_trajectory_csv(tmp_path):
    f = tmp_path / "trace.csv"
    f.write_text(CSV, encoding="utf-8")
    tr = read_trajectory_csv(f)
    assert sorted(tr) == [0, 2] and tr[0].shape == (3, 4)
    pos0 = np.column_stack([np.full(3, 100.0), np.full(3, 100.0), np.full(3, 1.5)])
    m = Trajectory(path=str(f))
    m.bind(_layout(pos0))
    rng = np.random.default_rng(0)
    vel = m.init_velocity(pos0, rng)
    np.testing.assert_allclose(vel[0], [10.0, 0.0, 0.0])
    p = pos0
    traj = []
    for _ in range(40):  # dt = 0.1 s -> 4 s
        p, vel = m.update(p, vel, 0.1, rng)
        traj.append((p.copy(), vel.copy()))
    p05, v05 = traj[4]  # t = 0.5 s
    np.testing.assert_allclose(p05[0], [5.0, 0.0, 1.5], atol=1e-9)
    np.testing.assert_allclose(v05[0], [10.0, 0.0, 0.0])
    p2, v2 = traj[19]  # t = 2.0 s
    np.testing.assert_allclose(p2[0, :2], [10.0, 10.0], atol=1e-9)
    np.testing.assert_allclose(v2[0], [0.0, 10.0, 0.0])
    p4, v4 = traj[39]  # after the end: hold
    np.testing.assert_allclose(p4[0, :2], [10.0, 20.0])
    np.testing.assert_allclose(v4[0], 0.0)
    np.testing.assert_allclose(p4[1], pos0[1])  # UE 1 absent: static
    np.testing.assert_allclose(p4[2, :2], [5.0, 5.0])  # single waypoint
    # initial jump from the deployment position to the trace, then 29 m along it
    assert np.isclose(m.moved_since_ls[0], np.hypot(99.0, 100.0) + 29.0, atol=1e-6)


def test_trajectory_loop_hold_and_missing(tmp_path):
    m = Trajectory(after_end="loop")
    m.set_trajectories({0: np.array([[0.0, 0.0, 0.0], [2.0, 20.0, 0.0]])})
    pos0 = np.zeros((1, 3))
    rng = np.random.default_rng(0)
    m.init_velocity(pos0, rng)
    p = pos0
    for _ in range(25):  # t = 2.5 s -> loops back to 0.5 s
        p, _ = m.update(p, np.zeros((1, 3)), 0.1, rng)
    np.testing.assert_allclose(p[0, 0], 5.0, atol=1e-9)
    h = Trajectory(interpolation="hold")
    h.set_trajectories({0: np.array([[0.0, 0.0, 0.0], [1.0, 10.0, 0.0]])})
    h.init_velocity(pos0, rng)
    p, v = h.update(pos0, np.zeros((1, 3)), 0.5, rng)
    assert p[0, 0] == 0.0 and np.all(v == 0)
    e = Trajectory(missing="error")
    e.set_trajectories({0: np.array([[0.0, 0.0, 0.0]])})
    with pytest.raises(ValueError):
        e.init_velocity(np.zeros((2, 3)), rng)
    bad = tmp_path / "bad.csv"
    bad.write_text("t,ue,x,y\n0,0,0,0\n", encoding="utf-8")
    with pytest.raises(ValueError):
        read_trajectory_csv(bad)


def test_trajectory_init_position(tmp_path):
    f = tmp_path / "trace.csv"
    f.write_text(CSV, encoding="utf-8")
    pos0 = np.column_stack([np.full(3, 100.0), np.full(3, 100.0), np.full(3, 1.5)])
    rng = np.random.default_rng(0)
    m = Trajectory(path=str(f))
    p = m.init_position(pos0, rng)
    np.testing.assert_allclose(p[0], [0.0, 0.0, 1.5])  # first waypoint, deployment height
    np.testing.assert_allclose(p[1], pos0[1])  # UE without rows keeps its deployment position
    np.testing.assert_allclose(p[2, :2], [5.0, 5.0])
    vel = m.init_velocity(p, rng)
    p1, _ = m.update(p, vel, 0.1, rng)
    np.testing.assert_allclose(p1[0], [1.0, 0.0, 1.5], atol=1e-9)  # no jump: 1 m along the trace
    assert np.isclose(m.moved_since_ls[0], 1.0)
    d = Trajectory(path=str(f), initial="deployment")
    np.testing.assert_allclose(d.init_position(pos0, rng), pos0)


def test_trajectory_init_position_in_engine(tmp_path):
    from vektorran import Simulator

    f = tmp_path / "trace.csv"
    f.write_text("t_s,ue,x_m,y_m\n0.0,0,30.0,-20.0\n1.0,0,40.0,-20.0\n", encoding="utf-8")
    sim = Simulator("minimal", overrides={"mobility": {"name": "trajectory", "params": {"path": str(f)}}})
    np.testing.assert_allclose(sim.ues.pos_m[0, :2], [30.0, -20.0])
    np.testing.assert_allclose(sim.links.ue_pos_m[0, :2], [30.0, -20.0])
    np.testing.assert_allclose(sim.ues.vel_mps[0], [10.0, 0.0, 0.0])
