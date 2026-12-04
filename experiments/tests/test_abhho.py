import numpy as np
import pytest

from phishfs.fs.abhho import ABHHOEnergy, GammaController, xi
from phishfs.fs.hho import LinearEnergy


def test_xi_shape():
    g = np.linspace(0, 1, 2001)
    v = np.array([xi(t) for t in g])
    assert xi(0.0) == 0
    assert 0.07 < np.abs(v).max() < 0.08
    assert abs(xi(0.75)) == pytest.approx(0.0269, abs=5e-4)


def test_abs_xi_adds_energy():
    s, lin = ABHHOEnergy(use_gamma=False), LinearEnergy()
    for t in np.linspace(0, 1, 201):
        assert s.energy(0.5, t) >= lin.energy(0.5, t)
    assert s.energy(0.5, 0.75) > lin.energy(0.5, 0.75)


def _feed(ctrl, fitnesses):
    return [ctrl.update(f) for f in fitnesses]


def _fitness_from_deltas(deltas, start=1.0):
    out, f = [start], start
    for d in deltas:
        f -= d
        out.append(f)
    return out


def test_gamma_first_call_is_one():
    assert GammaController().update(0.5) == 1.0


def test_gamma_stall():
    g = _feed(GammaController(), _fitness_from_deltas([0.01] + [0.0] * 5))
    assert g[-2] == 1.0 and g[-1] == 1.5


def test_gamma_big_jump():
    g = _feed(GammaController(), _fitness_from_deltas([0.01] * 5 + [0.1]))
    assert g[-1] == 0.5 and set(g[:-1]) == {1.0}


def test_gamma_jump_off_without_previous_improvements():
    # a single improvement with no non-zero history never triggers the jump rule
    assert _feed(GammaController(), _fitness_from_deltas([0.5]))[-1] == 1.0


def test_gamma_precedence():
    # Stall and jump cannot both hold with window >= 1 (improvement resets the stall
    # counter), so force both with stall_window=0: stall is checked first.
    c = GammaController(stall_window=0)
    g = _feed(c, _fitness_from_deltas([0.01] * 5 + [0.1]))
    assert g[-1] == 1.5
    # and the jump rule alone would have fired
    assert _feed(GammaController(), _fitness_from_deltas([0.01] * 5 + [0.1]))[-1] == 0.5


def test_gamma_default():
    g = _feed(GammaController(), _fitness_from_deltas([0.01] * 20))
    assert set(g) == {1.0}


def test_gamma_stall_reset_and_window_expiry():
    c = GammaController()
    _feed(c, _fitness_from_deltas([0.0] * 5, start=1.0))
    assert c.update(1.0) == 1.5       # 6th flat iteration
    assert c.update(0.9) == 1.0       # improvement resets; no non-zero history -> 1.0


def test_energy_use_gamma_flag():
    full, abl = ABHHOEnergy(), ABHHOEnergy(use_gamma=False)
    for s in (full, abl):
        assert s.gamma == 1.0
    for f in _fitness_from_deltas([0.01] + [0.0] * 5):
        full.observe(f)
        abl.observe(f)
    assert full.gamma == 1.5 and abl.gamma == 1.0
    assert full.energy(0.5, 0.75) == pytest.approx(
        2 * 0.5 * ((1 - 0.75) + abs(xi(0.75)) * 1.5))
    assert abl.energy(0.5, 0.75) == pytest.approx(
        2 * 0.5 * ((1 - 0.75) + abs(xi(0.75))))


def test_registered_with_fresh_schedule():
    from phishfs.fs.registry import OPTIMIZERS
    assert "abhho" in OPTIMIZERS and "bhho_xi" in OPTIMIZERS
