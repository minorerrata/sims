import numpy as np
import pytest

from sim01_checkout.model import (
    POLICIES, Params, draw_customers, erlang_c_wait, shared_line_recursion, simulate,
)


def _long_run(policy, p, seed=1, reps=40):
    rng = np.random.default_rng(seed)
    waits = []
    for _ in range(reps):
        a, s = draw_customers(p, rng)
        r = simulate(policy, a, s, p.tills, rng)
        waits.append(r.wait[a >= p.warmup])
    return np.concatenate(waits).mean()


def test_shared_matches_closed_form_recursion():
    p = Params()
    rng = np.random.default_rng(7)
    a, s = draw_customers(p, rng)
    r = simulate("shared", a, s, p.tills, rng)
    np.testing.assert_allclose(r.start, shared_line_recursion(a, s, p.tills))


def test_shared_line_never_overtakes():
    p = Params()
    rng = np.random.default_rng(3)
    a, s = draw_customers(p, rng)
    assert not simulate("shared", a, s, p.tills, rng).overtaken().any()


@pytest.mark.parametrize("policy", POLICIES)
def test_single_till_is_mm1(policy):
    # With one till every policy is the same M/M/1 queue: Wq = rho / (mu - lambda)
    p = Params(tills=1, mean_service=1.0, cv_service=1.0, utilisation=0.7, duration=2000, warmup=200)
    expected = 0.7 / (1.0 - 0.7)
    assert _long_run(policy, p, reps=20) == pytest.approx(expected, rel=0.08)


def test_shared_matches_erlang_c():
    p = Params(cv_service=1.0, utilisation=0.8, duration=1500, warmup=150)
    expected = erlang_c_wait(p.tills, p.arrival_rate, p.mean_service)
    assert _long_run("shared", p, reps=20) == pytest.approx(expected, rel=0.08)


@pytest.mark.parametrize("policy", POLICIES)
def test_everyone_served_once_and_deterministic(policy):
    p = Params()
    a, s = draw_customers(p, np.random.default_rng(11))
    r1 = simulate(policy, a, s, p.tills, np.random.default_rng(5))
    r2 = simulate(policy, a, s, p.tills, np.random.default_rng(5))
    assert np.all(np.isfinite(r1.start)) and np.all(r1.start >= r1.arrival - 1e-12)
    np.testing.assert_array_equal(r1.start, r2.start)
    # a till never serves two customers at once
    for j in range(p.tills):
        m = r1.till == j
        st, en = r1.start[m], r1.start[m] + s[m]
        o = np.argsort(st)
        assert np.all(st[o][1:] >= en[o][:-1] - 1e-9)


def test_policy_ordering_at_high_load():
    # Literature: a pooled line beats separate lines on mean wait; random choice is worst.
    p = Params(duration=600, warmup=60)
    w = {k: _long_run(k, p, reps=15) for k in ("random", "shortest", "shared")}
    assert w["shared"] < w["shortest"] < w["random"]
