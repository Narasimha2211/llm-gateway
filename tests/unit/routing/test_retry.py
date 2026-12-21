from __future__ import annotations

import pytest

from gateway.routing.retry import Deadline, RetryPolicy, full_jitter, retry_delay

POLICY = RetryPolicy(max_attempts=4, base_delay_s=0.2, max_delay_s=1.0)


class Clock:
    def __init__(self) -> None:
        self.t = 100.0

    def __call__(self) -> float:
        return self.t


@pytest.mark.parametrize(("n", "cap"), [(0, 0.2), (1, 0.4), (2, 0.8), (3, 1.0), (10, 1.0)])
def test_full_jitter_cap_grows_exponentially_then_saturates(n: int, cap: float) -> None:
    assert full_jitter(n, POLICY, rand=lambda: 0.0) == 0.0
    assert full_jitter(n, POLICY, rand=lambda: 0.999999) == pytest.approx(cap, rel=1e-5)
    assert full_jitter(n, POLICY, rand=lambda: 0.5) == pytest.approx(cap / 2)


def test_full_jitter_with_real_rng_stays_in_bounds() -> None:
    for n in range(6):
        for _ in range(200):
            assert 0 <= full_jitter(n, POLICY) <= min(1.0, 0.2 * 2**n)


def test_no_retry_after_last_attempt() -> None:
    dl = Deadline(60)
    assert retry_delay(2, POLICY, dl, rand=lambda: 0.5) is not None
    assert retry_delay(3, POLICY, dl, rand=lambda: 0.5) is None  # attempt index 3 = 4th = last


def test_retry_after_is_honoured_exactly() -> None:
    assert retry_delay(0, POLICY, Deadline(60), retry_after_s=0.75, rand=lambda: 0.0) == 0.75


def test_long_retry_after_means_fall_back_now() -> None:
    assert retry_delay(0, POLICY, Deadline(60), retry_after_s=30) is None


def test_delay_never_outlives_deadline() -> None:
    clock = Clock()
    dl = Deadline(0.5, clock=clock)
    assert retry_delay(2, POLICY, dl, rand=lambda: 0.5) == pytest.approx(0.4)  # fits in 0.5s
    assert retry_delay(2, POLICY, dl, rand=lambda: 0.7) is None  # 0.56s would outlive the deadline
    assert retry_delay(0, POLICY, dl, rand=lambda: 0.5) == pytest.approx(0.1)
    clock.t += 0.45
    assert retry_delay(0, POLICY, dl, rand=lambda: 0.5) is None  # 0.1s wanted, 0.05s left


def test_deadline() -> None:
    clock = Clock()
    dl = Deadline(2, clock=clock)
    assert dl.remaining() == 2 and not dl.expired
    clock.t += 2.5
    assert dl.remaining() == 0 and dl.expired
