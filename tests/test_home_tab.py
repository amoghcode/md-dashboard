from home_tab import _duration, estimate_remaining


def test_durations_carry_units():
    assert _duration(42) == "42s"
    assert _duration(150) == "2m 30s"
    assert _duration(3900) == "1h 05m"


def test_no_estimate_until_progress_is_meaningful():
    assert estimate_remaining([], 100) is None
    assert estimate_remaining([(0, 0.01), (60, 0.02)], 60) is None      # below 3 %
    assert estimate_remaining([(0, 0.10), (10, 0.12)], 10) is None      # under 30 s of data


def test_estimate_follows_recent_rate_not_whole_run_average():
    # Fast start (0 -> 30 % in 2 min), then 1 % per minute for the last 10 minutes.
    samples = [(0, 0.0), (120, 0.30)] + [(120 + 60 * i, 0.30 + 0.01 * i) for i in range(1, 11)]
    now = samples[-1][0]
    remaining = estimate_remaining(samples, now)
    # 60 % left at 1 %/min -> about 60 minutes (the whole-run average would say ~18 min).
    assert 55 * 60 < remaining < 65 * 60
