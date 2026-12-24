import numpy as np
import pytest

from meshclock import Link, chain, compare, grid, link, synchronise, talk


def test_one_comparison():
    # Clock b is 5 ahead. The way there takes 2 and the way back 2.
    assert compare(sent=100, received=107, answered=110, back=107) == (5, 4)
    # With 3 there and 1 back it looks like 6. The error is half of the difference.
    assert compare(sent=100, received=108, answered=111, back=107) == (6, 4)


def test_a_line_through_comparisons():
    times = np.arange(0, 100, 5.0)
    found = link(3, 4, times, 3 + 2e-3 * times, at=200)
    assert found.offset == pytest.approx(3.4) and found.variance == pytest.approx(0, abs=1e-20)
    rng = np.random.default_rng(0)
    many = [link(0, 1, times, rng.normal(scale=0.5, size=20), at=150) for _ in range(4000)]
    assert np.var([x.offset for x in many]) == pytest.approx(
        np.mean([x.variance for x in many]), rel=0.1
    )
    with pytest.raises(ValueError):
        link(0, 1, [1, 2], [1, 2], at=0)


def test_from_raw_messages_to_one_time():
    """Clocks with their own offsets and drifts, messages with delays, and nothing else."""
    rng, side = np.random.default_rng(1), 5
    n, pairs, scaled = side**2, [(x.a, x.b) for x in grid(side)[1]], {"once": [], "twice": []}
    for _ in range(30):
        ahead, fast = rng.normal(scale=5, size=n), rng.normal(scale=5e-5, size=n)

        def clock(who, moment, ahead=ahead, fast=fast):
            return moment * (1 + fast[who]) + ahead[who]

        heard = {}
        for a, b in pairs:
            heard[a, b] = []
            for moment in range(0, 600, 20):
                there, back = 0.05 + rng.normal(0, 1e-3), 0.05 + rng.normal(0, 1e-3)
                moments = (
                    moment,
                    moment + there,
                    moment + there + 0.01,
                    moment + there + 0.01 + back,
                )
                read = [clock(who, m) for who, m in zip((a, b, b, a), moments)]
                heard[a, b].append((read[0], compare(*read)[0]))
        x = np.zeros(n)
        now = clock(0, 600)
        for found in scaled.values():
            links = []
            for (a, b), seen in heard.items():
                times, offsets = np.array(seen).T
                links.append(link(a, b, times - x[a], offsets, at=now))
            x, var = synchronise(n, links)
            truth = clock(np.arange(n), 600) - now
            found.append((x - truth)[1:] / np.sqrt(var[1:]))
    # Errors as large as promised have a standard deviation near 1. It takes the second pass.
    assert np.std(scaled["once"]) > 1.5 and 0.8 < np.std(scaled["twice"]) < 1.25


def test_the_uncertainty_is_the_resistance():
    ohm = [Link(0, 1, 0, 1.0), Link(1, 2, 0, 1.0), Link(0, 2, 0, 1.0)]
    # Two resistors in a row, next to a single one: 2 * 1 / (2 + 1).
    assert synchronise(3, ohm)[1][1:] == pytest.approx([2 / 3, 2 / 3])
    # The classic puzzle: a cube of 12 equal resistors, measured from one corner.
    cube = [Link(i, i | bit, 0, 1.0) for i in range(8) for bit in (1, 2, 4) if not i & bit]
    edge, side, corner = 7 / 12, 3 / 4, 5 / 6
    expected = [edge, edge, side, edge, side, side, corner]
    assert synchronise(8, cube)[1][1:] == pytest.approx(expected)
    twice = [Link(0, 1, 4, 1.0), Link(0, 1, 7, 2.0)]
    x, var = synchronise(2, twice)
    assert var[1] == pytest.approx(2 / 3) and x[1] == pytest.approx((4 * 1 + 7 * 0.5) / 1.5)


def test_the_promised_uncertainty_is_the_real_one():
    errors, along = [], []
    for seed in range(400):
        truth, links = grid(7, seed)
        x, var = synchronise(49, links)
        y, longer = chain(49, links)
        errors.append(x - truth)
        along.append(y - truth)
    assert np.var(errors, axis=0)[1:] == pytest.approx(var[1:], rel=0.3)
    assert np.var(along, axis=0)[1:] == pytest.approx(longer[1:], rel=0.3)
    assert (var[1:] < longer[1:]).all()


@pytest.mark.parametrize("side", [2, 5, 12])
def test_talking_to_neighbours_gives_the_same_answer(side):
    _, links = grid(side, 1)
    assert talk(side * side, links, 200) == pytest.approx(
        synchronise(side * side, links)[0], abs=1e-6
    )


def test_talking_uses_only_what_neighbours_say():
    """After r rounds a clock cannot know about anything more than r steps away, up to the two sums."""
    _, links = grid(9, 2)
    early = talk(81, links, 1)
    assert not np.allclose(early, synchronise(81, links)[0], atol=1)


def test_broken_links():
    plain, careful = [], []
    for seed in range(20):
        truth, links = grid(10, seed, broken=0.1)
        for found, how in ((plain, False), (careful, True)):
            error = synchronise(100, links, suspicious=how)[0] - truth
            found.append(np.abs(error - np.median(error)).mean())
    assert np.median(careful) < np.median(plain) / 4


def test_suspicion_costs_little_when_all_links_are_fine():
    plain, careful = [], []
    for seed in range(40):
        truth, links = grid(8, seed)
        plain.append(synchronise(64, links)[0] - truth)
        careful.append(synchronise(64, links, suspicious=True)[0] - truth)
    assert np.std(careful) < 1.05 * np.std(plain)


def test_an_island_is_noticed():
    with pytest.raises(ValueError, match="not connected"):
        synchronise(4, [Link(0, 1, 0, 1), Link(2, 3, 0, 1)])


def test_a_link_that_claims_to_be_perfect_is_refused():
    # Clocks that only count whole milliseconds can give the same answer every time.
    links = [link(0, 1, [0, 1, 2], [5, 5, 5], at=2), Link(1, 2, 1, 1.0)]
    for solve in (lambda: synchronise(3, links), lambda: talk(3, links, 10)):
        with pytest.raises(ValueError, match="variance"):
            solve()
