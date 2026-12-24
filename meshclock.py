"""Agree on the time in a network that has no master clock.

Every clock is off by some amount and runs a little fast or slow. Two neighbours can compare their
clocks by sending a message back and forth. Passing the time along a chain adds the error of every
comparison on the way. Using all comparisons at once is much better, because in a mesh there are many
ways from one clock to another, and their errors partly cancel.

How much better is known exactly: replace every link by a resistor. The remaining uncertainty between
two clocks is the electrical resistance between them (Karp, Elson, Papadimitriou, Shenker, 2003).
"""

from __future__ import annotations

from collections import defaultdict, deque
from collections.abc import Sequence
from typing import NamedTuple

import numpy as np


class Link(NamedTuple):
    a: int
    b: int
    offset: float  # clock b minus clock a, as measured
    variance: float


def compare(sent: float, received: float, answered: float, back: float) -> tuple[float, float]:
    """One message there and back, as in NTP. `sent` and `back` are read from clock a, the other two
    from clock b. Returns b minus a, and the time spent on the way.

    A path that is slower in one direction shifts the result by half of the difference. No exchange
    of messages can reveal that.
    """
    return ((received - sent) + (answered - back)) / 2, (back - sent) - (answered - received)


def link(a: int, b: int, times: Sequence[float], offsets: Sequence[float], at: float) -> Link:
    """Many comparisons of two clocks that drift apart, as one offset for the moment `at`. The
    uncertainty grows with the distance between `at` and the time of the comparisons.

    `times` and `at` have to mean the same moment on every link. If they are read from clocks that
    are seconds apart, synchronise twice: the first answer corrects the times for the second.
    """
    t, y = np.asarray(times, float), np.asarray(offsets, float)
    if len(t) < 3:
        raise ValueError("a line needs at least three comparisons")
    middle, spread = t.mean(), ((t - t.mean()) ** 2).sum()
    drift = (t - middle) @ y / spread
    rest = y - y.mean() - drift * (t - middle)
    noise = rest @ rest / (len(t) - 2)
    offset = y.mean() + drift * (at - middle)
    return Link(a, b, float(offset), float(noise * (1 / len(t) + (at - middle) ** 2 / spread)))


def _laplacian(n: int, a: np.ndarray, b: np.ndarray, weight: np.ndarray) -> np.ndarray:
    matrix = np.zeros((n, n))
    np.add.at(matrix, (a, a), weight)
    np.add.at(matrix, (b, b), weight)
    np.add.at(matrix, (a, b), -weight)
    np.add.at(matrix, (b, a), -weight)
    return matrix


def _columns(links: Sequence[Link]) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    if any(not x.variance > 0 for x in links):
        raise ValueError(
            "every link needs a variance above 0, at least the precision of the clocks"
        )
    a, b = np.array([x.a for x in links]), np.array([x.b for x in links])
    return a, b, np.array([x.offset for x in links]), 1 / np.array([x.variance for x in links])


def synchronise(n: int, links: Sequence[Link], suspicious: bool = False) -> tuple[np.ndarray, np.ndarray]:  # fmt: skip
    """The offsets that fit all comparisons best, with clock 0 as zero, and the variance of each.

    With `suspicious`, a few broken links do little harm. A first pass looks for the smallest sum of
    absolute errors, which one large error cannot dominate. Links that are more than 4 standard
    deviations off are then left out, unless the network would fall apart without them.
    """
    a, b, y, weight = _columns(links)
    if _reached(n, a, b) < n:
        raise ValueError("some clocks are not connected to clock 0")

    def solve(weight: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        right = np.zeros(n)
        np.add.at(right, b, weight * y)
        np.add.at(right, a, -weight * y)
        x = np.zeros(n)
        x[1:] = np.linalg.solve(_laplacian(n, a, b, weight)[1:, 1:], right[1:])
        return x, np.abs(y - (x[b] - x[a]))

    x, off = solve(weight)
    if suspicious:
        size = np.sqrt(weight)
        for _ in range(100):
            before = x
            x, off = solve(size / np.maximum(off * size, 1e-3))
            if np.abs(x - before).max() * size.max() < 1e-3:
                break
        good = off * size < 4
        if _reached(n, a[good], b[good]) == n:
            weight = np.where(good, weight, 0)
            x, _ = solve(weight)
    variance = np.zeros(n)
    variance[1:] = np.diag(np.linalg.inv(_laplacian(n, a, b, weight)[1:, 1:]))
    return x, variance


def _reached(n: int, a: np.ndarray, b: np.ndarray) -> int:
    """How many clocks have a way to clock 0."""
    near = defaultdict(list)
    for i, j in zip(a.tolist(), b.tolist()):
        near[i].append(j)
        near[j].append(i)
    seen, stack = {0}, [0]
    while stack:
        for other in near[stack.pop()]:
            if other not in seen:
                seen.add(other)
                stack.append(other)
    return len(seen)


def chain(n: int, links: Sequence[Link]) -> tuple[np.ndarray, np.ndarray]:
    """The usual way: every clock takes the time from the neighbour that is closest to clock 0."""
    near: dict[int, list[tuple[int, float, float]]] = defaultdict(list)
    for a, b, offset, variance in links:
        near[a].append((b, offset, variance))
        near[b].append((a, -offset, variance))
    x, var = np.full(n, np.nan), np.full(n, np.nan)
    x[0] = var[0] = 0
    queue = deque([0])
    while queue:
        at = queue.popleft()
        for other, offset, variance in near[at]:
            if np.isnan(x[other]):
                x[other], var[other] = x[at] + offset, var[at] + variance
                queue.append(other)
    return x, var


def talk(n: int, links: Sequence[Link], rounds: int) -> np.ndarray:
    """The same answer as `synchronise`, found without anyone seeing the whole network. In every round
    each clock hears its neighbours' current guesses and moves towards their weighted average.

    Plain averaging needs a number of rounds that grows with the square of the network's width. This
    is the conjugate gradient method, which needs about the width. It uses two sums over the whole
    network per round, which can be collected along any tree.
    """
    a, b, y, weight = _columns(links)

    def flow(x: np.ndarray) -> np.ndarray:  # what each clock works out from its own links
        out, pull = np.zeros(n), weight * (x[b] - x[a])
        np.add.at(out, b, pull)
        np.add.at(out, a, -pull)
        return out

    degree = np.zeros(n)
    np.add.at(degree, a, weight)
    np.add.at(degree, b, weight)
    x, rest = np.zeros(n), np.zeros(n)
    np.add.at(rest, b, weight * y)
    np.add.at(rest, a, -weight * y)
    z = rest / degree
    way, size = z.copy(), rest @ z
    enough = 1e-24 * size
    for _ in range(rounds):
        if size <= enough:
            break
        push = flow(way)
        step = size / (way @ push)
        x, rest = x + step * way, rest - step * push
        z = rest / degree
        size, old = rest @ z, size
        way = z + size / old * way
    return x - x[0]


def grid(side: int, seed: int = 0, noise: float = 1.0, broken: float = 0.0) -> tuple[np.ndarray, list[Link]]:  # fmt: skip
    """A square of clocks, each compared with its direct neighbours. Returns the true offsets too.
    A share of the links can be broken, and off by up to 100 times the noise."""
    rng = np.random.default_rng(seed)
    truth = rng.normal(scale=1000, size=side * side)
    truth -= truth[0]
    links = []
    for i in range(side * side):
        for j in ([i + 1] if (i + 1) % side else []) + (
            [i + side] if i + side < side * side else []
        ):
            error = rng.normal(scale=noise)
            if rng.random() < broken:
                error = rng.uniform(-100, 100) * noise
            links.append(Link(i, j, truth[j] - truth[i] + error, noise**2))
    return truth, links
