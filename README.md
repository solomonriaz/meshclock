# meshclock

[![tests](https://github.com/solomonriaz/meshclock/actions/workflows/tests.yml/badge.svg)](https://github.com/solomonriaz/meshclock/actions/workflows/tests.yml)

Agrees on the time in a network without a master clock. The usual way is to pass the time on from clock to clock, and the errors add up. This project uses all connections at once. With 900 clocks in a square, the typical error went down from 5.3 ms to 1.6 ms, and neighbours only ever talk to neighbours.

```python
import numpy as np

from meshclock import chain, grid, synchronise

truth, links = grid(side=20)  # 400 clocks, one comparison is off by 1 ms
for way in (chain, synchronise):
    offsets, variance = way(400, links)
    print(way.__name__, "worst clock:", np.abs(offsets - truth).max().round(1), "ms")
# chain worst clock: 11.5 ms
# synchronise worst clock: 4.8 ms
```

## Inspired by Anduril

In the [documentation of Lattice](https://developer.anduril.com/guides/entities/overview), every object on the map has a time at which it expires, and then it is deleted. Many devices write to that map, so they have to agree on what time it is. Reading that made me wonder how a network can do this when there is no server and no GPS.

This is an independent project. It is not affiliated with Anduril and uses nothing of theirs.

## How it works

1. `compare` takes one message there and back, as in [NTP](https://www.rfc-editor.org/rfc/rfc5905), and says how far two clocks are apart.
2. `link` puts many comparisons of two clocks together. It fits a line, since clocks also run at different speeds.
3. `synchronise` finds the offsets that fit all links best, with least squares.
4. `talk` gets to the same answer without a center. Every clock only uses numbers from its neighbours, round after round, and a sum over all clocks. This is the conjugate gradient method.

There is a nice picture behind step 3. Replace every link by a resistor, with its variance as the resistance. The uncertainty of a clock is then the resistance between it and clock 0. More paths mean less resistance, and a test checks this against the textbook value for a cube of resistors.

## Results

From `results.json`, written by `python benchmark.py`. Clocks in a square grid, each connected to its neighbours, 40 runs. Errors in milliseconds, if one comparison is off by 1 ms.

| Clocks | From clock to clock | All links at once | Predicted | Rounds of talking until all agree within 0.01 ms |
|---|---|---|---|---|
| 25 | 2.0 | **1.3** | 1.2 | 12 |
| 100 | 2.8 | **1.3** | 1.4 | 29 |
| 400 | 4.6 | **1.7** | 1.6 | 63 |
| 900 | 5.3 | **1.6** | 1.7 | 100 |

The error of the chain grows with the length of the way. The error of the mesh hardly grows at all.

### Broken links

Some links are off by a lot, for example because one direction is much slower. The table shows how far 400 clocks disagree on average, in milliseconds.

| Broken links | From clock to clock | All links at once | With `suspicious=True` |
|---|---|---|---|
| 0% | 2.8 | 0.7 | 0.7 |
| 5% | 32.8 | 8.5 | **1.2** |
| 10% | 45.2 | 12.4 | **2.5** |
| 20% | 66.6 | 17.9 | **9.0** |
| 30% | 83.1 | 21.0 | 16.7 |

The suspicious version finds links that contradict all others and leaves them out. This works for a few broken links. At 20% it already fails often, as a clock with four neighbours can easily have two bad ones.

## Run it

```
git clone https://github.com/solomonriaz/meshclock
cd meshclock
pip install -e ".[dev]"
pytest
python benchmark.py
```

## Limitations

- If a path is always slower in one direction, the clocks end up off by half of the difference. No exchange of messages can reveal that.
- `talk` needs a sum over all clocks in every round. In a real network that sum also has to be passed around.
- The clocks may drift, but only at a steady speed.

## License

MIT, for the code in this repository.
