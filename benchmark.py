"""Chain against mesh, for growing networks and with broken links. Writes results.json."""

import json
from concurrent.futures import ProcessPoolExecutor

import numpy as np

from meshclock import chain, grid, synchronise, talk

SIDES = (5, 10, 20, 30)
SEEDS = 40


def sizes(side):
    n = side * side
    chained, meshed = [], []
    for seed in range(SEEDS):
        truth, links = grid(side, seed)
        x, var = synchronise(n, links)
        y, longer = chain(n, links)
        chained.append(y - truth)
        meshed.append(x - truth)
    rounds = next(r for r in range(1, 1000) if np.abs(talk(n, links, r) - x).max() < 0.01)
    far = n - 1  # the opposite corner
    return {
        "clocks": n,
        "chain_error": round(float(np.sqrt(np.mean(np.square(chained)))), 2),
        "mesh_error": round(float(np.sqrt(np.mean(np.square(meshed)))), 2),
        "chain_predicted": round(float(np.sqrt(longer.mean())), 2),
        "mesh_predicted": round(float(np.sqrt(var.mean())), 2),
        "corner_chain": round(float(np.sqrt(longer[far])), 2),
        "corner_mesh": round(float(np.sqrt(var[far])), 2),
        "rounds_to_agree": rounds,
    }


def spread(error):
    """How far the clocks disagree, however wrong clock 0 itself may be."""
    return float(np.abs(error - np.median(error)).mean())


def broken(share):
    out = {"broken_links": share, "chain": [], "mesh": [], "suspicious": []}
    for seed in range(SEEDS):
        truth, links = grid(20, seed, broken=share)
        out["chain"].append(spread(chain(400, links)[0] - truth))
        out["mesh"].append(spread(synchronise(400, links)[0] - truth))
        out["suspicious"].append(spread(synchronise(400, links, suspicious=True)[0] - truth))
    return {k: v if k == "broken_links" else round(float(np.mean(v)), 2) for k, v in out.items()}


if __name__ == "__main__":
    with ProcessPoolExecutor(6) as pool:
        first, second = pool.map(sizes, SIDES), pool.map(broken, (0.0, 0.05, 0.1, 0.2, 0.3))
        results = {"sizes": list(first), "broken": list(second)}
    for row in results["sizes"] + results["broken"]:
        print(row)
    with open("results.json", "w") as file:
        json.dump(results, file, indent=2)
