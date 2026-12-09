#!/usr/bin/env python3
"""Post-competition analysis of the Kaggle evaluation set (standard library only).

Commands:
  stats NAME=FILE...          distribution statistics of 400-pixel CSV files, as CSV on stdout
  perturb IN OUT [SEED]       labelled stress set: shift sigma 0.9 px, scale 0.85-1.15,
                              rotation up to 12 degrees and sparse noise (seed 7 by default)
"""

import math
import random
import sys

SIDE = 20
CENTRE = 9.85  # mean centre of mass of dataset.csv, in pixels


def load(path):
    with open(path, encoding="utf-8") as lines:
        return [[min(1.0, max(0.0, float(v))) for v in line.split(",")] for line in lines if line.strip()]


def load_raw(path):
    with open(path, encoding="utf-8") as lines:
        return [[float(v) for v in line.split(",")] for line in lines if line.strip()]


def save(rows, path):
    with open(path, "w", encoding="utf-8") as out:
        out.writelines(",".join(f"{v:.6f}" for v in row) + "\n" for row in rows)


def moments(img):
    mass = sum(img)
    cy = sum(v * (i // SIDE) for i, v in enumerate(img)) / mass
    cx = sum(v * (i % SIDE) for i, v in enumerate(img)) / mass
    r2 = sum(v * ((i // SIDE - cy) ** 2 + (i % SIDE - cx) ** 2) for i, v in enumerate(img)) / mass
    return mass, cy, cx, math.sqrt(r2)


def warp(img, cy, cx, scale, angle=0.0):
    """Bilinear affine warp that maps (cy, cx) of the input to the grid centre."""
    out = [0.0] * (SIDE * SIDE)
    ca, sa = math.cos(angle), math.sin(angle)
    for r in range(SIDE):
        for c in range(SIDE):
            dy, dx = (r - CENTRE) / scale, (c - CENTRE) / scale
            y, x = cy + ca * dy - sa * dx, cx + sa * dy + ca * dx
            y0, x0 = math.floor(y), math.floor(x)
            fy, fx = y - y0, x - x0
            total = 0.0
            for yy, wy in ((y0, 1 - fy), (y0 + 1, fy)):
                for xx, wx in ((x0, 1 - fx), (x0 + 1, fx)):
                    if 0 <= yy < SIDE and 0 <= xx < SIDE:
                        total += wy * wx * img[yy * SIDE + xx]
            out[r * SIDE + c] = total
    return out


def mean_std(values):
    mean = sum(values) / len(values)
    return mean, math.sqrt(sum((v - mean) ** 2 for v in values) / len(values))


def stats(named_paths):
    print("set,images,min,max,outside_0_1,mass_mean,mass_std,"
          "centre_y_std,centre_x_std,radius_mean,radius_std")
    for item in named_paths:
        name, path = item.split("=", 1)
        raw = load_raw(path)
        values = [v for row in raw for v in row]
        outside = sum(1 for v in values if v < 0 or v > 1) / len(values)
        rows = [[min(1.0, max(0.0, v)) for v in row] for row in raw]
        m = [moments(row) for row in rows if sum(row) > 0]
        mass, cy, cx, radius = zip(*m)
        print(f"{name},{len(raw)},{min(values):.3f},{max(values):.3f},{outside:.4f},"
              f"{mean_std(mass)[0]:.2f},{mean_std(mass)[1]:.2f},{mean_std(cy)[1]:.3f},"
              f"{mean_std(cx)[1]:.3f},{mean_std(radius)[0]:.3f},{mean_std(radius)[1]:.3f}")


def perturb(src, dst, seed=7):
    rng = random.Random(seed)
    out = []
    for img in load(src):
        _, cy, cx, _ = moments(img)
        warped = warp(img, cy + rng.gauss(0, 0.9), cx + rng.gauss(0, 0.9),
                      rng.uniform(0.85, 1.15), math.radians(rng.uniform(-12, 12)))
        out.append([min(1.0, max(0.0, v + (rng.random() < 0.03) * rng.random() * 0.5))
                    for v in warped])
    save(out, dst)


def main(args):
    if not args:
        sys.exit(__doc__)
    command, rest = args[0], args[1:]
    if command == "stats":
        stats(rest)
    elif command == "perturb":
        perturb(rest[0], rest[1], int(rest[2]) if len(rest) > 2 else 7)
    else:
        sys.exit(__doc__)


if __name__ == "__main__":
    main(sys.argv[1:])
