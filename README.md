# Conservation laws of lattice gas automata on graphs

Moses Boudourides, Northwestern University

![A gas fills a void in a closed box, for two lattice gases](gas_void.gif)

A gas fills a circular void in a closed box. Brightness is particle density.

- **Left, HPP (Hardy, Pomeau and de Pazzis):** square lattice, only head-on pairs of particles scatter. The wave turns squarish.
- **Right, FHP (Frisch, Hasslacher and Pomeau):** triangular lattice, head-on pairs and symmetric triples scatter. The wave stays nearly round.

The difference in the shape of the wave comes mainly from the symmetry of the two lattices.

## The question

Lattice gases conserve mass and momentum, but many of them also conserve further, unphysical quantities. This project asks which properties of an arbitrary graph determine these spurious invariants.

![Particles scatter, yet every line keeps its momentum](line_momentum.gif)

In this example the graph is 4-regular and made of five circles. Each circle is one closed straight-ahead line. Two particles that meet head-on leave along the other circle, and in every other case particles go straight. The number of particles on each line changes, but the momentum of each line (particles moving one way minus particles moving the other way) is constant.

## Files

| File | Purpose |
|---|---|
| `gas_void.c` | simulation of the HPP and FHP gases |
| `make_gas_animation.py` | compiles and runs `gas_void.c`, writes `gas_void.gif` |
| `make_animation.py` | writes `line_momentum.gif` |

## Reproduce

Requires a C compiler, `ffmpeg`, and Python with `numpy` and `cairocffi`.

```
python make_gas_animation.py
python make_animation.py
```
