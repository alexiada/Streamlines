# Streamline-connected boundary conditions for imposing velocity gradients in SPH

Code of the paper:

> Alexiadis, *Streamline-connected boundary conditions for imposing velocity gradients in SPH* (2027).

A constant or time-dependent velocity gradient **L** is imposed on a fluid in a fixed domain. A particle that leaves the domain returns along its own streamline. All section, equation, figure and table numbers below refer to the paper.

## Installation

Python 3 with

    pip install numpy scipy matplotlib numba jupyter

The solvers use all the cores given by the setting `threads`. They are compiled by Numba at the first run, which takes about a minute.

## Contents

| Folder | Case | How to run it |
|---|---|---|
| `2D/square`, `2D/circle` | constant **L** in two dimensions (illustration of the method, not in Section 3) | notebook |
| `3D/cube` | constant **L** in a cube (Sections 3.1 to 3.6 and 3.8) | notebook |
| `3D/sphere` | constant **L** in a spherical domain (Sections 3.7 and 3.8) | notebook |
| `3D/time_dependent/cube`, `3D/time_dependent/sphere` | time-dependent **L**, without and with the force of Eq. (12) (Section 3.9) | notebook |
| `3D/central_object/steady` | fixed sphere in shear, extension and rotation (Section 3.10) | `run.py` |
| `3D/central_object/oscillating` | fixed sphere in an oscillating shear (Section 3.11) | `run.py` |

Each folder works on its own. `sph_solver_*.py` is the solver and `sph_prepost_*.py` contains the checks, plots and videos. The notebooks explain the method and the settings, and are saved without output.

In the central object folders, `outer_solver.py` is the solver of the empty spherical domain (the same file as in `3D/sphere` or `3D/time_dependent/sphere`), and `sphere_solver.py` adds the fixed sphere.

## Simulations of the paper

The notebooks have a lower resolution, to run in a few minutes. For the reference configuration of Table 1, change in `3D/cube`:

```python
n = 32
k = 2*h
steps = int(10/dt)       # end time 10, in every flow
save_every = steps//100
```

The general flow of the paper is tilted (Eqs. 14 and 15):

```python
c, s = np.cos, np.sin
a, b, g = np.radians([30, 20, 10])
R = (np.array([[c(g), -s(g), 0], [s(g), c(g), 0], [0, 0, 1]])
     @ np.array([[c(b), 0, s(b)], [0, 1, 0], [-s(b), 0, c(b)]])
     @ np.array([[1, 0, 0], [0, c(a), -s(a)], [0, s(a), c(a)]]))
grad_u = R @ np.array([[0.4, 1.2, 0.], [0.2, -0.4, 0.], [0., 0., 0.]]) @ R.T
```

Sections 3.2 to 3.8 use this flow and change one setting:

| Section | Setting |
|---|---|
| 3.2 Boundary band | `k` from `0` to `3*h` |
| 3.2 Without images | in `sph_solver_3d.py`, comment out the line `find_images(...)` in `_run` |
| 3.3 Shifting | `A_shift = 0, 1, 2.5, 5` |
| 3.4 Density | `density`, `gradient`, `delta` |
| 3.5 Resolution | `n` from 16 to 48 |
| 3.6 Reynolds number | `Re = 5, 14.4, 50` |
| 3.7 Spherical domain | notebook in `3D/sphere`, with the changes above |
| 3.8 Long runs | end time 30 |

For Section 3.9, use `n = 32` and `k = 2*h` in the notebooks of `3D/time_dependent`.

## Fixed sphere

    cd 3D/central_object/steady
    python run.py shear            # or extension, rotation, all

    cd 3D/central_object/oscillating
    python run.py Wo1              # or Wo2, Wo3, all

All the settings are at the top of `run.py` and are those of the paper (Table 5). The results are written in the folder `results`, and `validation.ipynb` compares them with the theory.

With `n = 90` there are about 368,000 particles, and each steady case took about one hour with 24 threads. For a quick test, set `n = 40` in `run.py`. The errors are then larger.
