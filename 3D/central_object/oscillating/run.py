"""Fixed sphere in an oscillating shear, with the force of Eq. (12) (Section 3.11).

    python run.py Wo1          (or Wo2, Wo3, all)
    python run.py Wo1 --threads 8

The results are written in results/<case>. validation.ipynb compares them with the theory (Figures 19 and 20).
"""
import argparse, math, os

# ---- Settings (dimensionless). The solver uses them exactly as given. ----
H        = 1.                # diameter of the spherical domain
D        = 0.4*H             # diameter of the fixed sphere
n        = 90                # particles across the domain: 90 in the paper, 40 for a quick test
rate     = 1.                # size of the velocity gradient (largest value)
Re_a     = 0.072             # Reynolds number of the fixed sphere, rate*(D/2)^2/nu
rho0     = 1.                # density
c0       = 22*rate*H         # speed of sound

dx = H/n                     # particle spacing
h  = 1.5*dx                  # smoothing length (the kernel reaches 2h)
nu = rate*(D/2)**2/Re_a      # kinematic viscosity
A  = 5                       # shifting strength (Eq. 10)

common = dict(
    H=H, D=D, n=n, rho0=rho0, nu=nu, h=h, c0=c0,
    solid_layers=3,                                 # layers of frozen particles, dx apart (2h thick)
    k=2*h,                                          # thickness of the boundary band
    band_density='computed', reentry_density='rho0',# Section 2.7
    density='continuity', gradient='corrected', det_guard=0.1, delta=0.1,
    D_shift=A*h*rate*H/2, shift_every=5, shift_density=True,
    skin=0.1*h, rebuild_at=0.4, max_neighbours=200, # neighbour list, radius 2.1h
    search_step=0.5*dx, search_length=6*H, search_time=1e4/rate, bisections=24, exp_substep=0.25, exp_terms=6,
    limit_viscosity=0.05, limit_sound=0.2,          # the solver stops if dt is above these limits
    profile_points=60,                              # points of the velocity profile on each line
    timing=True)
dt = min(0.05*h**2/nu, 0.2*h/c0)                    # timestep

# Womersley number, periods simulated, and periods left out of the comparison (start of the motion)
cases = {}
for Wo, periods, left_out in ((1., 3, 1), (2., 6, 2), (3., 10, 4)):
    omega = nu*(Wo/(D/2))**2
    steps = math.ceil(periods*2*math.pi/omega/dt)
    cases[f'Wo{Wo:.0f}'] = dict(common, name=f'Wo{Wo:.0f}', grad_u=[[0., 1., 0.], [0., 0., 0.], [0., 0., 0.]], rate=rate,
                                Wo=Wo, omega=omega, periods=periods, fit_from_period=left_out,
                                force=True,         # False: without the force of Eq. (12)
                                dt=dt, steps=steps, end_time=dt*steps)
output = dict(field_every_steps=5000,               # steps between two saved fields (positions, velocities, densities)
              diagnostic_every_steps=50,            # steps between two saved values of the torque
              snapshots_per_npz=4)

if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('case', nargs='+', choices=list(cases) + ['all'])
    parser.add_argument('--threads', type=int, default=os.cpu_count(), help='default: all')
    a = parser.parse_args()
    os.environ['NUMBA_NUM_THREADS'] = str(a.threads)
    from sphere_solver import run_to_disk
    for name in cases if 'all' in a.case else a.case:
        run_to_disk(dict(cases[name], threads=a.threads), f'results/{name}', output)
