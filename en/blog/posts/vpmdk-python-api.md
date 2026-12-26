---
date:
  created: 2026-12-18
  updated: 2026-12-26
slug: vpmdk-python-api
description: >-
  Switch machine-learning potentials in ASE through one VPMDK BackendConfig object. CHGNet and
  MACE on Si, Al, MgO and NaCl: lattice constants within −0.28 % to +1.30 % of experiment.
categories:
  - VPMDK
translation: /ja/blog/vpmdk-python-api/
about_software:
  - name: VPMDK
    repo: https://github.com/klxuyfk/VPMDK
    programmingLanguage: Python
    license: https://spdx.org/licenses/BSD-3-Clause
faq:
  - q: Should I use the Python API or the command line?
    a: Use the Python API if you already work with ase.Atoms. If you already have VASP folders, or the next tool reads VASP files (phonopy, the VTST scripts), the command line is quicker. Go into the folder and type vpmdk.
  - q: Does the calculator from VPMDK give the same numbers as the package's own ASE calculator?
    a: In a check for this post, yes. Single-point energies of Si, Al, MgO and NaCl from vpmdk.get_calculator agreed to all eight printed decimals with MACECalculator and with CHGNetCalculator used directly.
  - q: Does the Python API write OUTCAR or vasprun.xml?
    a: No. single_point, relax and md return Python objects and write no VASP files by default. Attach VaspCompatObserver with an enabled VaspCompatConfig if you want them.
  - q: Can I use the calculator in my own ASE code?
    a: Yes. vpmdk.get_calculator(BackendConfig(...)) returns an ordinary ASE calculator that you can attach to any Atoms object.
  - q: How do I see which backends are installed?
    a: vpmdk.list_backends() lists every backend with its default model and whether its package can be imported in the current environment.
---

# Compare ML potentials in ASE with one config object (VPMDK)

If you work in ASE and want to compare several machine-learning potentials (MLPs), you first
have to write model-loading code for each package, because each one loads its model and builds
its calculator differently. [VPMDK](https://github.com/klxuyfk/VPMDK)'s Python API puts those
differences behind one object, `BackendConfig`: change `mlp=` (and `model=` where the package needs
a model file) and the same `relax`, `single_point` or `md` call runs with another potential. In this
post CHGNet and MACE-MPA-0 each relax Si, Al, MgO and NaCl with a variable cell. All eight runs
converge in 0.1 to 1.0 s each on a GPU and 0.1 to 0.7 s on two CPU cores, and the lattice constants fall within −0.28 % to +1.30 % of
experiment. If you already have VASP folders, or the next tool reads VASP files (phonopy, the VTST
scripts), the `vpmdk` command line is the shorter route and needs no Python.

<!-- more -->

*Applies to VPMDK @VPMDK_RELEASE@ and later. The versions and the machine are listed under
[Tested environment](#env).*

## Who is this for, and what will you have at the end?

- **If you use ASE already,** skip to [the first example](#how-do-i-switch-potentials-in-ase-without-rewriting-my-script).
- **If you know a little Python but not ASE,** the [background](#background-in-two-minutes) explains
  the three ASE ideas the code needs.

At the end you will have a script that relaxes four crystals with two potentials and prints a
comparison table, and a pattern for adding more potentials or your own structures.

## Background in two minutes

**What is an MLP, and which ones are compared here?** A machine-learning interatomic potential is
a model trained on DFT calculations; it predicts energies, forces and stress from the atom
positions without solving the electronic structure. CHGNet and MACE-MPA-0 are two *universal*
potentials, trained on DFT data for many materials and usable without fitting. Each comes as its
own Python package with its own way of loading a model.

**Three ASE ideas.** ASE (the Atomic Simulation Environment) is a Python library for atomistic
simulation.

- An `Atoms` object holds a structure; `bulk("Si", "diamond", a=5.43, cubic=True)` builds the
  8-atom cubic cell of silicon with a lattice constant of 5.43 Å.
- A *calculator* attached to `atoms.calc` computes energies and forces; every MLP package provides
  one.
- `atoms.copy()` makes an independent copy, so relaxing the copy leaves the original unchanged.

**Where does VPMDK fit?**

```text
your script ──> vpmdk.BackendConfig(mlp="MACE", model=...) ──> vpmdk.relax / single_point / md
                                                               │
                                     package's ASE calculator (mace, chgnet, …) ──> results as Python objects
```

## Step 0: install

```bash
pip install vpmdk chgnet mace-torch
curl -LO https://github.com/ACEsuit/mace-foundations/releases/download/mace_mpa_0/mace-mpa-0-medium.model
```

CHGNet ships its model inside the package; MACE-MPA-0 is the file downloaded above. Both packages
shared one environment here (versions under [Tested environment](#env)).

**What you need**

- VPMDK and the packages of the potentials you want to compare (here CHGNet and MACE) in one
  Python environment. Packages can require different PyTorch versions and refuse to share an
  environment; in that case run the same script in each environment and put the results side by
  side.
- For what VPMDK is, see the [introduction to VPMDK](vpmdk-introduction.md).

## How do I switch potentials in ASE without rewriting my script?

Describe the potential once with `BackendConfig` and pass it to the function you need:

```python
from ase.build import bulk
import vpmdk

atoms = bulk("Si", "diamond", a=5.43, cubic=True)

chgnet = vpmdk.BackendConfig(mlp="CHGNET", device="cpu")
mace = vpmdk.BackendConfig(mlp="MACE", model="/path/to/mace-mpa-0-medium.model", device="cpu")

for backend in (chgnet, mace):
    result = vpmdk.relax(atoms.copy(), backend, relax_cell=True, fmax=0.005)
    print(backend.mlp, result.atoms.cell.lengths()[0], result.potential_energy)
```

`mlp` takes the same names as `MLP=` in a `BCAR` file, `model` a checkpoint path or a named
model, and `device` is `cpu` or `cuda` (left out, it is detected). `relax` with `relax_cell=True`
uses ASE's BFGS optimiser on the atoms and the cell together (through ASE's `UnitCellFilter`) and
stops when the largest force, including the stress converted to force units, is below `fmax`
(eV/Å).

## What does the API provide?

| Call | Returns |
|---|---|
| `vpmdk.get_calculator(backend)` | an ASE calculator for your own code |
| `vpmdk.single_point(atoms, backend)` | energy, forces and stress |
| `vpmdk.relax(atoms, backend, relax_cell=..., fmax=..., steps=...)` | the relaxed structure, the steps taken and whether it converged |
| `vpmdk.md(atoms, backend, temperature=..., steps=...)` | a trajectory |
| `vpmdk.list_backends()` | every backend, its default model and whether it can be imported |

The results are plain objects (`potential_energy`, `forces`, `stress`, `atoms`, `steps`,
`converged`). No `OUTCAR` or `vasprun.xml` is written unless you ask for it. This post runs
`relax` and `single_point`; `md` is listed for completeness.
By default `md` runs without a thermostat (NVE): `temperature` only sets the initial velocities,
so choose a thermostat with `thermostat` if you need to hold that temperature. From VPMDK 0.6.2
on, `md` keeps nonzero velocities already on the structure instead of drawing new ones; pass
`initialize_velocities=True` to draw them at every call, as 0.6.1 and earlier did.

## Example: CHGNet and MACE on four crystals

The script relaxes Si, Al, MgO and NaCl with both potentials (cell included, `fmax = 0.005` eV/Å)
and compares the conventional lattice constant with room-temperature experiment.

| Crystal | Potential | a (Å) | Experiment (Å) | Deviation | Steps | GPU (s) | two CPU cores (s) |
|---|---|---|---|---|---|---|---|
| Si | CHGNet | 5.461 | 5.431 | +0.55 % | 5 | 0.8 | 0.2 |
| Al | CHGNet | 4.044 | 4.050 | −0.14 % | 3 | 0.1 | 0.1 |
| MgO | CHGNet | 4.256 | 4.212 | +1.05 % | 4 | 0.3 | 0.4 |
| NaCl | CHGNet | 5.695 | 5.640 | +0.97 % | 4 | 0.2 | 0.1 |
| Si | MACE-MPA-0 | 5.467 | 5.431 | +0.67 % | 4 | 1.0 | 0.7 |
| Al | MACE-MPA-0 | 4.039 | 4.050 | −0.28 % | 3 | 0.7 | 0.3 |
| MgO | MACE-MPA-0 | 4.256 | 4.212 | +1.05 % | 4 | 0.9 | 0.7 |
| NaCl | MACE-MPA-0 | 5.713 | 5.640 | +1.30 % | 4 | 0.3 | 0.5 |

All eight relaxations converged. The deviations were computed from the unrounded lattice
constants, so a few differ in the last digit from what the rounded values give. The two MgO values
are not identical: 4.2561 Å (CHGNet) and 4.2564 Å (MACE-MPA-0). Three of the four crystals come out
larger than the room-temperature experiment and Al slightly smaller. The experimental values
include thermal expansion and zero-point vibrations, which a static calculation lacks; for soft
crystals such as NaCl these effects are not small, so the deviations in the table are not a measure
of the potentials' accuracy. This post did not run DFT on the same crystals, so it cannot say how much of each deviation
comes from the potential and how much from the PBE data it was trained on. The two potentials differ from each other by at most
0.018 Å (NaCl). These are four simple crystals; for surfaces, defects or molecules, check the
difference on your own system.

The times are those of each `vpmdk.relax` call, on a GPU (NVIDIA TITAN V, `device="cuda"`) and on
two CPU cores; they include building the calculator (the log shows the model being set up again for
every call) but not the Python imports. These small cells converge in three to five steps, so the
potential is called only a few times and most of the time is setting up the model on every call;
the GPU therefore does not help. The GPU and the CPU give the same lattice constants and step counts
to the digits in the table. The times say little about larger or less symmetric structures.
The times were measured on an otherwise idle machine; treat them as reference figures, which depend on the hardware.

**Is the VPMDK calculator the same as the package's own?** In a separate check, single-point
energies of the four crystals from `vpmdk.get_calculator` agreed to all eight printed decimals with
`MACECalculator` and `CHGNetCalculator` used directly (for example −43.29905851 eV for the Si cell
with MACE-MPA-0).

## The script

This is the script that produced the lattice constants and step counts in the table; only the model path is shortened. The times come from the same call, repeated five times with the shortest kept. For the GPU column,
`device="cpu"` was changed to `device="cuda"`:

```python
import time
from ase.build import bulk
import vpmdk

MACE_MODEL = "/path/to/mace-mpa-0-medium.model"
structures = {
    "Si": bulk("Si", "diamond", a=5.43, cubic=True),
    "Al": bulk("Al", "fcc", a=4.05, cubic=True),
    "MgO": bulk("MgO", "rocksalt", a=4.21, cubic=True),
    "NaCl": bulk("NaCl", "rocksalt", a=5.64, cubic=True),
}
experiment = {"Si": 5.431, "Al": 4.050, "MgO": 4.212, "NaCl": 5.640}  # room temperature, conventional cell (Å)
backends = {
    "CHGNet": vpmdk.BackendConfig(mlp="CHGNET", device="cpu"),
    "MACE-MPA-0": vpmdk.BackendConfig(mlp="MACE", model=MACE_MODEL, device="cpu"),
}
print("available:", [s.name for s in vpmdk.list_backends() if s.available])
print(f"{'structure':8s} {'backend':12s} {'a (Å)':>8s} {'exp (Å)':>8s} {'dev %':>6s} {'steps':>5s} {'E/atom (eV)':>12s} {'time (s)':>8s}")
for bname, cfg in backends.items():
    for sname, atoms in structures.items():
        t0 = time.time()
        res = vpmdk.relax(atoms.copy(), cfg, relax_cell=True, fmax=0.005, steps=300)
        dt = time.time() - t0
        a = res.atoms.cell.lengths()[0]
        print(f"{sname:8s} {bname:12s} {a:8.4f} {experiment[sname]:8.3f} {100*(a/experiment[sname]-1):6.2f} conv={res.converged} "
              f"{len(res.steps):5d} {res.potential_energy/len(res.atoms):12.4f} {dt:8.1f}", flush=True)
```

**What you should see.** Between PyTorch warnings and setup lines such as `CHGNet v0.3.0 initialized
with 412,525 parameters`, the run printed:

```text
available: ['CHGNET', 'MACE']
structure backend         a (Å)  exp (Å)  dev % steps  E/atom (eV) time (s)
Si       CHGNet         5.4610    5.431   0.55 conv=True     5      -5.3138      0.3
Al       CHGNet         4.0442    4.050  -0.14 conv=True     3      -3.6644      0.1
MgO      CHGNet         4.2561    4.212   1.05 conv=True     4      -6.3139      0.8
NaCl     CHGNet         5.6949    5.640   0.97 conv=True     4      -3.6680      0.2
Si       MACE-MPA-0     5.4674    5.431   0.67 conv=True     4      -5.4147      0.9
Al       MACE-MPA-0     4.0386    4.050  -0.28 conv=True     3      -3.7400      0.4
MgO      MACE-MPA-0     4.2564    4.212   1.05 conv=True     4      -5.9801      0.9
NaCl     MACE-MPA-0     5.7133    5.640   1.30 conv=True     4      -3.3865      1.0
```

`conv=True` is the `converged` flag of each relaxation. The energies per atom of the two potentials
differ by up to 0.33 eV (MgO); compare energy differences computed with one potential, not absolute
energies across potentials.
This output is from a separate run on two CPU cores, so its time column differs from the table by
up to a factor of two (MgO with CHGNet, NaCl with MACE-MPA-0). Times vary with the machine and its load.

## How do I attach the calculator to my own workflow?

```python
calc = vpmdk.get_calculator(vpmdk.BackendConfig(mlp="MACE", model="/path/to/model"))
atoms.calc = calc
print(atoms.get_potential_energy())
```

From there it is ordinary ASE: optimizers, `ase.md` or your own analysis. With phonopy's Python
API you build the displaced cells, compute their forces with this calculator and hand the forces
back to phonopy.
Building the calculator once and reusing it for many structures also avoids loading the model again
for each one.

## What goes wrong, and how do I fix it?

| Symptom | Likely cause | Fix |
|---|---|---|
| an import error for one backend | its package is not installed in this environment | `vpmdk.list_backends()` shows which backends can be imported; install the package |
| `pip` downgrades PyTorch or refuses to install a second package | two packages pin different PyTorch versions | one environment per package; run the same script in each and merge the printed tables |
| an error about the model file | `model=` points to a wrong path | give the absolute path of the downloaded file |
| a relaxation reports `converged` False | `steps` too small or a hard structure | raise `steps`, or start from a better structure |

## When should I use the command line instead?

Use the command line (`cd my_calc && vpmdk`) when another program expects VASP files: phonopy
with `--fc vasprun.xml` (VPMDK writes the force constants of an `IBRION = 6` run there), the VTST
scripts, or a structure-search driver that starts an
executable. Use the Python API when you already work with `ase.Atoms`.

## Terms used in this post

| Term | Meaning |
|---|---|
| backend | the Python package behind one family of potentials (CHGNet, MACE, …) |
| calculator | the ASE object that computes energy, forces and stress for an `Atoms` |
| `fmax` | the force limit (eV/Å) at which a relaxation stops |
| conventional cell | the cubic cell (8 atoms for Si); its edge is the lattice constant `a` |
| zero-point vibrations | atomic vibrations that remain at 0 K; they expand the lattice slightly, which a static calculation leaves out |

## What next?

- **Compare on your own structures.** Replace `structures` in [the script](#the-script) and run the
  same loop.
- **Add potentials.** `vpmdk.list_backends()` shows which backends the current environment can
  import; add a `BackendConfig` for each to `backends`.
- **Hand the VASP-file steps to the command line.** Write the potential you picked into the `MLP=`
  line of a `BCAR`, and the folder calculations use the same potential.

## Tested environment {#env}

| | Version or model |
|---|---|
| VPMDK | 0.6.0 |
| CHGNet | model v0.3.0 (chgnet 0.4.2) |
| MACE-MPA-0 | medium model (mace-torch 0.3.14) |
| ASE | 3.27.0 |
| PyTorch | 2.8.0 (CUDA 12.6 build on the GPU) |
| Python | 3.13 |
| Machine | CPU: AMD Ryzen 9 5950X; GPU: NVIDIA TITAN V (12 GB) |

## FAQ

### Should I use the Python API or the command line?

Use the Python API if you already work with ase.Atoms. If you already have VASP folders, or the next tool reads VASP files (phonopy, the VTST scripts), the command line is quicker. Go into the folder and type vpmdk.

### Does the calculator from VPMDK give the same numbers as the package's own ASE calculator?

In a check for this post, yes. Single-point energies of Si, Al, MgO and NaCl from vpmdk.get_calculator agreed to all eight printed decimals with MACECalculator and with CHGNetCalculator used directly.

### Does the Python API write OUTCAR or vasprun.xml?

No. single_point, relax and md return Python objects and write no VASP files by default. Attach VaspCompatObserver with an enabled VaspCompatConfig if you want them.

### Can I use the calculator in my own ASE code?

Yes. vpmdk.get_calculator(BackendConfig(...)) returns an ordinary ASE calculator that you can attach to any Atoms object.

### How do I see which backends are installed?

vpmdk.list_backends() lists every backend with its default model and whether its package can be imported in the current environment.

## Links

- [Python API guide](https://klxuyfk.github.io/VPMDK/user-guide/python-api/) and
  [API reference](https://klxuyfk.github.io/VPMDK/reference/api-reference/)
- [Backend reference](https://klxuyfk.github.io/VPMDK/reference/backends/)
- Source: [github.com/klxuyfk/VPMDK](https://github.com/klxuyfk/VPMDK)
