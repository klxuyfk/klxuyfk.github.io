---
date:
  created: 2026-12-11
  updated: 2026-12-26
slug: vpmdk-vtst-neb
description: >-
  A climbing-image NEB with a machine-learning potential in VTST's folder layout: nebmake.pl, vpmdk,
  nebresults.pl. Al vacancy hop (31 atoms): 14 s on a GPU, barrier 0.60 eV.
categories:
  - VPMDK
translation: /ja/blog/vpmdk-vtst-neb/
about_software:
  - name: VPMDK
    repo: https://github.com/klxuyfk/VPMDK
    programmingLanguage: Python
    license: https://spdx.org/licenses/BSD-3-Clause
faq:
  - q: How long does an NEB with a machine-learning potential take?
    a: The vacancy hop in Al in this post (31 atoms, five images, climbing image) converged in 32 steps with MACE-MPA-0, in 14 s on a GPU and 74 s on two CPU cores, with a barrier of 0.60 eV. These are reference wall times measured on an otherwise idle machine and depend on the hardware. The barrier is only as good as the potential, so compare it with a DFT NEB on a representative path before relying on it.
  - q: What is a nudged elastic band (NEB) calculation?
    a: A method for the minimum-energy path between two stable structures. Copies of the system (images) between the two end points are linked by springs and relaxed together; the highest point of the converged path gives the energy barrier. With a climbing image, the highest image is pushed up to the saddle point.
  - q: Is the climbing image on by default?
    a: No. Without LCLIMB, VPMDK runs a plain NEB and prints a warning. Write LCLIMB = .TRUE. to get the climbing image that VTST uses by default.
  - q: Which VTST features are supported?
    a: The regular NEB (ICHAIN = 0) with optional climbing image, the SPRING constant and an optimizer chosen with IOPT, mapped to ASE optimizers (1 LBFGS, 3 MDMin in place of Quick-Min, 7 FIRE; 5 gives BFGS, and 2, 4, 6 and 8 fall back to BFGS with a warning). Dimer and other chain methods are not implemented.
  - q: Do the VTST scripts need changes?
    a: No. Each image folder gets an OUTCAR, OSZICAR, CONTCAR and vasprun.xml, and the OUTCAR includes the tangent-force line that nebresults.pl reads, so nebresults.pl, nebbarrier.pl and nebmovie.pl read them as they read VASP output. The force that nebef.pl lists is the largest NEB force from VPMDK 0.6.2 on; up to 0.6.1 it was the largest true force on an atom.
---

# NEB with VTST scripts and a machine-learning potential (VPMDK)

A nudged elastic band (NEB) with VASP and the VTST scripts repeats one DFT calculation per image
at every step. A machine-learning potential (MLP) is a cheap way to map out the paths first, but
moving to ASE's NEB means leaving `nebmake.pl` and `nebresults.pl` behind.
[VPMDK](https://github.com/klxuyfk/VPMDK) reads the VTST folder layout as it is (numbered image
folders, `IMAGES` and `LCLIMB` in `INCAR`) and writes an `OUTCAR` into every image folder for the
VTST scripts to read. In this post a climbing-image NEB for a vacancy hop in aluminium (31 atoms,
five images) with MACE-MPA-0 converges in 32 steps, in 14 s on a GPU (74 s on two CPU cores), giving a symmetric
path with a 0.60 eV barrier. This suits screening many paths and preparing a starting band for
DFT; compare the barrier with a DFT NEB on a representative path before relying on it.

<!-- more -->

*Applies to VPMDK @VPMDK_RELEASE@ and later. The versions and the machine are listed under
[Tested environment](#env).*

## Who is this for, and what will you have at the end?

- **If you already run NEBs with VASP and VTST,** skip to [Step 1](#step-1-build-and-relax-the-end-points).
  Only `BCAR` and the `vpmdk` command are new.
- **If you have never used VASP or VTST,** read the [two-minute background](#background-in-two-minutes)
  first. VASP and a VASP licence are not needed.

At the end you will have the energy profile of a vacancy hop in aluminium (the figure in
[How do I read the result?](#how-do-i-read-the-result)) and a folder layout you can reuse for your
own path. You need Linux, macOS or WSL, Python and Perl (the VTST scripts are Perl scripts).

## Background in two minutes

**What does an NEB compute?** Atoms move from one stable arrangement (the initial state) to another
(the final state) over an energy barrier; the barrier sets how fast diffusion or a reaction goes.
An NEB places several copies of the system, called *images*, between the two end points, links
neighbouring images by springs and relaxes them together. Each image feels the true force only
perpendicular to the path and the spring force only along it, so the band settles onto the
minimum-energy path. With a *climbing image*, the highest image is pushed up to the saddle point,
and its energy minus the initial-state energy is the barrier.

**Why a machine-learning potential?** Every image needs energies and forces at every step, which
with DFT means one electronic-structure calculation per image per step. An MLP is a model trained on
DFT results that returns energies and forces without solving the electronic structure, so each
evaluation is far cheaper. A universal potential such as MACE-MPA-0 needs no fitting, but its
barriers have to be checked.

**Where do VPMDK and VTST fit?** The VTST scripts are Perl tools from the Henkelman group:
`nebmake.pl` interpolates the images, `nebresults.pl` collects the results. They expect VASP's
folders and files. VPMDK reads those folders, computes every image with the MLP through ASE (the
Atomic Simulation Environment, a Python library) and writes VASP-format files back:

```text
ini/CONTCAR, fin/CONTCAR ──> nebmake.pl ──> 00/ … 06/ (POSCAR in each)
INCAR (IMAGES, LCLIMB …) + BCAR ──> vpmdk ──> OUTCAR, CONTCAR … in every image folder ──> nebresults.pl
```

## Step 0: install the tools

```bash
pip install vpmdk mace-torch
curl -LO https://github.com/ACEsuit/mace-foundations/releases/download/mace_mpa_0/mace-mpa-0-medium.model
```

Download the VTST scripts from the [VTST scripts page](https://theory.cm.utexas.edu/vtsttools/scripts.html),
unpack them and put the folder on your `PATH` (`export PATH=/path/to/vtstscripts:$PATH`). The versions
used are listed under [Tested environment](#env).

The calculation uses three folders:

```text
al-vacancy/
├── ini/    Step 1: initial state (POSCAR, INCAR, BCAR)
├── fin/    Step 1: final state (POSCAR, INCAR, BCAR)
└── neb/    Steps 2 to 4: INCAR and BCAR here, images in 00/ … 06/
```

## How do I run an NEB with an ML potential in VTST's layout?

Relax the two end points, interpolate the images with `nebmake.pl` in a new folder, and type
`vpmdk` there:

```bash
mkdir neb && cd neb
nebmake.pl ../ini/CONTCAR ../fin/CONTCAR 5    # makes 00/ ... 06/
cp ../ini/OUTCAR 00/ && cp ../fin/OUTCAR 06/
vpmdk
nebresults.pl
```

The rest of this post fills in the inputs.

## Step 1: build and relax the end points

The example is a 2 × 2 × 2 supercell of fcc Al (lattice constant 4.04 Å) with one vacancy (31 atoms). In the final state, a
nearest neighbour has jumped into the vacancy. Create the folders with `mkdir ini fin`; these lines
of Python (ASE), run in `al-vacancy/`, then write both `POSCAR` files; they are the ones used for
this post:

```python
import numpy as np
from ase.build import bulk
at = bulk("Al", "fcc", a=4.04, cubic=True).repeat((2, 2, 2))   # 32 sites
d = at.get_all_distances(mic=True)[0]
j = int(np.argsort(d)[1])                                       # a nearest neighbour of site 0
p0 = at.positions[0].copy()
ini = at.copy(); del ini[0]                                     # vacancy at site 0
fin = at.copy(); fin.positions[j] = p0; del fin[0]              # neighbour jumped into the vacancy
ini.write("ini/POSCAR", format="vasp", direct=True); fin.write("fin/POSCAR", format="vasp", direct=True)
```

Both end points are relaxed at fixed cell with this `INCAR` in `ini/` and `fin/`:

```text
IBRION = 2
ISIF   = 2
NSW    = 200
EDIFFG = -0.01
```

| Tag | Meaning here |
|---|---|
| `IBRION = 2` | relax the atoms (VPMDK uses ASE's BFGS for `IBRION` 1, 2 and 3) |
| `ISIF = 2` | keep the cell fixed |
| `NSW = 200` | at most 200 steps |
| `EDIFFG = -0.01` | stop when every force is below 0.01 eV/Å |

Put the same `BCAR` in both folders (replace the path with that of the downloaded model):

```ini
MLP=MACE
MODEL=/path/to/mace-mpa-0-medium.model
DEVICE=cpu
```

Then run both:

```bash
cd ini && vpmdk && cd ..
cd fin && vpmdk && cd ..
```

Each run ends with `Calculation completed.`; here both end points needed five steps and reached
the same energy, −115.26404 eV (the last `F=` line of `OSZICAR`), as they should for two equivalent
vacancy sites.

## Step 2: make the images

```bash
mkdir neb && cd neb
nebmake.pl ../ini/CONTCAR ../fin/CONTCAR 5
cp ../ini/OUTCAR 00/
cp ../fin/OUTCAR 06/
cp ../ini/BCAR .
```

`nebmake.pl` interpolates five images between the end points and writes `00/` to `06/`, each with a
`POSCAR`; it ends with `OK, ALL SETUP HERE` and a reminder to put the `OUTCAR` files into `00` and
`06`. As with VASP, the end-point folders hold the relaxed energies in their `OUTCAR` files. The
`INCAR` and `BCAR` of the next step go into `neb/` itself, not into the image folders.

## Step 3: run the band

```text
IMAGES = 5
IBRION = 3
POTIM  = 0
IOPT   = 7
SPRING = -5
LCLIMB = .TRUE.
ICHAIN = 0
NSW    = 300
EDIFFG = -0.03
ISIF   = 2
```

| Tag | Meaning here |
|---|---|
| `IMAGES = 5` | five moving images between the end points |
| `IBRION = 3`, `POTIM = 0` | VTST's way of handing the optimisation to `IOPT` |
| `IOPT = 7` | the FIRE optimiser |
| `SPRING = -5` | spring constant between images (VTST sign convention) |
| `LCLIMB = .TRUE.` | climbing image on |
| `ICHAIN = 0` | regular NEB |
| `NSW = 300` | at most 300 steps |
| `EDIFFG = -0.03` | stop when the NEB force on every image is below 0.03 eV/Å |

```bash
vpmdk
```

What VPMDK does with these tags:

- numbered image folders plus `IMAGES`, `NSW > 0` and `IBRION` of 1 to 3 start a spring-coupled NEB
  (ASE's NEB underneath, with the improved tangent);
- `LCLIMB = .TRUE.` turns on the climbing image. **It is off when the tag is missing**, unlike in
  VTST, and VPMDK prints a warning in that case;
- `SPRING = -5` is VTST's sign convention; VPMDK uses its magnitude as the spring constant;
- `IOPT` picks an ASE optimiser: `7` FIRE, `1` LBFGS, `3` MDMin (standing in for VTST's Quick-Min);
  `5` gives BFGS, and `2`, `4`, `6` and `8` fall back to BFGS with a warning;
- each image folder receives `OUTCAR`, `OSZICAR`, `CONTCAR` and `vasprun.xml`.

The log starts with
`Running VTST-style NEB (5 moving images, spring=5, climb=True, method=improvedtangent, optimizer=FIRE)`
and ends with `NEB converged in 32 ionic steps (fmax <= 0.03).` The convergence test is on the NEB
force: the true force perpendicular to the path plus the spring force along it (for the climbing
image, the true force with its component along the path inverted). The band took 14 s on a GPU
(NVIDIA TITAN V, `DEVICE=cuda` in `BCAR`) and 74 s on two CPU cores, so the GPU was about five times
faster: moving five images for 32 steps calls the potential about 160 times, so start-up and model
loading are a small share. The GPU and the CPU give the same `neb.dat` to every printed digit.
Relaxing each end point (about 5 s on the GPU, 6–7 s on the CPU) calls the potential only a few
times and is mostly starting Python and loading the model, so there the gap is small. These are wall times of the whole `vpmdk` command, measured on an otherwise idle machine; treat them as reference figures, which depend on the hardware.

## Step 4: read the band with the VTST scripts

```bash
nebresults.pl
```

`nebresults.pl` collects the energies and forces of each image into `neb.dat`, fits a spline
(`spline.dat`, `mep.eps`) and writes a movie of the band. It reads the tangent force that VPMDK
writes into each `OUTCAR` (the `NEB: projections on to tangent` line), so the spline is drawn the
same way as for VASP. For the vacancy hop the profile is symmetric, with the climbing image in the middle.

## How do I read the result?

![Energy profile of the vacancy hop in Al with MACE-MPA-0: seven images (dots) and the spline from nebresults.pl (line), rising from 0 at the initial state to 0.60 eV at the climbing image in the middle of the 3.0 Å path and falling back to 0 at the final state.](images/vpmdk-vtst-neb-al-profile-en.png)

| Image | Distance along the path (Å) | Energy (eV) |
|---|---|---|
| 0 | 0.000 | 0.000 |
| 1 | 0.502 | 0.142 |
| 2 | 1.002 | 0.445 |
| 3 | 1.499 | 0.602 |
| 4 | 1.996 | 0.445 |
| 5 | 2.496 | 0.142 |
| 6 | 2.998 | 0.000 |

Energies are relative to the initial state. The barrier is the energy of the highest image, here
the climbing image 3. Because the atom hops between two equivalent sites, the two end points have
the same energy and the profile is symmetric; that symmetry is expected for this hop, so it shows
that the band converged sensibly, not that the barrier is right.

MACE-MPA-0 gives a migration barrier of 0.60 eV for this hop, with an energy profile that nearly
coincides with a DFT (PBE) NEB of the same 31-atom cell, which gives 0.57–0.59 eV[^dft] (figure below; experiment:
0.61 ± 0.03 eV[^exp]). MACE-MPA-0 reproduces DFT well for this hop.

![Energy profile of the Al vacancy hop from DFT (PBE, blue solid line and dots) and MACE-MPA-0 (orange dashed line and squares), against the position along the path from 0 (initial state) to 1 (final state). The two curves nearly coincide; the maximum in the middle is 0.58 eV for DFT and 0.60 eV for MACE-MPA-0. The grey band is the experimental 0.61 ± 0.03 eV.](images/vpmdk-vtst-neb-al-dft-en.png)

What this post shows is that the
VTST workflow runs unchanged with an MLP and returns a symmetric path in 14 s on a GPU (74 s on two CPU cores).

`nebef.dat`, also written by `nebresults.pl`, lists the force that each image's `OUTCAR` reports.
From VPMDK 0.6.2 on, the value for a moving image is the largest NEB force, the same quantity the
convergence test uses. Run again with 0.6.2, images 1 to 5 list 0.019 to 0.023 eV/Å, all below the
0.03 eV/Å set by `EDIFFG`.

Up to 0.6.1 the same column held the largest true force on an atom, so a converged band still
listed 0.53 to 0.55 eV/Å on images 1, 2, 4 and 5. That is not a sign of failure: on the slope of
the path the true force keeps a component along the path. The energies and the barrier are the
same in both versions.

[^dft]: VASP 6.5.1, PBE (PAW), `ENCUT = 300` eV, the 31-atom cell at a = 4.04 Å (as in this post), and a three-image NEB (the path is symmetric, so the middle image is the highest point). The end points were relaxed with DFT. With a 6 × 6 × 6 k-point mesh the barrier is 0.585 eV (the curve in the figure); single points on the same structures with 8 × 8 × 8 give 0.574 eV. No GGA surface correction. MACE-MPA-0 is 0.02–0.03 eV higher; since more k-points alone move the DFT value by 0.011 eV and it is not yet converged, that difference is of the same order as the uncertainty of the DFT value from its settings. This DFT NEB took 16 steps, on the order of an hour on three CPU cores.
[^exp]: Ehrhart (Landolt-Börnstein, New Series III/25, 1991), as quoted in Table II of [Sandberg et al., Phys. Rev. Lett. 89, 065901](https://doi.org/10.1103/PhysRevLett.89.065901) (the original was not checked).

## What goes wrong, and how do I fix it?

| Symptom | Likely cause | Fix |
|---|---|---|
| `nebresults.pl` fails, or the end points have no energy | the end-point `OUTCAR` files were not copied | `cp ../ini/OUTCAR 00/ && cp ../fin/OUTCAR 06/` |
| a warning about the climbing image, and a lower barrier | `LCLIMB` is missing | add `LCLIMB = .TRUE.` and run again |
| an asymmetric profile for a symmetric hop, or a negative barrier | end points not fully relaxed, or a minimum along the path (real, or a spurious one of the potential) | relax `ini/` and `fin/` again with a lower `EDIFFG`; inspect the images near the minimum and relax that structure as a new end point |
| the band stops at `NSW` without converging | a hard path or too few steps | raise `NSW`; try `IOPT = 1`; check the interpolated images for atoms that come too close |
| the barrier looks wrong for your system | the potential, or a cell that is too small | compare one path with DFT; try a larger supercell |

## What should I watch out for?

- **Check the end points first.** A badly relaxed end point shifts the whole energy profile.
- **The barrier is only as good as the potential.** Universal potentials are fitted mostly to
  near-equilibrium structures; compare at least the barrier height with a DFT NEB for one
  representative path before scanning many.
- **Check the cell size.** A 2 × 2 × 2 cell (31 atoms) keeps the example fast; the vacancy then sees
  its periodic images about 8 Å away. Repeating the same hop in a 3 × 3 × 3 cell (107 atoms, about
  12 Å) gave 0.606 eV instead of 0.602 eV, so with MACE-MPA-0 the small cell is enough for this hop.
  Repeat the check for your own system and potential.
- **Only the regular NEB is implemented** (`ICHAIN = 0`). Dimer, the string method and other
  chain methods are not.

## Terms used in this post

| Term | Meaning |
|---|---|
| image | one copy of the system on the path between the end points |
| end points | the relaxed initial (`00/`) and final (`06/`) states |
| climbing image | the highest image, driven up to the saddle point |
| minimum-energy path, saddle point | the lowest path between the end points, and its highest point |
| migration barrier | energy of the saddle point minus the initial-state energy |
| NEB force | force used by the optimiser: true force across the path, spring force along it |
| VTST scripts | Perl tools for VASP NEB runs (`nebmake.pl`, `nebresults.pl`, …) |

## What next?

- **Try your own system.** Replace the `POSCAR` files in `ini/` and `fin/` and run the same four
  steps.
- **Compare potentials.** Change `MLP=` and `MODEL=` in `BCAR` and rerun the same path.
- **Check with DFT.** Pick one representative path. Relax the two end points again with VASP and
  put those `OUTCAR` files into `00/` and `06/`, because the MLP energies there would not match DFT.
  Copy each image's `CONTCAR` to its `POSCAR`. With electronic-structure tags added to `INCAR` and
  `KPOINTS` and `POTCAR` in place, VASP can run the NEB in the same folders, starting from the band
  the MLP converged.

## Tested environment {#env}

| | Version or model |
|---|---|
| VPMDK | 0.6.0 (0.6.2 gives the same barrier and profile; the 0.019 to 0.023 eV/Å in `nebef.dat` are from 0.6.2) |
| VTST scripts | vtstscripts-1040 |
| MACE-MPA-0 | medium model (mace-torch 0.3.14) |
| ASE | 3.27.0 |
| DFT comparison | VASP 6.5.1 |
| PyTorch | 2.8.0 (CUDA 12.6 build on the GPU) |
| Python | 3.13 |
| Machine | CPU: AMD Ryzen 9 5950X; GPU: NVIDIA TITAN V (12 GB) |

## FAQ

### How long does an NEB with a machine-learning potential take?

The vacancy hop in Al in this post (31 atoms, five images, climbing image) converged in 32 steps with MACE-MPA-0, in 14 s on a GPU and 74 s on two CPU cores, with a barrier of 0.60 eV. These are reference wall times measured on an otherwise idle machine and depend on the hardware. The barrier is only as good as the potential, so compare it with a DFT NEB on a representative path before relying on it.

### What is a nudged elastic band (NEB) calculation?

A method for the minimum-energy path between two stable structures. Copies of the system (images) between the two end points are linked by springs and relaxed together; the highest point of the converged path gives the energy barrier. With a climbing image, the highest image is pushed up to the saddle point.

### Is the climbing image on by default?

No. Without LCLIMB, VPMDK runs a plain NEB and prints a warning. Write LCLIMB = .TRUE. to get the climbing image that VTST uses by default.

### Which VTST features are supported?

The regular NEB (ICHAIN = 0) with optional climbing image, the SPRING constant and an optimizer chosen with IOPT, mapped to ASE optimizers (1 LBFGS, 3 MDMin in place of Quick-Min, 7 FIRE; 5 gives BFGS, and 2, 4, 6 and 8 fall back to BFGS with a warning). Dimer and other chain methods are not implemented.

### Do the VTST scripts need changes?

No. Each image folder gets an OUTCAR, OSZICAR, CONTCAR and vasprun.xml, and the OUTCAR includes the tangent-force line that nebresults.pl reads, so nebresults.pl, nebbarrier.pl and nebmovie.pl read them as they read VASP output. The force that nebef.pl lists is the largest NEB force from VPMDK 0.6.2 on; up to 0.6.1 it was the largest true force on an atom.

## Links

- VPMDK documentation: [CLI workflows](https://klxuyfk.github.io/VPMDK/user-guide/cli-workflows/),
  [INCAR reference](https://klxuyfk.github.io/VPMDK/reference/incar-tags/)
- VPMDK NEB example: [examples/neb_nequip_vtst](https://github.com/klxuyfk/VPMDK/tree/main/examples/neb_nequip_vtst)
- VTST scripts (Apache License 2.0): [theory.cm.utexas.edu/vtsttools/scripts.html](https://theory.cm.utexas.edu/vtsttools/scripts.html)
