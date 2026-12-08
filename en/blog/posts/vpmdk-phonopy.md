---
date: 2026-12-08
slug: vpmdk-phonopy
description: >-
  Phonons from a machine-learning potential with VASP inputs and phonopy, no Python scripting:
  add a BCAR, run vpmdk, then phonopy --fc vasprun.xml. With DPA-4.1, Si is within 3 % of DFT (PBE).
categories:
  - VPMDK
translation: /ja/blog/vpmdk-phonopy/
about_software:
  - name: VPMDK
    repo: https://github.com/klxuyfk/VPMDK
    programmingLanguage: Python
    license: https://spdx.org/licenses/BSD-3-Clause
faq:
  - q: How accurate are phonons from a machine-learning potential?
    a: For Si in this post (54-atom supercell), DPA-4.1 puts every frequency within 3 % of a DFT (PBE) calculation of the same supercell (0.6 % on average), with the Γ optical mode at 15.09 THz (DFT 15.06 THz, measured 15.6 THz). The light MACE-MPA-0 puts Γ at 12.68 THz, 16 % below DFT. DPA-4.1 was trained with PBE phonon data among other data, and only Si was checked, so compare a few frequencies with DFT before using the numbers.
  - q: How much time and memory does the calculation take?
    a: The 54-atom force constants took 6.0 s on a GPU (NVIDIA TITAN V) and 7.8 s on two CPU cores with MACE-MPA-0. At this size most of the time is starting Python and loading the model, so the GPU saves only about a fifth. DPA-4.1 was not tried on the GPU; on four CPU cores it took 97 s for the relaxation and 154 s for the force constants, with up to 13 GB of memory, because a model of about 100 million parameters makes each evaluation heavy. The same force constants in DFT (VASP, four CPU cores) take on the order of an hour. These are times of the whole vpmdk command, rough figures rather than a controlled benchmark.
  - q: What do I need to run DPA-4.1?
    a: An unreleased deepmd-kit (the development version on GitHub; this post used 3.2.1.dev97, commit 72d10eb), because the released 3.2.0 cannot read this checkpoint. The checkpoint is available from the Matbench Discovery model page under CC-BY-4.0. According to its Matbench Discovery entry, it was trained on PBE phonon data (MDR) besides MPtrj, OMat24 and sAlex.
  - q: Can I trust the frequencies at X and L?
    a: X and L are not points of the 3 × 3 × 3 supercell, so the table gives interpolated values. A 4 × 4 × 4 supercell (128 atoms) lowers the TA mode at X from 4.89 to 4.48 THz with MACE-MPA-0 (5 × 5 × 5 changes it by no more than another 0.02 THz) and raises it from 3.90 to 4.41 THz with DPA-4.1, which then puts every mode at X and L 2 to 4 % below experiment (the neutron-scattering values quoted in Table II of Giannozzi et al., Phys. Rev. B 43, 7231). Γ does not change with either. DFT on the 54-atom cell probably carries an interpolation error of the same kind (a guess; not computed), so in the 54-atom table compare with experiment at Γ only.
  - q: What is a machine-learning interatomic potential?
    a: A model trained on DFT calculations that returns the energy and the forces of a structure without solving the electronic structure, so each evaluation is far cheaper than a DFT calculation. Universal potentials such as MACE-MPA-0 and DPA-4.1 were trained on many materials and work without fitting, but they carry an error that you have to measure for your material.
  - q: What do negative (imaginary) frequencies mean?
    a: phonopy prints imaginary frequencies as negative numbers. Small ones near Γ usually come from a loose relaxation, residual stress or numerical noise in the forces; ones away from Γ can come from a supercell that is too small. Large ones that survive a tighter relaxation and a larger supercell point to a structure that is unstable with that potential.
  - q: Is this density-functional perturbation theory?
    a: No. IBRION = 7 and 8 only reproduce the layout of VASP's linear-response output. The force constants always come from finite differences of the machine-learning forces.
  - q: Which IBRION should I use with phonopy?
    a: IBRION = 6 for most cases. It displaces only the symmetry-inequivalent atoms, writes the force constants into vasprun.xml, and phonopy --fc vasprun.xml reads them.
  - q: Do I need a VASP licence?
    a: No. VASP is never run; VPMDK reads the VASP-style inputs and evaluates the potential through ASE.
---

# Phonons with phonopy and a machine-learning potential (VPMDK)

If you compute phonons with VASP and phonopy and want to try a machine-learning interatomic
potential (MLP) in place of DFT, the usual route is to rewrite the workflow as a Python script
around ASE. [VPMDK](https://github.com/klxuyfk/VPMDK) makes that rewrite unnecessary. Your
`INCAR`, `POSCAR` and phonopy commands stay as they are; you add one file, `BCAR`, that names the
potential, and type `vpmdk` where you would start VASP. This post walks through the steps with MACE-MPA-0, which is light and easy
to install, and phonopy turns the result into the band structure of Si. When accuracy matters,
switching `BCAR` to the large DPA-4.1 model brings the frequencies of Si within 3 % of DFT (PBE).

<!-- more -->

*Applies to VPMDK 0.6.0 and later. The versions and the machine are listed under
[Tested environment](#env).*

## Who is this for, and what will you have at the end?

- **If you already use VASP and phonopy,** skip to [Step 1](#step-1-make-the-structure-and-relax-it).
  Only `BCAR` and the `vpmdk` command are new.
- **If you have never used VASP,** read the [two-minute background](#background-in-two-minutes)
  first. You do not need VASP or a VASP licence: VPMDK only borrows VASP's file formats.

At the end you will have the phonon band structure of silicon from two potentials, MACE-MPA-0 and DPA-4.1 (the figure in
[How do I read the result?](#how-do-i-read-the-result)), and the same four steps will work for
your own crystal.

You need a Linux or macOS machine (or WSL on Windows) with Python. A GPU is not needed.

## Background in two minutes

**What is a phonon calculation?** Atoms in a crystal vibrate around their positions. If you move
one atom by a tiny amount, every atom feels a force; these forces, divided by the displacement,
are the *force constants*. phonopy turns the force constants into vibration frequencies for every
wave vector **q** in the crystal. Plotted along a path of **q** points, the frequencies form the
*phonon band structure* (or dispersion). The method is called *finite displacements*. Phonons
enter heat capacity, thermal expansion, free energies and the stability of a structure: an
unstable structure shows imaginary frequencies.

**Why a machine-learning potential?** Each force evaluation is normally a DFT calculation, and a
supercell with tens to hundreds of atoms has to be evaluated once per displacement. An MLP is a
model trained on DFT results that returns energies and forces without solving the electronic
structure, so each evaluation is far cheaper. *Universal*
potentials such as MACE-MPA-0 and DPA-4.1 were trained on DFT (PBE) data for many materials and can
be used without fitting, at the price of an error you have to check.

**Where does VPMDK fit?** phonopy can talk to VASP through files. VPMDK reads the same input files
that VASP would, computes the energies and forces with an MLP through ASE (the Atomic Simulation
Environment, a Python library), and writes the output files in VASP's formats:

```text
POSCAR + INCAR + BCAR ──> vpmdk ──> ASE calculator (MACE-MPA-0 or DPA-4.1)
                            │
                            └──> CONTCAR, OUTCAR, OSZICAR, vasprun.xml ──> phonopy
```

**The files you will meet**

| File | Who writes it | What it holds |
|---|---|---|
| `POSCAR` | you | the crystal structure: cell vectors and atom positions |
| `INCAR` | you | which calculation to run (relaxation, force constants), as `TAG = value` lines |
| `BCAR` | you | VPMDK's own file: which potential, which model file, CPU or GPU |
| `CONTCAR` | vpmdk | the final (relaxed) structure, in `POSCAR` format |
| `OSZICAR`, `OUTCAR` | vpmdk | energies and forces per step, in VASP's text layout |
| `vasprun.xml` | vpmdk | the same data as XML; with `IBRION = 6` also the force constants |
| `SPOSCAR` | phonopy | the supercell |
| `FORCE_CONSTANTS`, `band.yaml` | phonopy | the force constants and the band structure |

## Step 0: install the tools and get the model

```bash
pip install vpmdk mace-torch phonopy
curl -LO https://github.com/ACEsuit/mace-foundations/releases/download/mace_mpa_0/mace-mpa-0-medium.model
```

The versions used are listed under [Tested environment](#env). MLP packages often pin different PyTorch versions, so a separate Python
environment for each potential family avoids most installation trouble
(`python -m venv ~/venv-mace && source ~/venv-mace/bin/activate` before the `pip install` is
enough). What DPA-4.1 needs is under
[For accuracy, switch to DPA-4.1](#dpa).

The whole calculation uses two folders, `relax/` and `fc/`. Create `relax/` now (`fc/` comes in Step 2) and write the
`POSCAR` (Step 1) from the `si-phonon/` folder:

```bash
mkdir -p si-phonon/relax && cd si-phonon
```


```text
si-phonon/
├── relax/     Step 1: POSCAR, INCAR, BCAR
└── fc/        Steps 2 to 4: supercell, force constants, phonopy
```

## How do I compute phonons with an ML potential without writing Python?

Four steps, all in plain folders:

1. relax the unit cell (`IBRION = 2`, `ISIF = 3`),
2. let phonopy build a supercell,
3. compute the force constants of the supercell (`IBRION = 6`),
4. let phonopy turn `vasprun.xml` into `FORCE_CONSTANTS` and a band structure.

Each run uses the same `BCAR`, the file that tells VPMDK which potential to load:

```ini
MLP=MACE
MODEL=/path/to/mace-mpa-0-medium.model
DEVICE=cpu
```

`MLP` names the potential package, `MODEL` the model file you downloaded (an absolute path is
safest; `ls $PWD/mace-mpa-0-medium.model` in the download folder prints it), and `DEVICE` is `cpu`
or `cuda`. Write the three lines into a file named `BCAR` with any text editor; `INCAR` is written
the same way.

## Step 1: make the structure and relax it

```text
relax/
├── POSCAR   # two-atom primitive cell of diamond Si
├── INCAR
└── BCAR
```

The `POSCAR` used here was written with two lines of Python (ASE); this is the only Python in the
post, and any `POSCAR` from another source works the same way:

```python
from ase.build import bulk
bulk("Si", "diamond", a=5.43).write("relax/POSCAR", format="vasp", direct=True)
```

It looks like this. The three rows after the scale factor are the cell vectors in Å, then come
the element, the number of atoms, and the two positions as fractions of the cell vectors:

```text
Si
 1.0000000000000000
     0.0000000000000000    2.7149999999999999    2.7149999999999999
     2.7149999999999999    0.0000000000000000    2.7149999999999999
     2.7149999999999999    2.7149999999999999    0.0000000000000000
 Si
   2
Direct
  0.0000000000000000  0.0000000000000000 -0.0000000000000000
  0.2500000000000000  0.2500000000000000  0.2500000000000000
```

The `INCAR`:

```text
IBRION = 2
ISIF   = 3
NSW    = 100
EDIFFG = -0.001
```

| Tag | Meaning here |
|---|---|
| `IBRION = 2` | relax the structure (VPMDK uses ASE's BFGS optimiser for `IBRION` 1, 2 and 3) |
| `ISIF = 3` | move the atoms and change the cell shape and volume |
| `NSW = 100` | at most 100 optimisation steps |
| `EDIFFG = -0.001` | stop when every force is below 0.001 eV/Å (a negative value means a force criterion) |

```bash
cd relax
vpmdk
```

**What you should see.** PyTorch and MACE first print a few `UserWarning` lines; they are harmless.
Then one line per step and a final message:

```text
No dtype selected, switching to float64 to match model dtype.
   1 F= -.10824765E+02 E0= -.10824765E+02  d E =+.00000000E+00
   2 F= -.10826777E+02 E0= -.10826777E+02  d E =-.20119935E-02
   3 F= -.10829497E+02 E0= -.10829497E+02  d E =-.27200821E-02
   4 F= -.10829499E+02 E0= -.10829499E+02  d E =-.26341114E-05
Calculation completed.
```

`F=` is the energy of the cell in eV after each step (`E0=` is the same number here, and `d E`
is the change from the previous step). `relax/` now also holds `CONTCAR` (the
relaxed structure), `OUTCAR`, `OSZICAR` and `vasprun.xml`. The non-zero components of the cell vectors in
`CONTCAR` grew from 2.715 to 2.7337 Å.

Relax tightly (`EDIFFG = -0.001`). Residual forces or stress in the unit cell turn into spurious
frequencies later; in this two-atom cell the forces vanish by symmetry, so it is the cell (the
stress) that the relaxation fixes. (VPMDK relaxes the cell with ASE's `UnitCellFilter`, whose
convergence test includes the stress, converted to force-like units.) With MACE-MPA-0 the conventional lattice constant comes out at
5.467 Å (5.431 Å measured at room temperature). The conventional cubic cell has eight atoms and
an edge twice the 2.7337 Å above.

## Step 2: build the supercell with phonopy

```bash
mkdir ../fc && cd ../fc
cp ../relax/CONTCAR POSCAR_unit
phonopy -d --dim 3 3 3 -c POSCAR_unit
cp SPOSCAR POSCAR
cp ../relax/BCAR .
```

`SPOSCAR` is the 3 × 3 × 3 supercell (54 atoms); `phonopy -d` is run here only to get it. The
displaced structures that `phonopy -d` also writes (`POSCAR-001`, listed in `phonopy_disp.yaml`)
are not needed; VPMDK makes its own
displacements in the next step. A supercell is needed because a displaced atom pushes on
neighbours several shells away; the cell has to be large enough for those forces to die out.

## Step 3: compute the force constants with IBRION = 6

Put this `INCAR` in `fc/`:

```text
IBRION = 6
POTIM  = 0.015
NFREE  = 2
NSW    = 1
ISIF   = 2
```

| Tag | Meaning here |
|---|---|
| `IBRION = 6` | finite-difference force constants, using the symmetry of the crystal |
| `POTIM = 0.015` | displacement of each atom, in Å |
| `NFREE = 2` | displace each atom by +POTIM and −POTIM (central differences) |
| `NSW = 1` | run the whole set of displacements once (VPMDK makes all of them inside this one run) |
| `ISIF = 2` | keep the cell fixed |

```bash
vpmdk
```

With `IBRION = 6`, VPMDK displaces only the symmetry-inequivalent atoms, by `±POTIM` Å
(`NFREE = 2`, central differences), and writes the Hessian into `vasprun.xml` in the layout
phonopy expects from VASP. The Hessian is the matrix of second derivatives of the energy with
respect to the atom positions, that is, the force constants. In diamond Si only one atom of the
54 is symmetry-inequivalent, so the forces are evaluated only three times: undisplaced, and that atom moved by + and −. At this point `fc/` holds
`POSCAR` (the supercell), `POSCAR_unit`, `SPOSCAR`, `INCAR`, `BCAR` and the new `OUTCAR`,
`OSZICAR`, `CONTCAR` and `vasprun.xml`. `OSZICAR` gets a single
line with the energy of the undisplaced supercell (`F= -.29239648E+03`, in eV).

## Step 4: hand the result to phonopy

```bash
phonopy --fc vasprun.xml
```

This writes `FORCE_CONSTANTS` and prints `FORCE_CONSTANTS has been created from vasprun.xml.`
A band structure along Γ–X–L–Γ needs a short `band.conf` in `fc/`:

```text
DIM = 3 3 3
FORCE_CONSTANTS = READ
BAND = 0 0 0  1/2 0 1/2  1/2 1/2 1/2  0 0 0
BAND_LABELS = $\Gamma$ X L $\Gamma$
BAND_POINTS = 51
```

`DIM` repeats the supercell size, `FORCE_CONSTANTS = READ` reuses the file from the previous
command, `BAND` lists the corners of the path in the reciprocal lattice, and `BAND_POINTS` is
the number of points per segment.

```bash
phonopy -c POSCAR_unit band.conf
phonopy-bandplot band.yaml -o band.pdf
```

The first command writes `band.yaml` (all frequencies along the path); the second draws it.

The q-points are given in the reciprocal basis of the primitive cell that `ase.build.bulk` makes;
for that basis, X is (1/2, 0, 1/2) and L is (1/2, 1/2, 1/2). If your `POSCAR_unit` is a
conventional cubic cell instead, these fractions point elsewhere. Γ–X–L–Γ is a short path for a
first look; for comparing with published dispersions of fcc crystals, the longer Γ–X–K–Γ–L path is
more common.

## How do I read the result?

![Phonon band structure of Si along Γ–X–L–Γ from DPA-4.1 (thick purple), MACE-MPA-0 (solid blue) and DFT with PBE (dotted green). DPA-4.1 nearly coincides with DFT, whose optical modes reach 15.1 THz at Γ, close to the measured 15.6 THz (black diamond); MACE-MPA-0 stays at 12.7 THz there, and its lowest (TA) branches lie above the DFT ones at X and L.](images/vpmdk-phonopy-si-band-en.png)

Each line is one vibration mode. The three lines that start at zero at Γ are the *acoustic*
modes, where neighbouring atoms move together (sound waves); the three upper lines are the
*optical* modes, where the two atoms of the cell move against each other. T and L stand for
transverse and longitudinal, so TA is a transverse acoustic mode and LO a longitudinal optical
one. No line goes below zero along this path, so neither potential finds the structure unstable
there.

Frequencies in THz, all on the same 54-atom supercell:

| Mode | DFT (PBE) | DPA-4.1 | MACE-MPA-0 | Experiment |
|---|---|---|---|---|
| Γ, optical (three-fold) | 15.06 | 15.09 | 12.68 | 15.6 |
| X, TA | 3.87 | 3.90 | 4.89 | |
| X, LA = LO | 11.92 | 11.94 | 10.37 | |
| X, TO | 13.11 | 13.05 | 11.48 | |
| L, TA | 3.17 | 3.25 | 3.91 | |
| L, LA | 11.18 | 11.24 | 9.05 | |
| L, LO | 11.73 | 11.72 | 10.70 | |
| L, TO | 14.19 | 14.21 | 12.05 | |

DFT: VASP 6.5.1, PBE, `ENCUT = 500` eV, 4 × 4 × 4 k-points, the same 54-atom supercell at the PBE
lattice constant (5.469 Å), phonopy displacements of ±0.01 Å. Experiment: 15.6 THz at room temperature from the
neutron-scattering data of [Nilsson and Nelin, Phys. Rev. B 6, 3777](https://doi.org/10.1103/PhysRevB.6.3777),
the same frequency as the 520 cm⁻¹ Raman line; the calculations are harmonic and at 0 K.

**What the comparison says**

- **DPA-4.1 reproduces DFT (PBE) well.** Every frequency in the table is within 3 % of DFT (0.6 %
  on average), and the Γ optical mode is at 15.09 THz (DFT 15.06 THz, measured 15.6 THz; PBE itself
  is 3 % below experiment). Its lattice constant, 5.468 Å, is close to PBE's 5.469 Å as well. Note, though,
  that DPA-4.1 was trained with PBE phonon data among other data, and only Si was checked (see the FAQ).
- **The light MACE-MPA-0 is fast but puts the frequencies on the low side.** Γ is 16 % below PBE.
  Its lattice constant, 5.467 Å, is within 0.03 % of PBE's, and at the PBE lattice constant it still
  gives 12.67 THz, so the force constants themselves are too soft. Such softening has been reported
  for universal potentials ([Deng et al., npj Comput. Mater.](https://doi.org/10.1038/s41524-024-01500-6)),
  but some models, such as DPA-4.1, stay close to DFT.

So a light model is the fast choice for a first look and for screening, and the numbers that matter
should be checked with a large model or with DFT. The difference does not come from the workflow:
computing the same force constants with phonopy's Python API and the MACE ASE calculator directly,
without VPMDK, gives the same frequencies to 0.01 THz. The values at X and L are interpolated and
move a little in larger supercells (see "Can I trust the frequencies at X and L?" in the FAQ).

## For accuracy, switch to DPA-4.1 {#dpa}

The DPA-4.1 column of the table comes from this `BCAR`, with the same four steps run again from the
relaxation in step 1 (the structure was relaxed with DPA-4.1 too):

```ini
MLP=DEEPMD
MODEL=/path/to/dpa-4.1-max-oam-pft-inference.pt
DEVICE=cpu
```

Switching potentials touches only that `BCAR`. Reading DPA-4.1 needs the development version of
deepmd-kit, and the machine needs memory (see "What do I need to run DPA-4.1?" and "How much time
and memory does the calculation take?" in the FAQ). The versions and the download page are under
[Tested environment](#env).

## What goes wrong, and how do I fix it?

| Symptom | Likely cause | Fix |
|---|---|---|
| `vpmdk: command not found` | the Python environment with VPMDK is not active | activate it, or check `pip show vpmdk` |
| an error about the model file | `MODEL=` points to a wrong path | give the absolute path of the downloaded file |
| phonopy cannot read force constants from `vasprun.xml` | step 3 ran without `IBRION = 6`, or in another folder | check `INCAR` in `fc/` and run `vpmdk` there again |
| small negative frequencies near Γ | loose relaxation, residual stress, or numerical noise in the forces that breaks the acoustic sum rule | lower `EDIFFG` and relax again; add `FC_SYMMETRY = .TRUE.` to `band.conf` to impose the sum rule; use a double-precision model |
| negative frequencies away from Γ | supercell too small, or a real instability | increase `--dim` and `DIM`; if they stay, the structure is unstable with this potential |
| the band plot looks scrambled | `BAND` fractions written for another cell | use the primitive cell from `ase.build.bulk`, or convert the q-points |

## Which IBRION should I use?

| `INCAR` | What VPMDK does | phonopy side |
|---|---|---|
| `IBRION = 6` | displaces symmetry-inequivalent atoms only | `phonopy --fc vasprun.xml` |
| `IBRION = 5` | displaces every atom | `phonopy --fc vasprun.xml` |
| `IBRION = 7` or `8` | finite differences as above, written in the layout of VASP's linear-response output | `phonopy --fc vasprun.xml` |
| `NSW = 0` in each `disp-*` folder made by `phonopy -d` | one single point per displaced supercell | `phonopy -f disp-*/vasprun.xml` |

`IBRION = 6` is the shortest route for most crystals. The last row is useful when phonopy should
choose the displacements, for example with `--pm` or a non-default amplitude.

## What should I watch out for?

- **This is not DFPT.** `IBRION = 7` and `8` copy the output layout of VASP's linear-response run,
  but the numbers still come from finite differences of the ML forces.
- **The supercell must be large enough** for the force constants to decay. Converge `--dim` as you
  would with DFT: increase it until the frequencies you care about stop changing.
- **Universal potentials can soften modes.** Compare a few frequencies with DFT or experiment for
  your material before trusting a whole phonon dispersion or a free energy.
- **Polar materials** need the Born effective charges and dielectric constant for the LO–TO
  splitting at Γ. An MLP that predicts only energies and forces does not give them; Si is not
  polar, so this post does not need them.

## Terms used in this post

| Term | Meaning |
|---|---|
| force constants | force on one atom per unit displacement of another; the input phonopy needs |
| supercell | the unit cell repeated in each direction (here 3 × 3 × 3) |
| primitive / conventional cell | the smallest cell (2 atoms for Si) / the cubic cell with 8 atoms |
| Γ, X, L | special wave vectors: the zone centre and two zone-boundary points of the fcc lattice |
| acoustic / optical, TA, LA, TO, LO | modes where neighbouring atoms move together / against each other; transverse or longitudinal |
| THz | vibration frequency; 1 THz is about 33.4 cm⁻¹ |
| universal potential | an MLP trained on many materials, used without fitting to yours |
| DFPT | density-functional perturbation theory, VASP's linear-response route to force constants |

## What next?

- **Try your own material.** Replace the `POSCAR` in `relax/` and run the same four steps.
  Converge `--dim` as you would with DFT.
- **Compare potentials.** Change `MLP=` and `MODEL=` in `BCAR` and rerun the same folders. The
  DPA-4.1 column above was made this way.
- **Check against DFT or experiment.** Compare a few frequencies, learn the size of the error, and
  only then use the whole dispersion or a free energy.

## Tested environment {#env}

| | Version or model |
|---|---|
| VPMDK | 0.6.0 |
| phonopy | 3.5.1 |
| MACE-MPA-0 | medium model (mace-torch 0.3.14) |
| ASE | 3.27.0 |
| PyTorch | 2.8.0 (CUDA 12.6 build on the GPU) |
| Python | 3.13 |
| DPA-4.1 | DPA-4.1-Max-OAM-PFT (file `dpa-4.1-max-oam-pft-inference.pt`, about 100 million parameters, checkpoint licence CC-BY-4.0), from the [Matbench Discovery model page](https://matbench-discovery.materialsproject.org/models/dpa-4.1-max-oam-pft) and the [figshare file](https://ndownloader.figshare.com/files/70836393) it links to |
| deepmd-kit (for DPA-4.1) | 3.2.1.dev97 (the GitHub development version, commit 72d10eb; the released 3.2.0 cannot read this checkpoint), with PyTorch 2.11.0 (CPU build) |
| DFT comparison | VASP 6.5.1 |
| Machine | CPU: AMD Ryzen 9 5950X; GPU: NVIDIA TITAN V (12 GB) |

## FAQ

### How accurate are phonons from a machine-learning potential?

For Si in this post (54-atom supercell), DPA-4.1 puts every frequency within 3 % of a DFT (PBE) calculation of the same supercell (0.6 % on average), with the Γ optical mode at 15.09 THz (DFT 15.06 THz, measured 15.6 THz). The light MACE-MPA-0 puts Γ at 12.68 THz, 16 % below DFT. DPA-4.1 was trained with PBE phonon data among other data, and only Si was checked, so compare a few frequencies with DFT before using the numbers.

### How much time and memory does the calculation take?

The 54-atom force constants took 6.0 s on a GPU (NVIDIA TITAN V) and 7.8 s on two CPU cores with MACE-MPA-0. At this size most of the time is starting Python and loading the model, so the GPU saves only about a fifth. DPA-4.1 was not tried on the GPU; on four CPU cores it took 97 s for the relaxation and 154 s for the force constants, with up to 13 GB of memory, because a model of about 100 million parameters makes each evaluation heavy. The same force constants in DFT (VASP, four CPU cores) take on the order of an hour. These are times of the whole `vpmdk` command, rough figures rather than a controlled benchmark.

### What do I need to run DPA-4.1?

An unreleased deepmd-kit (the development version on GitHub; this post used 3.2.1.dev97, commit 72d10eb), because the released 3.2.0 cannot read this checkpoint. The checkpoint is available from the Matbench Discovery model page under CC-BY-4.0. According to its Matbench Discovery entry, it was trained on PBE phonon data (MDR) besides MPtrj, OMat24 and sAlex.

### Can I trust the frequencies at X and L?

X and L are not points of the 3 × 3 × 3 supercell, so the table gives interpolated values. A 4 × 4 × 4 supercell (128 atoms) lowers the TA mode at X from 4.89 to 4.48 THz with MACE-MPA-0 (5 × 5 × 5 changes it by no more than another 0.02 THz) and raises it from 3.90 to 4.41 THz with DPA-4.1, which then puts every mode at X and L 2 to 4 % below experiment (the neutron-scattering values quoted in Table II of [Giannozzi et al., Phys. Rev. B 43, 7231](https://doi.org/10.1103/PhysRevB.43.7231)). Γ does not change with either. DFT on the 54-atom cell probably carries an interpolation error of the same kind (a guess; not computed), so in the 54-atom table compare with experiment at Γ only.

### What is a machine-learning interatomic potential?

A model trained on DFT calculations that returns the energy and the forces of a structure without solving the electronic structure, so each evaluation is far cheaper than a DFT calculation. Universal potentials such as MACE-MPA-0 and DPA-4.1 were trained on many materials and work without fitting, but they carry an error that you have to measure for your material.

### What do negative (imaginary) frequencies mean?

phonopy prints imaginary frequencies as negative numbers. Small ones near Γ usually come from a loose relaxation, residual stress or numerical noise in the forces; ones away from Γ can come from a supercell that is too small. Large ones that survive a tighter relaxation and a larger supercell point to a structure that is unstable with that potential.

### Is this density-functional perturbation theory?

No. IBRION = 7 and 8 only reproduce the layout of VASP's linear-response output. The force constants always come from finite differences of the machine-learning forces.

### Which IBRION should I use with phonopy?

IBRION = 6 for most cases. It displaces only the symmetry-inequivalent atoms, writes the force constants into vasprun.xml, and phonopy --fc vasprun.xml reads them.

### Do I need a VASP licence?

No. VASP is never run; VPMDK reads the VASP-style inputs and evaluates the potential through ASE.

## Links

- VPMDK documentation: [force constants](https://klxuyfk.github.io/VPMDK/development/force-constants/),
  [INCAR reference](https://klxuyfk.github.io/VPMDK/reference/incar-tags/)
- Runnable phonopy examples:
  [github.com/klxuyfk/VPMDK/tree/main/examples](https://github.com/klxuyfk/VPMDK/tree/main/examples)
- phonopy: [phonopy.github.io/phonopy](https://phonopy.github.io/phonopy/)
- MACE foundation models: [github.com/ACEsuit/mace-foundations](https://github.com/ACEsuit/mace-foundations)
