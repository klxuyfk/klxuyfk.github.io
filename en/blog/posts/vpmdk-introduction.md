---
date:
  created: 2026-12-01
  updated: 2026-12-26
slug: vpmdk-introduction
description: >-
  Run machine-learning potentials on your VASP input folders instead of DFT: add a BCAR, type
  vpmdk, get OUTCAR, CONTCAR and vasprun.xml that phonopy, VTST, ASE and pymatgen read. No VASP
  licence.
categories:
  - VPMDK
translation: /ja/blog/vpmdk-introduction/
about_software:
  - name: VPMDK
    repo: https://github.com/klxuyfk/VPMDK
    programmingLanguage: Python
    license: https://spdx.org/licenses/BSD-3-Clause
    softwareVersion: "0.6.0"
faq:
  - q: Do I need a VASP licence to use VPMDK?
    a: No. VPMDK never runs VASP. It reads and writes files in VASP's formats and evaluates a machine-learning potential through ASE.
  - q: What is a machine-learning interatomic potential?
    a: A model trained on DFT calculations that returns the energy, forces and stress of a structure without solving the electronic structure, so each evaluation is far cheaper than DFT. Universal potentials such as CHGNet and MACE were trained on many materials and can be used without fitting, but their error has to be checked for your system.
  - q: Can I use my existing INCAR and POSCAR without changes?
    a: Mostly yes. VPMDK reads the tags that select the calculation (IBRION, ISIF, NSW, EDIFFG, POTIM and the MD and NEB tags) and ignores electronic-structure tags such as ENCUT, ISMEAR or ISPIN with a message. One difference matters for NEB, where VPMDK runs a plain band unless LCLIMB = .TRUE. is written, while VTST climbs by default.
  - q: How do I run VPMDK instead of VASP?
    a: Go into the calculation folder and type vpmdk where you would start VASP. There is no mpirun; VPMDK is a single Python process.
  - q: Does VPMDK use the GPU?
    a: Yes, when PyTorch finds one. Without a DEVICE line in BCAR the device is detected automatically; DEVICE=cpu or DEVICE=cuda fixes it.
  - q: Which machine-learning potentials does VPMDK support?
    a: 32 backends in version 0.6.2, among them CHGNet, MACE, SevenNet, ORB, MatterSim, FAIRChem, GRACE, DeePMD, NequIP and Allegro. The MLP line in BCAR selects one; its Python package has to be installed in the same environment.
  - q: Which potential is used when there is no BCAR?
    a: CHGNet. It runs on the GPU if PyTorch sees one and on the CPU otherwise.
  - q: What can VPMDK not do?
    a: Anything that needs electrons. Band gaps, densities of states, magnetic ordering and DFT+U effects are outside what a potential computes; MAGMOM is accepted but has no effect on the result. A CHGCAR is written only when a separate charge-density model is installed.
  - q: Can ASE and pymatgen read the OUTCAR written by VPMDK?
    a: Yes. ase.io.read and pymatgen's Outcar and Vasprun read the OUTCAR and vasprun.xml of VPMDK 0.6.0, and ASE reads XDATCAR from MD runs.
  - q: Is PSTRESS handled the same way as in VASP?
    a: VPMDK writes PSTRESS runs by VASP's conventions, so OSZICAR's F= and E0= include the P·V term and the stress lines do not. For MD, which lines include P·V was checked against VASP 6.5.1 runs of the same input; relaxations follow the same conventions but were not checked against VASP.
  - q: Can phonopy and the VTST scripts read the results?
    a: Yes. phonopy --fc vasprun.xml reads the force constants of an IBRION = 5, 6, 7 or 8 run, and nebresults.pl reads the NEB image folders.
  - q: How is VPMDK different from VASP's own machine-learned force fields?
    a: VASP's interface for universal machine-learned force fields runs inside VASP and needs a VASP 6.5 or later licence. VPMDK runs without VASP and switches among 32 backends with one line in BCAR.
  - q: Is VPMDK affiliated with VASP Software GmbH?
    a: No. It is an independent project that reproduces VASP's file formats, not the program.
  - q: How do I cite VPMDK?
    a: Cite the Zenodo concept DOI, which covers all versions, doi:10.5281/zenodo.20236617.
---

# VPMDK: VASP inputs in, VASP outputs out, with a machine-learning potential

*Applies to VPMDK @VPMDK_RELEASE@ and later. The versions and the machine are listed under [Tested environment](#env).*

If you already have VASP input folders and tools that read VASP output (phonopy, the VTST
scripts, ASE, pymatgen), trying a machine-learning interatomic potential (MLP) in place of DFT
usually means rewriting the workflow as a Python script around ASE.
[VPMDK](https://github.com/klxuyfk/VPMDK) removes that step. Your `INCAR`, `POSCAR`, `KPOINTS` and
`POTCAR` stay as they are; you add one file, `BCAR`, that names the potential, and type `vpmdk`
where you would start VASP. The folder then gets `OUTCAR`, `OSZICAR`, `CONTCAR`, `vasprun.xml` and,
for molecular dynamics, `XDATCAR` in VASP's formats, and the tools read them as they read VASP's
output. In the example below, a cell relaxation of silicon with CHGNet finishes in about 4 s
including start-up (4.2 s on a GPU, 3.9 s on four CPU cores; most of it is starting Python and
the model). VASP is never run, so no VASP licence is involved. An MLP is not DFT: it
gives no electronic properties, and its energies need checking against DFT before you rely on them.

<!-- more -->

## Who is this for?

- **VASP users** who want a fast first pass (pre-relaxing structures, screening, phonons, NEB paths)
  with the inputs and post-processing they already have.
- **Newcomers** who have never run VASP can follow the [complete example](#try-it-a-complete-example);
  the [background](#background-in-two-minutes) explains every file. No VASP installation is needed.

You need Linux, macOS or WSL on Windows, and Python. A GPU is not required; for a small cell like the one in the example, the CPU is about as fast.

## Background in two minutes

**What is a machine-learning potential?** DFT computes energies and forces by solving for the
electrons, which is accurate but slow. An MLP is a model trained on many DFT calculations; it
predicts the energy, forces and stress of a structure directly from the atom positions, so each
evaluation is far cheaper. *Universal* potentials such as CHGNet and MACE were trained on DFT data
for many materials and can be used without fitting, at the price of an error you have to check.

**Where does VPMDK fit?**

```text
POSCAR + INCAR (+ BCAR) ──> vpmdk ──> ASE calculator (CHGNet, MACE, ...)
                              │
                              └──> CONTCAR, OUTCAR, OSZICAR, vasprun.xml ──> phonopy, VTST, ASE, pymatgen
```

`INCAR` says what to compute (relaxation, molecular dynamics, force constants, NEB), `POSCAR` holds
the structure, and `BCAR` says which potential computes it.

## Try it: a complete example

This runs a cell relaxation of silicon with CHGNet, the default potential.

```bash
pip install vpmdk chgnet
mkdir my_calc
python -c 'from ase.build import bulk; bulk("Si", "diamond", a=5.43).write("my_calc/POSCAR", format="vasp", direct=True)'
```

The `POSCAR` is the two-atom primitive cell of diamond Si: a title line, a scale factor, three cell
vectors in Å, the element, the number of atoms and their positions as fractions of the cell
vectors. Write this `INCAR` into `my_calc/` with a text editor:

```text
IBRION = 2
ISIF   = 3
NSW    = 100
EDIFFG = -0.02
```

| Tag | Meaning |
|---|---|
| `IBRION = 2` | relax the structure (VPMDK uses ASE's BFGS optimiser for `IBRION` 1, 2 and 3) |
| `ISIF = 3` | move the atoms and change the cell shape and volume |
| `NSW = 100` | at most 100 steps |
| `EDIFFG = -0.02` | stop when every force is below 0.02 eV/Å (negative means a force criterion) |

```bash
cd my_calc && vpmdk
```

There is no `mpirun` in front. VPMDK is one Python process and uses a GPU when PyTorch finds one.
Without a `BCAR`, the potential is CHGNet. The run below was made with an `INCAR` that also
contained `ENCUT = 520` and `ISPIN = 2`, as a VASP `INCAR` would, to show what happens to such tags.
After a few lines of PyTorch warnings, the screen shows:

```text
Warning: INCAR tag ENCUT affects only CHGCAR grid output and WRITE_CHGCAR is not enabled; ignoring it.
INCAR tag ISPIN is not supported and will be ignored
CHGNet v0.3.0 initialized with 412,525 parameters
CHGNet will run on cpu
   1 F= -.10624359E+02 E0= -.10624359E+02  d E =+.00000000E+00
   2 F= -.10625956E+02 E0= -.10625956E+02  d E =-.15964508E-02
   3 F= -.10627514E+02 E0= -.10627514E+02  d E =-.15583038E-02
   4 F= -.10627657E+02 E0= -.10627657E+02  d E =-.14305115E-03
Calculation completed.
```

Each numbered line is one relaxation step; `F=` is the energy of the cell in eV. The whole command
took 4.2 s on a GPU (NVIDIA TITAN V, `DEVICE=cuda` in `BCAR`) and 3.9 s on four CPU cores. A
two-atom relaxation calls the potential only a few times and most of the time is starting Python
and loading the model, so the GPU does not help here (the CPU is slightly faster). The GPU and the
CPU agree on the final energy, −10.62765694 eV. `my_calc/` now holds `CONTCAR` (the
relaxed structure), `OUTCAR`, `OSZICAR` and `vasprun.xml`. The tools listed further down read them; with ASE:

```python
from ase.io import read
print(read("my_calc/OUTCAR").get_potential_energy())   # -10.62765694 eV
cell = read("my_calc/CONTCAR").cell
print(cell.lengths()[0] * 2 ** 0.5)                    # 5.4607 Å, cubic lattice constant
```

The primitive cell vectors are a/√2 long, where a is the edge of the cubic eight-atom cell, hence
the factor √2.

CHGNet gives a = 5.461 Å for Si; the room-temperature experiment is 5.431 Å.

A script that walks through many folders goes into each one and runs `vpmdk` there:

```bash
for d in calc_*/; do (cd "$d" && vpmdk); done
```

## Which VASP files does VPMDK read and write?

| File | Direction | What VPMDK does with it |
|---|---|---|
| `POSCAR` | read | the structure |
| `INCAR` | read | selects the calculation (see below) |
| `BCAR` | read | VPMDK's own file: potential, model, device |
| `POTCAR` | read, optional | element names only |
| `KPOINTS`, `WAVECAR`, `CHGCAR` | not used | a note is printed |
| `CONTCAR` | written | final structure |
| `OUTCAR` | written | energies, forces, stress per step in VASP's layout |
| `OSZICAR` | written | one line per ionic step |
| `vasprun.xml` | written | the same data as XML, including force constants for phonopy |
| `XDATCAR` | written | trajectory of a molecular-dynamics run |
| `CHGCAR` | written, optional | only with a charge-density model and `WRITE_CHGCAR` |

## Which tools read the output?

These combinations were run with VPMDK 0.6.0:

| Tool | Reads | Example |
|---|---|---|
| phonopy | `vasprun.xml` of an `IBRION = 5/6/7/8` run (`phonopy --fc vasprun.xml`) | phonons of Si |
| VTST scripts | the NEB image folders (`nebresults.pl`) | a vacancy hop in Al |
| ASE | `OUTCAR`, `vasprun.xml`, `XDATCAR` (`ase.io.read`) | relaxations and MD |
| pymatgen | `Vasprun`, `Outcar` | relaxations and MD |
| Bader analysis | `CHGCAR` from a charge-density model | Bader charges of AlP |

`PSTRESS` follows VASP's conventions as well: `OSZICAR`'s `F=` and `E0=` and the enthalpy line of
`OUTCAR` include the P·V term, while the stress lines do not. For molecular dynamics, which lines
include P·V was checked against VASP 6.5.1 runs of the same input; relaxations follow the same
conventions but were not checked against VASP.

## How do I switch to MACE, SevenNet or another potential?

Put a `BCAR` next to `INCAR`. `INCAR` does not change.

```ini
MLP=MACE
MODEL=/path/to/mace-model.model
DEVICE=cuda
```

```ini
MLP=SEVENNET
MODEL=7net-0
```

`MLP` names the backend, `MODEL` the checkpoint or named model, and `DEVICE` is `cpu` or `cuda`
(when it is left out, the device is detected; GRACE ignores it). VPMDK 0.6.2 has 32 backends:

`CHGNET`, `MATGL` (M3GNet), `MACE`, `MACE_SOYO`, `SEVENNET`, `ORB`, `MATTERSIM`, `FAIRCHEM`
(FAIRChem v2 and UMA; `ESEN` is an alias, and v1 checkpoints use `FAIRCHEM_V1`), `GRACE`, `DEEPMD`
(including DPA models), `NEQUIP`, `ALLEGRO`, `NEQUIX`, `ALIGNN` (ALIGNN-FF), `MATLANTIS`, `EQNORM`,
`MATRIS`, `ALPHANET`, `HIENET`, `FLASHTP`, `BAM`, `PROPHET`, `UPET`, `TACE`, `EQUFLASH`,
`EQUIFORMER_V3`, `BAM_V2`, `HYFF`, `MENA`, `MOBIUS`, `ILMLIP` and `ATOMICFLOW`.

Each backend needs its own Python package, and these packages often pin different PyTorch
versions, so one environment per family of potentials avoids most installation trouble
(`python -m venv ~/venv-mace && source ~/venv-mace/bin/activate`, then `pip install vpmdk` and the
package). If you do not know where to start, CHGNet (the default) and MACE are the two used in the
worked examples on this blog. Licences differ between packages and model weights; some weights are
for non-commercial use only. The
[backend reference](https://klxuyfk.github.io/VPMDK/reference/backends/) lists the accepted
`MODEL` values and defaults.

## Which calculations can INCAR select?

| `INCAR` | Calculation |
|---|---|
| `IBRION < 0` (or `NSW = 0`) | single point: energy, forces, stress |
| `IBRION = 1, 2, 3` with `ISIF` | ionic or cell relaxation, stopped by `EDIFFG` (ASE's BFGS in all three cases) |
| `IBRION = 0` with `TEBEG`, `POTIM`, `MDALGO`, `SMASS` | molecular dynamics at a fixed cell. From 0.6.2 on `SMASS` means what it means in VASP: with `MDALGO` 0 or 2, leaving it out gives NVE and `SMASS = 0` holds the temperature |
| `IBRION = 5` or `6` (`POTIM`, `NFREE`) | finite-difference force constants |
| `IBRION = 7` or `8` | the same finite differences, written in the layout of VASP's linear-response output (this is not DFPT) |
| image folders `00/ 01/ …` with `IMAGES` | nudged elastic band, VTST style; set `LCLIMB = .TRUE.` for a climbing image, which is off by default |

Tags that only matter for electrons, such as `ENCUT`, `ISMEAR`, `ISPIN` or `LDAU`, are ignored with
a message. `MAGMOM` is read and attached to the atoms, but no supported potential uses initial
moments, so ferromagnetic and antiferromagnetic orderings give the same result; VPMDK prints a
warning saying so. How each `ISIF` value is handled is listed in the
[INCAR reference](https://klxuyfk.github.io/VPMDK/reference/incar-tags/).

## Can I use VPMDK from Python without files?

Yes. The Python API takes an `ase.Atoms` object and writes no VASP files by default:

```python
from ase.io import read
import vpmdk

atoms = read("POSCAR")
backend = vpmdk.BackendConfig(mlp="CHGNET", device="cpu")
result = vpmdk.single_point(atoms, backend)
relaxed = vpmdk.relax(atoms, backend, steps=200, fmax=0.02)
```

To compare potentials on the same structures, change `mlp=`. Details are in the
[Python API guide](https://klxuyfk.github.io/VPMDK/user-guide/python-api/).

## How do I avoid reloading the model for many short runs?

Use server mode (POSIX systems such as Linux and macOS). The server keeps one model in memory and
takes folders one at a time:

```bash
cd model_config      # holds BCAR
vpmdk serve --daemon
cd ../calc_001
vpmdk run
vpmdk stop
```

The [server-mode guide](https://klxuyfk.github.io/VPMDK/user-guide/server-mode/) covers timeouts and
clean-up.

## What are the limits?

- **An ML potential is not DFT.** A universal potential can be wrong for a given chemistry, so
  compare it with a few reference calculations before relying on energies, barriers or phonon
  frequencies.
- **No electronic properties.** Band gaps, densities of states, magnetic ordering and DFT+U effects
  are outside what a potential computes. A `CHGCAR` is written only with a separate
  charge-density model.
- **NEB differs in one default.** Without `LCLIMB = .TRUE.`, VPMDK runs a plain band (VTST climbs by
  default) and prints a warning.
- **File formats, not the program.** VPMDK copies VASP's file formats. VASP is a registered
  trademark of VASP Software GmbH, and VPMDK is not affiliated with it.
- **A server handles one calculation at a time.**

## Terms used in this post

| Term | Meaning |
|---|---|
| MLP, universal potential | a machine-learning interatomic potential; a universal one is trained on many materials |
| backend | the Python package that provides one family of potentials (CHGNet, MACE, ...) |
| relaxation | moving atoms (and the cell) until the forces vanish |
| single point | one evaluation of energy, forces and stress for a fixed structure |
| NEB | nudged elastic band, a method for the energy barrier between two structures |
| force constants | forces per unit displacement; phonopy turns them into phonon frequencies |

## Tested environment {#env}

| | Version or model |
|---|---|
| VPMDK | @VPMDK_RELEASE@ (PyPI) |
| CHGNet | model v0.3.0 (chgnet 0.4.2) |
| MACE-MPA-0 | medium model (mace-torch 0.3.14) |
| phonopy | 3.5.1 |
| VTST scripts | vtstscripts-1040 |
| ASE | 3.27.0 |
| pymatgen | 2025.10.7 |
| PyTorch | 2.8.0 (CUDA 12.6 build on the GPU) |
| Python | 3.13 |
| `PSTRESS` comparison | VASP 6.5.1 |
| Machine | CPU: AMD Ryzen 9 5950X; GPU: NVIDIA TITAN V (12 GB) |

## FAQ

### Do I need a VASP licence to use VPMDK?

No. VPMDK never runs VASP. It reads and writes files in VASP's formats and evaluates a machine-learning potential through ASE.

### What is a machine-learning interatomic potential?

A model trained on DFT calculations that returns the energy, forces and stress of a structure without solving the electronic structure, so each evaluation is far cheaper than DFT. Universal potentials such as CHGNet and MACE were trained on many materials and can be used without fitting, but their error has to be checked for your system.

### Can I use my existing INCAR and POSCAR without changes?

Mostly yes. VPMDK reads the tags that select the calculation (IBRION, ISIF, NSW, EDIFFG, POTIM and the MD and NEB tags) and ignores electronic-structure tags such as ENCUT, ISMEAR or ISPIN with a message. One difference matters for NEB, where VPMDK runs a plain band unless LCLIMB = .TRUE. is written, while VTST climbs by default.

### How do I run VPMDK instead of VASP?

Go into the calculation folder and type vpmdk where you would start VASP. There is no mpirun; VPMDK is a single Python process.

### Does VPMDK use the GPU?

Yes, when PyTorch finds one. Without a DEVICE line in BCAR the device is detected automatically; DEVICE=cpu or DEVICE=cuda fixes it.

### Which machine-learning potentials does VPMDK support?

32 backends in version 0.6.2, among them CHGNet, MACE, SevenNet, ORB, MatterSim, FAIRChem, GRACE, DeePMD, NequIP and Allegro. The MLP line in BCAR selects one; its Python package has to be installed in the same environment.

### Which potential is used when there is no BCAR?

CHGNet. It runs on the GPU if PyTorch sees one and on the CPU otherwise.

### What can VPMDK not do?

Anything that needs electrons. Band gaps, densities of states, magnetic ordering and DFT+U effects are outside what a potential computes; MAGMOM is accepted but has no effect on the result. A CHGCAR is written only when a separate charge-density model is installed.

### Can ASE and pymatgen read the OUTCAR written by VPMDK?

Yes. ase.io.read and pymatgen's Outcar and Vasprun read the OUTCAR and vasprun.xml of VPMDK 0.6.0, and ASE reads XDATCAR from MD runs.

### Is PSTRESS handled the same way as in VASP?

VPMDK writes PSTRESS runs by VASP's conventions, so OSZICAR's F= and E0= include the P·V term and the stress lines do not. For MD, which lines include P·V was checked against VASP 6.5.1 runs of the same input; relaxations follow the same conventions but were not checked against VASP.

### Can phonopy and the VTST scripts read the results?

Yes. phonopy --fc vasprun.xml reads the force constants of an IBRION = 5, 6, 7 or 8 run, and nebresults.pl reads the NEB image folders.

### How is VPMDK different from VASP's own machine-learned force fields?

VASP's interface for universal machine-learned force fields runs inside VASP and needs a VASP 6.5 or later licence. VPMDK runs without VASP and switches among 32 backends with one line in BCAR.
The VASP side is described in the VASP wiki under
[Running universal machine-learned force fields](https://www.vasp.at/wiki/index.php/Running_universal_machine-learned_force_fields).

### Is VPMDK affiliated with VASP Software GmbH?

No. It is an independent project that reproduces VASP's file formats, not the program.

### How do I cite VPMDK?

Cite the Zenodo concept DOI, which covers all versions, doi:10.5281/zenodo.20236617.

## Links

- Documentation: [klxuyfk.github.io/VPMDK](https://klxuyfk.github.io/VPMDK/)
- Source and issues: [github.com/klxuyfk/VPMDK](https://github.com/klxuyfk/VPMDK)
- PyPI: [pypi.org/project/vpmdk](https://pypi.org/project/vpmdk/)
- Zenodo: [doi:10.5281/zenodo.20236617](https://doi.org/10.5281/zenodo.20236617)
