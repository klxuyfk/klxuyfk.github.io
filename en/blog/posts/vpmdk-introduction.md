---
date:
  created: 2026-12-01
  updated: 2026-12-01
slug: vpmdk-introduction
description: >-
  VPMDK reads VASP input folders and writes OUTCAR, OSZICAR, CONTCAR and vasprun.xml, with one of
  26 machine-learning potentials in place of DFT. phonopy, VTST, ASE and pymatgen read the output.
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
  - q: Can I use my existing INCAR and POSCAR without changes?
    a: Yes. VPMDK reads the tags that select the calculation (IBRION, ISIF, NSW, EDIFFG, POTIM and the MD and NEB tags) and ignores electronic-structure tags such as ENCUT or ISMEAR with a warning. KPOINTS can stay in the folder and is not used.
  - q: How do I run VPMDK instead of VASP?
    a: Go into the calculation folder and type vpmdk where you would start VASP. There is no mpirun; VPMDK is a single Python process.
  - q: Does VPMDK use the GPU?
    a: Yes, when PyTorch finds one. Without a DEVICE line in BCAR the device is detected automatically; DEVICE=cpu or DEVICE=cuda fixes it.
  - q: Which machine-learning potentials does VPMDK support?
    a: 26 backends in version 0.6.0, among them CHGNet, MACE, SevenNet, ORB, MatterSim, FAIRChem, GRACE, DeePMD, NequIP and Allegro. The MLP line in BCAR selects one.
  - q: Which potential is used when there is no BCAR?
    a: CHGNet. It runs on the GPU if PyTorch sees one and on the CPU otherwise.
  - q: Can ASE and pymatgen read the OUTCAR written by VPMDK?
    a: Yes. ase.io.read and pymatgen's Outcar and Vasprun read the OUTCAR and vasprun.xml of VPMDK 0.6.0, and ASE reads XDATCAR from MD runs.
  - q: Is PSTRESS handled the same way as in VASP?
    a: Yes. VPMDK writes PSTRESS runs by VASP's conventions, so OSZICAR's F= and E0= include the P·V term and the stress lines do not. For MD the output was compared line by line with VASP 6.5.1.
  - q: Can phonopy and the VTST scripts read the results?
    a: Yes. phonopy --fc vasprun.xml reads the force constants of an IBRION = 5, 6, 7 or 8 run, and nebresults.pl reads the NEB image folders.
  - q: How is VPMDK different from VASP's own machine-learned force fields?
    a: VASP's interface for universal machine-learned force fields runs inside VASP and needs a VASP 6.5 or later licence. VPMDK runs without VASP and switches among 26 backends with one line in BCAR.
  - q: Is VPMDK affiliated with VASP Software GmbH?
    a: No. It is an independent project that reproduces VASP's file formats, not the program.
  - q: How do I cite VPMDK?
    a: Cite the Zenodo concept DOI, which covers all versions, doi:10.5281/zenodo.20236617.
---

# VPMDK: VASP inputs in, VASP outputs out, with a machine-learning potential

*Applies to VPMDK @VPMDK_RELEASE@ and later. Last checked on 2026-11-30 with VPMDK @VPMDK_RELEASE@ from PyPI.*

[VPMDK](https://github.com/klxuyfk/VPMDK) runs machine-learning interatomic potentials (MLPs) on
VASP calculation folders. Your `INCAR`, `POSCAR`, `KPOINTS` and `POTCAR` stay as they are; you add
one file, `BCAR`, that names the potential. Type `vpmdk` where you would start VASP, and the folder
gets `OUTCAR`, `OSZICAR`, `CONTCAR`, `vasprun.xml` and, for molecular dynamics, `XDATCAR` in VASP's
formats. phonopy, the VTST scripts, ASE and pymatgen read them as they read VASP's output. VASP is
never run, so no VASP licence is involved.

<!-- more -->

## How do I run an ML potential on a VASP folder?

Install VPMDK with one potential, go into the folder and type `vpmdk`:

```bash
pip install vpmdk chgnet
cd my_calc        # INCAR, POSCAR (and KPOINTS, POTCAR) as for VASP
vpmdk
```

There is no `mpirun` in front. VPMDK is one Python process and uses a GPU when PyTorch finds one.
An `INCAR` for a cell relaxation can be as short as this:

```text
IBRION = 2
ISIF   = 3
NSW    = 100
EDIFFG = -0.02
```

Without a `BCAR`, the potential is CHGNet. `KPOINTS`, `WAVECAR` and `CHGCAR` may stay in the folder;
VPMDK prints a note that it does not use them. From a `POTCAR`, only the element names are read.
Tags that do not apply to a potential, such as `ENCUT` or `ISMEAR`, are ignored with a warning.

A script that walks through many folders can call `vpmdk --dir path/to/calc` instead of changing
directory first.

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
`OUTCAR` include the P·V term, while the stress lines do not. For molecular dynamics the output was
compared line by line with VASP 6.5.1; relaxations are written by the same conventions.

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
(when it is left out, the device is detected; GRACE ignores it). VPMDK 0.6.0 has 26 backends:

`CHGNET`, `MATGL` (M3GNet), `MACE`, `MACE_SOYO`, `SEVENNET`, `ORB`, `MATTERSIM`, `FAIRCHEM`
(FAIRChem v2 and UMA; `ESEN` is an alias, and v1 checkpoints use `FAIRCHEM_V1`), `GRACE`, `DEEPMD`
(including DPA models), `NEQUIP`, `ALLEGRO`, `NEQUIX`, `ALIGNN` (ALIGNN-FF), `MATLANTIS`, `EQNORM`,
`MATRIS`, `ALPHANET`, `HIENET`, `FLASHTP`, `BAM`, `PROPHET`, `UPET`, `TACE`, `EQUFLASH` and
`EQUIFORMER_V3`.

Each backend needs its own Python package, and these packages often pin different PyTorch
versions, so one environment per family of potentials avoids most installation trouble. Licences
differ between packages and model weights; some weights are for non-commercial use only. The
[backend reference](https://klxuyfk.github.io/VPMDK/reference/backends/) lists the accepted
`MODEL` values and defaults.

## Which calculations can INCAR select?

| `INCAR` | Calculation |
|---|---|
| `IBRION < 0` (or `NSW = 0`) | single point: energy, forces, stress |
| `IBRION = 1, 2, 3` with `ISIF` | ionic or cell relaxation, stopped by `EDIFFG` |
| `IBRION = 0` with `TEBEG`, `POTIM`, `MDALGO` | molecular dynamics |
| `IBRION = 5` or `6` (`POTIM`, `NFREE`) | finite-difference force constants |
| `IBRION = 7` or `8` | force constants in the layout of VASP's linear-response output |
| image folders `00/ 01/ …` with `IMAGES` | nudged elastic band, VTST style; set `LCLIMB = .TRUE.` for a climbing image, which is off by default |

How each `ISIF` value is handled is listed in the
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

- An ML potential is not DFT. A universal potential can be wrong for a given chemistry, so compare
  it with a few reference calculations before relying on energies, barriers or phonon frequencies.
- VPMDK copies VASP's file formats, not the program. VASP is a registered trademark of VASP
  Software GmbH, and VPMDK is not affiliated with it.
- A server handles one calculation at a time.

## FAQ

### Do I need a VASP licence to use VPMDK?

No. VPMDK never runs VASP. It reads and writes files in VASP's formats and evaluates a machine-learning potential through ASE.

### Can I use my existing INCAR and POSCAR without changes?

Yes. VPMDK reads the tags that select the calculation (IBRION, ISIF, NSW, EDIFFG, POTIM and the MD and NEB tags) and ignores electronic-structure tags such as ENCUT or ISMEAR with a warning. KPOINTS can stay in the folder and is not used.

### How do I run VPMDK instead of VASP?

Go into the calculation folder and type vpmdk where you would start VASP. There is no mpirun; VPMDK is a single Python process.

### Does VPMDK use the GPU?

Yes, when PyTorch finds one. Without a DEVICE line in BCAR the device is detected automatically; DEVICE=cpu or DEVICE=cuda fixes it.

### Which machine-learning potentials does VPMDK support?

26 backends in version 0.6.0, among them CHGNet, MACE, SevenNet, ORB, MatterSim, FAIRChem, GRACE, DeePMD, NequIP and Allegro. The MLP line in BCAR selects one.

### Which potential is used when there is no BCAR?

CHGNet. It runs on the GPU if PyTorch sees one and on the CPU otherwise.

### Can ASE and pymatgen read the OUTCAR written by VPMDK?

Yes. ase.io.read and pymatgen's Outcar and Vasprun read the OUTCAR and vasprun.xml of VPMDK 0.6.0, and ASE reads XDATCAR from MD runs.

### Is PSTRESS handled the same way as in VASP?

Yes. VPMDK writes PSTRESS runs by VASP's conventions, so OSZICAR's F= and E0= include the P·V term and the stress lines do not. For MD the output was compared line by line with VASP 6.5.1.

### Can phonopy and the VTST scripts read the results?

Yes. phonopy --fc vasprun.xml reads the force constants of an IBRION = 5, 6, 7 or 8 run, and nebresults.pl reads the NEB image folders.

### How is VPMDK different from VASP's own machine-learned force fields?

VASP's interface for universal machine-learned force fields runs inside VASP and needs a VASP 6.5 or later licence. VPMDK runs without VASP and switches among 26 backends with one line in BCAR.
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
