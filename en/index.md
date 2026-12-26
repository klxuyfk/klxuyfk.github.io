---
title: Projects
description: >-
  Open-source projects by klxuyfk: VPMDK (ML potentials on VASP-style folders), Zen Kaku Stencil
  (Japanese stencil font) and cm-ramanujan-pi.
---

# Projects

Research software and other small things I build and maintain. News and tutorials are on the
[blog](blog/index.md) ([Atom feed](https://klxuyfk.github.io/feed.xml)).

## VPMDK

Runs machine-learning interatomic potentials (32+ backends, including CHGNet, MACE, SevenNet,
ORB, MatterSim, FAIRChem, GRACE and DeePMD) on VASP-style calculation folders, and through a Python API
for ASE. Reads `POSCAR`, `INCAR` and `BCAR`; writes `CONTCAR`, `OUTCAR`, `OSZICAR`,
`vasprun.xml` and `XDATCAR`, so phonopy, VTST and structure-search drivers keep working.

[Documentation](https://klxuyfk.github.io/VPMDK/) ·
[GitHub](https://github.com/klxuyfk/VPMDK) ·
[PyPI](https://pypi.org/project/vpmdk/) ·
[Zenodo DOI](https://doi.org/10.5281/zenodo.20236617)

## Zen Kaku Stencil

A Japanese stencil font that includes kanji (SIL Open Font License 1.1). Bridges sit at
stroke ends where possible, and all 7,734 typeable characters extrude in SolidWorks.

[GitHub](https://github.com/klxuyfk/zen-kaku-stencil)

## cm-ramanujan-pi

Code that builds and checks Ramanujan-type series for 1/π from complex-multiplication values of
the hypergeometric function ₂F₁.

[GitHub](https://github.com/klxuyfk/cm-ramanujan-pi)
