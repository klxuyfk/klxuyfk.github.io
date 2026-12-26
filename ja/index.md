---
title: プロジェクト
description: >-
  klxuyfk が公開しているプロジェクト。VPMDK（VASP 形式のフォルダで機械学習ポテンシャルを動かす）、
  Zen Kaku Stencil（日本語のステンシル書体）、cm-ramanujan-pi。
---

# プロジェクト

作って保守しているソフトウェアなどの一覧です。お知らせと使い方は[ブログ](blog/index.md)
（[Atom フィード](https://klxuyfk.github.io/ja/feed.xml)）に書きます。

## VPMDK

機械学習ポテンシャル（CHGNet、MACE、SevenNet、ORB、MatterSim、FAIRChem、GRACE、DeePMD など 32 種以上）を、
VASP 形式の計算フォルダのまま、あるいは ASE 向けの Python API から動かすツール。`POSCAR`・`INCAR`・`BCAR` を読み、
`CONTCAR`・`OUTCAR`・`OSZICAR`・`vasprun.xml`・`XDATCAR` を書くので、phonopy や VTST、構造探索のドライバがそのまま使えます。

[文書](https://klxuyfk.github.io/VPMDK/) ·
[GitHub](https://github.com/klxuyfk/VPMDK) ·
[PyPI](https://pypi.org/project/vpmdk/) ·
[Zenodo の DOI](https://doi.org/10.5281/zenodo.20236617)

## Zen Kaku Stencil

漢字まで収録した日本語のステンシル書体（SIL Open Font License 1.1）。閉じた部屋を、できるだけ画の端に置いたブリッジで外とつなぎ、
入力できる 7,734 字すべてを CAD で押し出せることを確かめてあります。

[GitHub](https://github.com/klxuyfk/zen-kaku-stencil)

## cm-ramanujan-pi

超幾何関数 ₂F₁ の虚数乗法の値から、ラマヌジャン型の 1/π 級数を組み立てて検証するコード。

[GitHub](https://github.com/klxuyfk/cm-ramanujan-pi)
