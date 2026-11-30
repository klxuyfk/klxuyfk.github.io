---
date:
  created: 2026-12-01
  updated: 2026-12-01
slug: vpmdk-introduction
description: >-
  VPMDK は VASP の入力フォルダを読み、OUTCAR・OSZICAR・CONTCAR・vasprun.xml を VASP の形式で書く。計算は 26 種の機械学習ポテンシャルのどれかで行い、出力は phonopy・VTST・ASE・pymatgen がそのまま読める。
categories:
  - VPMDK
translation: /blog/vpmdk-introduction/
about_software:
  - name: VPMDK
    repo: https://github.com/klxuyfk/VPMDK
    programmingLanguage: Python
    license: https://spdx.org/licenses/BSD-3-Clause
    softwareVersion: "0.6.0"
faq:
  - q: VPMDK を使うのに VASP のライセンスは要る？
    a: 要らない。VPMDK は VASP を一切動かさず、VASP 形式のファイルを読み書きして、機械学習ポテンシャルを ASE 経由で計算する。
  - q: 今の INCAR と POSCAR をそのまま使える？
    a: 使える。VPMDK は計算の種類を決めるタグ（IBRION・ISIF・NSW・EDIFFG・POTIM と MD・NEB のタグ）を読み、ENCUT や ISMEAR のような電子状態のタグは警告を出して無視する。KPOINTS は置いたままでよく、使わない。
  - q: VASP の代わりに VPMDK を動かすには？
    a: 計算フォルダに移り、VASP を起動するところで vpmdk と打つ。mpirun は付けない。VPMDK は Python のプロセス 1 つで動く。
  - q: GPU は使える？
    a: 使える。PyTorch が GPU を見つければ GPU で動く。BCAR に DEVICE を書かなければ自動で決まり、DEVICE=cpu や DEVICE=cuda で固定できる。
  - q: どの機械学習ポテンシャルに対応している？
    a: 0.6.0 では 26 種のバックエンドに対応していて、CHGNet・MACE・SevenNet・ORB・MatterSim・FAIRChem・GRACE・DeePMD・NequIP・Allegro などがある。BCAR の MLP の行で選ぶ。
  - q: BCAR が無いときはどのポテンシャルになる？
    a: CHGNet になる。PyTorch が GPU を認識していれば GPU、無ければ CPU で動く。
  - q: VPMDK が書いた OUTCAR は ASE や pymatgen で読める？
    a: 読める。0.6.0 の OUTCAR と vasprun.xml は ase.io.read と pymatgen の Outcar・Vasprun で読め、MD の XDATCAR も ASE で読める。
  - q: PSTRESS の扱いは VASP と同じ？
    a: 同じだ。VPMDK は PSTRESS の計算を VASP の約束どおりに書き、OSZICAR の F= と E0= には P·V の項が入り、応力の行には入らない。MD では VASP 6.5.1 の出力と 1 行ずつ比べて確かめてある。
  - q: phonopy や VTST のスクリプトで結果を読める？
    a: 読める。IBRION = 5・6・7・8 の計算の力定数は phonopy --fc vasprun.xml で読め、NEB のイメージのフォルダは nebresults.pl で読める。
  - q: VASP 本体の学習済みポテンシャルの機能とどう違う？
    a: VASP の汎用の学習済み力場の機能は VASP の中で動き、VASP 6.5 以降のライセンスが要る。VPMDK は VASP なしで動き、BCAR の 1 行で 26 種のバックエンドを切り替えられる。
  - q: VPMDK は VASP Software GmbH と関係がある？
    a: 関係はない。VASP のファイル形式を再現している独立のプロジェクトで、プログラムそのものとは無関係だ。
  - q: VPMDK を引用するには？
    a: 全版をまとめた Zenodo の concept DOI、doi:10.5281/zenodo.20236617 を引用する。
---

# VPMDK：VASP の入力から VASP の出力まで、計算だけを機械学習ポテンシャルで

*対象は VPMDK @VPMDK_RELEASE@ 以降。2026-11-30 に、PyPI の VPMDK @VPMDK_RELEASE@ で確認した。*

[VPMDK](https://github.com/klxuyfk/VPMDK) は、VASP の計算フォルダのまま機械学習ポテンシャル（MLP）を動かすツールだ。
`INCAR`・`POSCAR`・`KPOINTS`・`POTCAR` は今のまま置いておき、ポテンシャルを指定する `BCAR` を 1 つ足すだけでよい。
VASP を起動するところで `vpmdk` と打てば、`OUTCAR`・`OSZICAR`・`CONTCAR`・`vasprun.xml`、分子動力学なら `XDATCAR` が VASP の形式で書かれる。
phonopy・VTST のスクリプト・ASE・pymatgen は、それを VASP の出力と同じように読む。VASP そのものは動かさないので、VASP のライセンスは関係しない。

<!-- more -->

## VASP のフォルダで MLP を動かすには？

ポテンシャルを 1 つ一緒に入れ、フォルダに移って `vpmdk` と打つ。

```bash
pip install vpmdk chgnet
cd my_calc        # VASP と同じ INCAR・POSCAR（と KPOINTS・POTCAR）
vpmdk
```

前に `mpirun` は付けない。VPMDK は Python のプロセス 1 つで動き、PyTorch が GPU を見つければ GPU を使う。
セルごと緩和するなら、`INCAR` はこれくらいで足りる。

```text
IBRION = 2
ISIF   = 3
NSW    = 100
EDIFFG = -0.02
```

`BCAR` が無ければ CHGNet で計算する。`KPOINTS`・`WAVECAR`・`CHGCAR` は置いたままでよく、使わない旨の注意が出るだけだ。
`POTCAR` からは元素名だけを読む。`ENCUT` や `ISMEAR` のようにポテンシャルには関係しないタグは、警告を出して無視する。

たくさんのフォルダを順に回すスクリプトでは、フォルダに移らずに `vpmdk --dir path/to/calc` と書くこともできる。

## どの VASP のファイルを読み書きする？

| ファイル | 向き | VPMDK での扱い |
|---|---|---|
| `POSCAR` | 読む | 構造 |
| `INCAR` | 読む | 計算の種類を決める（後述） |
| `BCAR` | 読む | VPMDK 独自のファイル。ポテンシャル・モデル・デバイス |
| `POTCAR` | 読む（任意） | 元素名だけ |
| `KPOINTS`・`WAVECAR`・`CHGCAR` | 使わない | 注意を表示する |
| `CONTCAR` | 書く | 最終構造 |
| `OUTCAR` | 書く | 各ステップのエネルギー・力・応力（VASP と同じ並び） |
| `OSZICAR` | 書く | イオンのステップごとに 1 行 |
| `vasprun.xml` | 書く | 同じ内容の XML。phonopy 向けの力定数も入る |
| `XDATCAR` | 書く | 分子動力学の軌跡 |
| `CHGCAR` | 書く（任意） | 電荷密度のモデルと `WRITE_CHGCAR` を指定したときだけ |

## 出力を読める道具は？

次の組み合わせは、VPMDK 0.6.0 で実際に動かして確かめた。

| 道具 | 読むもの | 試した例 |
|---|---|---|
| phonopy | `IBRION = 5/6/7/8` の計算の `vasprun.xml`（`phonopy --fc vasprun.xml`） | Si のフォノン |
| VTST のスクリプト | NEB のイメージのフォルダ（`nebresults.pl`） | Al の空孔の移動 |
| ASE | `OUTCAR`・`vasprun.xml`・`XDATCAR`（`ase.io.read`） | 緩和と MD |
| pymatgen | `Vasprun`・`Outcar` | 緩和と MD |
| Bader 解析 | 電荷密度のモデルで書いた `CHGCAR` | AlP の Bader 電荷 |

`PSTRESS` の約束も VASP に合わせてある。`OSZICAR` の `F=`・`E0=` と `OUTCAR` のエンタルピーの行には P·V の項が入り、応力の行には入らない。
分子動力学では VASP 6.5.1 の出力と 1 行ずつ比べて確かめた。緩和も同じ約束で書く。

## MACE や SevenNet に切り替えるには？

`INCAR` の隣に `BCAR` を置く。`INCAR` は書き換えない。

```ini
MLP=MACE
MODEL=/path/to/mace-model.model
DEVICE=cuda
```

```ini
MLP=SEVENNET
MODEL=7net-0
```

`MLP` がバックエンド、`MODEL` がチェックポイントかモデル名、`DEVICE` が `cpu` か `cuda` だ（書かなければ自動で決まり、GRACE はこの指定を使わない）。
VPMDK 0.6.0 のバックエンドは 26 種ある。

`CHGNET`、`MATGL`（M3GNet）、`MACE`、`MACE_SOYO`、`SEVENNET`、`ORB`、`MATTERSIM`、`FAIRCHEM`（FAIRChem v2 と UMA。`ESEN` は別名、v1 系のチェックポイントは `FAIRCHEM_V1`）、
`GRACE`、`DEEPMD`（DPA 系を含む）、`NEQUIP`、`ALLEGRO`、`NEQUIX`、`ALIGNN`（ALIGNN-FF）、`MATLANTIS`、`EQNORM`、
`MATRIS`、`ALPHANET`、`HIENET`、`FLASHTP`、`BAM`、`PROPHET`、`UPET`、`TACE`、`EQUFLASH`、`EQUIFORMER_V3`。

バックエンドごとに Python のパッケージが別に要り、求める PyTorch の版はたいてい揃っていない。ポテンシャルの系統ごとに環境を分けておくと、インストールで困ることはほとんどない。
ライセンスはパッケージとモデルの重みで違い、非商用に限るものもある。`MODEL` の書き方と既定値は[バックエンドの文書](https://klxuyfk.github.io/VPMDK/reference/backends/)にある。

## INCAR でどの計算ができる？

| `INCAR` | 計算 |
|---|---|
| `IBRION < 0`（または `NSW = 0`） | 1 点計算：エネルギー・力・応力 |
| `IBRION = 1, 2, 3` と `ISIF` | 原子位置やセルの緩和（`EDIFFG` で止める） |
| `IBRION = 0` と `TEBEG`・`POTIM`・`MDALGO` | 分子動力学 |
| `IBRION = 5` か `6`（`POTIM`・`NFREE`） | 有限変位の力定数 |
| `IBRION = 7` か `8` | VASP の線形応答と同じ形式の力定数 |
| イメージのフォルダ `00/ 01/ …` と `IMAGES` | VTST 流の NEB（climbing image は `LCLIMB = .TRUE.` のときだけ。既定では使わない） |

`ISIF` の値ごとの扱いは [INCAR の文書](https://klxuyfk.github.io/VPMDK/reference/incar-tags/)にある。

## ファイルを使わずに Python から使える？

使える。Python API は `ase.Atoms` を受け取り、既定では VASP のファイルを書かない。

```python
from ase.io import read
import vpmdk

atoms = read("POSCAR")
backend = vpmdk.BackendConfig(mlp="CHGNET", device="cpu")
result = vpmdk.single_point(atoms, backend)
relaxed = vpmdk.relax(atoms, backend, steps=200, fmax=0.02)
```

同じ構造でポテンシャルを比べたいときは、`mlp=` を変えるだけだ。詳しくは [Python API の文書](https://klxuyfk.github.io/VPMDK/user-guide/python-api/)にある。

## 短い計算を何度も回すとき、モデルの読み込みを省くには？

サーバーモードを使う（Linux や macOS などの POSIX 環境）。サーバーがモデルを 1 つメモリに置いたまま、フォルダを 1 つずつ受け付ける。

```bash
cd model_config      # BCAR がある
vpmdk serve --daemon
cd ../calc_001
vpmdk run
vpmdk stop
```

タイムアウトや後始末は[サーバーモードの文書](https://klxuyfk.github.io/VPMDK/user-guide/server-mode/)にまとめてある。

## 注意すること

- MLP は DFT ではない。汎用ポテンシャルが自分の系で外れることはあるので、エネルギー・障壁・フォノン振動数を使う前に、いくつかの参照計算と比べておきたい。
- VPMDK が真似ているのは VASP のファイル形式で、プログラムではない。VASP は VASP Software GmbH の登録商標で、VPMDK はこの会社と関係がない。
- サーバーが同時に扱える計算は 1 つだ。

## よくある質問

### VPMDK を使うのに VASP のライセンスは要る？

要らない。VPMDK は VASP を一切動かさず、VASP 形式のファイルを読み書きして、機械学習ポテンシャルを ASE 経由で計算する。

### 今の INCAR と POSCAR をそのまま使える？

使える。VPMDK は計算の種類を決めるタグ（IBRION・ISIF・NSW・EDIFFG・POTIM と MD・NEB のタグ）を読み、ENCUT や ISMEAR のような電子状態のタグは警告を出して無視する。KPOINTS は置いたままでよく、使わない。

### VASP の代わりに VPMDK を動かすには？

計算フォルダに移り、VASP を起動するところで vpmdk と打つ。mpirun は付けない。VPMDK は Python のプロセス 1 つで動く。

### GPU は使える？

使える。PyTorch が GPU を見つければ GPU で動く。BCAR に DEVICE を書かなければ自動で決まり、DEVICE=cpu や DEVICE=cuda で固定できる。

### どの機械学習ポテンシャルに対応している？

0.6.0 では 26 種のバックエンドに対応していて、CHGNet・MACE・SevenNet・ORB・MatterSim・FAIRChem・GRACE・DeePMD・NequIP・Allegro などがある。BCAR の MLP の行で選ぶ。

### BCAR が無いときはどのポテンシャルになる？

CHGNet になる。PyTorch が GPU を認識していれば GPU、無ければ CPU で動く。

### VPMDK が書いた OUTCAR は ASE や pymatgen で読める？

読める。0.6.0 の OUTCAR と vasprun.xml は ase.io.read と pymatgen の Outcar・Vasprun で読め、MD の XDATCAR も ASE で読める。

### PSTRESS の扱いは VASP と同じ？

同じだ。VPMDK は PSTRESS の計算を VASP の約束どおりに書き、OSZICAR の F= と E0= には P·V の項が入り、応力の行には入らない。MD では VASP 6.5.1 の出力と 1 行ずつ比べて確かめてある。

### phonopy や VTST のスクリプトで結果を読める？

読める。IBRION = 5・6・7・8 の計算の力定数は phonopy --fc vasprun.xml で読め、NEB のイメージのフォルダは nebresults.pl で読める。

### VASP 本体の学習済みポテンシャルの機能とどう違う？

VASP の汎用の学習済み力場の機能は VASP の中で動き、VASP 6.5 以降のライセンスが要る。VPMDK は VASP なしで動き、BCAR の 1 行で 26 種のバックエンドを切り替えられる。
VASP の側の説明は、VASP wiki の [Running universal machine-learned force fields](https://www.vasp.at/wiki/index.php/Running_universal_machine-learned_force_fields) にある。

### VPMDK は VASP Software GmbH と関係がある？

関係はない。VASP のファイル形式を再現している独立のプロジェクトで、プログラムそのものとは無関係だ。

### VPMDK を引用するには？

全版をまとめた Zenodo の concept DOI、doi:10.5281/zenodo.20236617 を引用する。

## リンク

- 文書：[klxuyfk.github.io/VPMDK](https://klxuyfk.github.io/VPMDK/)
- ソースと不具合の報告：[github.com/klxuyfk/VPMDK](https://github.com/klxuyfk/VPMDK)
- PyPI：[pypi.org/project/vpmdk](https://pypi.org/project/vpmdk/)
- Zenodo：[doi:10.5281/zenodo.20236617](https://doi.org/10.5281/zenodo.20236617)
