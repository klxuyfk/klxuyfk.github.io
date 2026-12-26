---
date:
  created: 2026-12-01
  updated: 2026-12-26
slug: vpmdk-introduction
description: >-
  VASP の入力フォルダをそのまま使い、DFT の代わりに機械学習ポテンシャルで計算する。BCAR を 1 つ足して vpmdk と打てば、phonopy・VTST・ASE・pymatgen で読める OUTCAR・CONTCAR・vasprun.xml が出力される。VASP のライセンスは要らない。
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
    a: 要らない。VPMDK は VASP を一切動かさない。VASP 形式のファイルを読み書きし、計算は ASE を通して機械学習ポテンシャルで行う。
  - q: 機械学習ポテンシャルとは何か？
    a: DFT の計算結果で学習したモデルで、電子状態を解かずに、構造のエネルギー・各原子に働く力・応力を返すため、1 回の計算が DFT よりずっと軽い。CHGNet や MACE のような汎用ポテンシャルは多くの物質のデータで学習済みなので、自分で学習させなくても使える。ただし、対象の系での誤差は確かめる必要がある。
  - q: 今の INCAR と POSCAR をそのまま使える？
    a: ほぼそのまま使える。VPMDK は計算の種類を決めるタグ（IBRION・ISIF・NSW・EDIFFG・POTIM と、MD・NEB のタグ）を読み、ENCUT・ISMEAR・ISPIN のような電子状態に関わるタグはメッセージを出して無視する。注意が要るのは NEB で、LCLIMB = .TRUE. と書かないと VPMDK はふつうの NEB を実行する（VTST の既定は climbing image）。
  - q: VASP の代わりに VPMDK を動かすには？
    a: 計算フォルダに移り、VASP を起動していたコマンドの代わりに vpmdk と打つ。mpirun は付けない。VPMDK は 1 つの Python プロセスで動く。
  - q: GPU は使える？
    a: 使える。PyTorch が GPU を認識すれば GPU で動く。BCAR に DEVICE を書かなければ自動で決まり、DEVICE=cpu や DEVICE=cuda と書けば固定できる。
  - q: どの機械学習ポテンシャルに対応している？
    a: 0.6.2 は 32 種のバックエンド（ポテンシャルの種類ごとに計算を担う Python パッケージ）に対応しており、CHGNet・MACE・SevenNet・ORB・MatterSim・FAIRChem・GRACE・DeePMD・NequIP・Allegro などを使える。どれを使うかは BCAR の MLP の行で選ぶ。選んだバックエンドのパッケージは、VPMDK と同じ Python 環境に入れておく。
  - q: BCAR が無いときはどのポテンシャルになる？
    a: CHGNet になる。PyTorch が GPU を認識していれば GPU、していなければ CPU で動く。
  - q: VPMDK でできないことは？
    a: 電子状態が必要な量は一切計算できない。バンドギャップ、状態密度、磁気秩序、DFT+U の効果は、機械学習ポテンシャルでは扱えない。MAGMOM は受け付けるが、結果には影響しない。CHGCAR を書き出すのは、電荷密度のモデルを別に入れたときだけである。
  - q: VPMDK が書き出した OUTCAR は ASE や pymatgen で読める？
    a: 読める。0.6.0 が書き出す OUTCAR と vasprun.xml は、ase.io.read と pymatgen の Outcar・Vasprun で読める。MD の XDATCAR も ASE で読める。
  - q: PSTRESS の扱いは VASP と同じ？
    a: PSTRESS を指定した計算の結果は、VASP と同じ規約で書き出す。OSZICAR の F= と E0= には P·V の項が入り、応力の行には入らない。MD では、どの行に P·V が入るかを、同じ入力で VASP 6.5.1 を実行した結果と比べて確かめてある。構造緩和も同じ規約で書き出すが、VASP との比較はしていない。
  - q: phonopy や VTST のスクリプトで結果を読める？
    a: 読める。IBRION = 5・6・7・8 で求めた力定数は phonopy --fc vasprun.xml で、NEB のイメージのフォルダは nebresults.pl で読める。
  - q: VASP 本体の学習済みポテンシャルの機能とどう違う？
    a: VASP で汎用の機械学習力場を使うためのインターフェースは VASP 本体の中で動き、VASP 6.5 以降のライセンスが要る。VPMDK は VASP なしで動き、BCAR の 1 行で 32 種のバックエンドを切り替えられる。
  - q: VPMDK は VASP Software GmbH と関係がある？
    a: 関係はない。VPMDK は、VASP のプログラムではなくファイル形式を再現した独立のプロジェクトで、同社とは関係がない。
  - q: VPMDK を引用するには？
    a: 全バージョンをまとめた Zenodo の concept DOI（doi:10.5281/zenodo.20236617）を引用する。
---

# VPMDK：VASP の入力から VASP の出力まで、計算だけを機械学習ポテンシャルで

*対象は VPMDK @VPMDK_RELEASE@ 以降。使ったバージョンと計算機は[動作を確認した環境](#env)にまとめた。*

VASP の入力フォルダと、VASP の出力を読むツール（phonopy、VTST のスクリプト、ASE、pymatgen）がすでに手元にあるとする。DFT の代わりに機械学習ポテンシャル（MLP）を試したいとき、ふつうは ASE を使った Python スクリプトに書き直すことになる。
[VPMDK](https://github.com/klxuyfk/VPMDK) を使えば、その書き直しが要らない。
`INCAR`・`POSCAR`・`KPOINTS`・`POTCAR` はそのまま置いておき、ポテンシャルを指定する `BCAR` を 1 つ足して、VASP を起動していたコマンドの代わりに `vpmdk` と打つだけだ。
フォルダには `OUTCAR`・`OSZICAR`・`CONTCAR`・`vasprun.xml`（分子動力学なら `XDATCAR` も）が VASP の形式で書き出され、先に挙げたツールはそれを VASP の出力と同じように読める。
下の例では、CHGNet による Si のセルの構造緩和が、プログラムの起動を含めて約 4 秒で終わる（GPU で 4.2 秒、CPU 4 コアで 3.9 秒。大半は Python の起動とモデルの読み込みにかかる時間である）。VASP 本体は動かさないので、VASP のライセンスは要らない。
ただし MLP は DFT ではない。電子状態に関わる量は得られず、エネルギーは DFT と比べてから使う必要がある。

<!-- more -->

## 対象読者

- **VASP をふだん使っている人：** 手元の入力と後処理をそのまま使って、手早く下調べ（構造の予備緩和、スクリーニング、フォノン、NEB の経路）をしたい人。
- **VASP を使ったことがない人：** [ひととおりの例](#example)をそのまま順にたどればよい。出てくるファイルは[背景](#background)で説明する。VASP をインストールする必要はない。

用意するのは、Python が動く Linux か macOS（Windows なら WSL）だ。GPU は無くてもよい。この例のような小さなセルでは、GPU でも CPU でもかかる時間はほとんど変わらない。

## 2 分でわかる背景 {#background}

**機械学習ポテンシャルとは：** DFT は電子状態を解いてエネルギーと力を求めるので、正確だが遅い。
MLP は多数の DFT 計算の結果で学習したモデルで、原子の位置から、構造のエネルギー・各原子に働く力・応力を直接予測するため、1 回の計算がずっと軽い。
CHGNet や MACE のような**汎用ポテンシャル**は、多くの物質の DFT データで学習済みなので、自分で学習させなくても使える。その代わり、対象の系での誤差は自分で確かめる必要がある。

**VPMDK の位置づけ：**

```text
POSCAR + INCAR (+ BCAR) ──> vpmdk ──> ASE の calculator（CHGNet、MACE など）
                              │
                              └──> CONTCAR, OUTCAR, OSZICAR, vasprun.xml ──> phonopy, VTST, ASE, pymatgen
```

`INCAR` で何を計算するか（構造緩和、分子動力学、力定数、NEB）を、`POSCAR` で構造を、`BCAR` でどのポテンシャルを使うかを指定する。
ASE の calculator とは、原子構造を渡すとエネルギー・力・応力を返すオブジェクトである。

## ひととおりの例 {#example}

既定のポテンシャルである CHGNet で、Si のセルを構造緩和する。

```bash
pip install vpmdk chgnet
mkdir my_calc
python -c 'from ase.build import bulk; bulk("Si", "diamond", a=5.43).write("my_calc/POSCAR", format="vasp", direct=True)'
```

この `POSCAR` は、ダイヤモンド構造の Si の基本単位胞（2 原子）である。中身は、コメント行、倍率、格子ベクトル 3 本（Å）、元素、原子数、原子の位置（格子ベクトルに対する割合）の順に並ぶ。
次の `INCAR` をテキストエディタで作り、`my_calc/` に保存する。

```text
IBRION = 2
ISIF   = 3
NSW    = 100
EDIFFG = -0.02
```

| タグ | 意味 |
|---|---|
| `IBRION = 2` | 構造緩和をする（VPMDK は `IBRION` が 1・2・3 のどれでも ASE の BFGS で最適化する） |
| `ISIF = 3` | 原子を動かし、セルの形と体積も変える |
| `NSW = 100` | 最大 100 ステップ |
| `EDIFFG = -0.02` | すべての原子の力が 0.02 eV/Å を下回ったら止める（負の値は、力で収束を判定するという意味） |

```bash
cd my_calc && vpmdk
```

`vpmdk` の前に `mpirun` は付けない。VPMDK は 1 つの Python プロセスで動き、PyTorch が GPU を認識すれば GPU を使う。`BCAR` が無ければ CHGNet で計算する。
下の実行例では、VASP の `INCAR` によくある `ENCUT = 520` と `ISPIN = 2` も入れておき、こうしたタグがどう扱われるかを確かめた。PyTorch の警告が数行出たあと、画面には次のように表示される。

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

番号の付いた各行が構造緩和の 1 ステップに当たり、`F=` はセルのエネルギー（eV）である。
コマンド全体の実行時間は、GPU（NVIDIA TITAN V、`BCAR` に `DEVICE=cuda`）で 4.2 秒、CPU 4 コアで 3.9 秒だった。2 原子の構造緩和ではポテンシャルを呼び出す回数が少なく、時間の大半を Python の起動とモデルの読み込みが占めるので、GPU を使っても速くならない（CPU のほうがわずかに速い）。最終エネルギーは GPU と CPU で一致し、−10.62765694 eV だった。
`my_calc/` には `CONTCAR`（緩和後の構造）、`OUTCAR`、`OSZICAR`、`vasprun.xml` が出力される。後で挙げるツールはどれもこれらを読める。ASE で読む例を次に示す。

```python
from ase.io import read
print(read("my_calc/OUTCAR").get_potential_energy())   # -10.62765694 eV
cell = read("my_calc/CONTCAR").cell
print(cell.lengths()[0] * 2 ** 0.5)                    # 5.4607 Å（立方晶の格子定数）
```

基本単位胞の格子ベクトルの長さは、立方晶の慣用単位胞（8 原子）の格子定数 a の 1/√2 なので、√2 を掛けて a に換算している。

CHGNet による Si の格子定数は 5.461 Å で、室温での実測値は 5.431 Å である。

多数のフォルダの計算を順に実行するスクリプトでは、各フォルダに移ってから `vpmdk` を実行する。

```bash
for d in calc_*/; do (cd "$d" && vpmdk); done
```

## VASP のどのファイルを読み書きする？

| ファイル | 読み書き | VPMDK での扱い |
|---|---|---|
| `POSCAR` | 読む | 構造 |
| `INCAR` | 読む | 計算の種類を決める（後述） |
| `BCAR` | 読む | VPMDK 独自のファイル。ポテンシャル・モデル・デバイスを指定する |
| `POTCAR` | 読む（任意） | 元素名だけを使う |
| `KPOINTS`・`WAVECAR`・`CHGCAR` | 使わない | 注意を表示する |
| `CONTCAR` | 書き出す | 最終構造 |
| `OUTCAR` | 書き出す | 各ステップのエネルギー・力・応力（VASP と同じ並び） |
| `OSZICAR` | 書き出す | イオンステップごとに 1 行 |
| `vasprun.xml` | 書き出す | 同じ内容の XML。phonopy 向けの力定数も入る |
| `XDATCAR` | 書き出す | 分子動力学の軌跡 |
| `CHGCAR` | 書き出す（任意） | 電荷密度のモデルと `WRITE_CHGCAR` を指定したときだけ |

## 出力を読めるツールは？

次の組み合わせは、VPMDK 0.6.0 で実際に動かして確かめた。

| ツール | 読むもの | 確認した例 |
|---|---|---|
| phonopy | `IBRION = 5/6/7/8` の計算の `vasprun.xml`（`phonopy --fc vasprun.xml`） | Si のフォノン |
| VTST のスクリプト | NEB のイメージのフォルダ（`nebresults.pl`） | Al の空孔の移動 |
| ASE | `OUTCAR`・`vasprun.xml`・`XDATCAR`（`ase.io.read`） | 構造緩和と MD |
| pymatgen | `Vasprun`・`Outcar` | 構造緩和と MD |
| Bader 解析 | 電荷密度のモデルで書き出した `CHGCAR` | AlP の Bader 電荷 |

`PSTRESS` を指定したときの出力の規約も VASP に合わせてある。`OSZICAR` の `F=`・`E0=` と `OUTCAR` のエンタルピーの行には P·V の項が入り、応力の行には入らない。
分子動力学では、どの行に P·V が入るかを、同じ入力で VASP 6.5.1 を実行した結果と比べて確かめた。構造緩和も同じ規約で書き出すが、VASP との比較はしていない。

## MACE や SevenNet に切り替えるには？

`INCAR` と同じフォルダに `BCAR` を置く。`INCAR` は書き換えなくてよい。

```ini
MLP=MACE
MODEL=/path/to/mace-model.model
DEVICE=cuda
```

```ini
MLP=SEVENNET
MODEL=7net-0
```

`MLP` でバックエンド（ポテンシャルの種類ごとに計算を担う Python パッケージ）を、`MODEL` でチェックポイントかモデル名を、`DEVICE` で `cpu` か `cuda` を指定する（`DEVICE` を書かなければ自動で決まる。GRACE はこの指定を使わない）。
VPMDK 0.6.2 が対応するバックエンドは次の 32 種である。

`CHGNET`、`MATGL`（M3GNet）、`MACE`、`MACE_SOYO`、`SEVENNET`、`ORB`、`MATTERSIM`、`FAIRCHEM`（FAIRChem v2 と UMA。`ESEN` でも指定でき、v1 系のチェックポイントには `FAIRCHEM_V1` を使う）、
`GRACE`、`DEEPMD`（DPA 系を含む）、`NEQUIP`、`ALLEGRO`、`NEQUIX`、`ALIGNN`（ALIGNN-FF）、`MATLANTIS`、`EQNORM`、
`MATRIS`、`ALPHANET`、`HIENET`、`FLASHTP`、`BAM`、`PROPHET`、`UPET`、`TACE`、`EQUFLASH`、`EQUIFORMER_V3`、
`BAM_V2`、`HYFF`、`MENA`、`MOBIUS`、`ILMLIP`、`ATOMICFLOW`。

バックエンドごとに別の Python パッケージが必要で、それぞれが求める PyTorch のバージョンは食い違うことが多い。
ポテンシャルの種類ごとに環境を分けておけば、インストールで困ることはほとんどない（`python -m venv ~/venv-mace && source ~/venv-mace/bin/activate` で環境を作って有効にしたあと、`pip install vpmdk` で VPMDK を入れ、続けてバックエンドのパッケージを入れる）。
どれから試すか迷うなら、このブログの例で使っている CHGNet（既定）と MACE から始めればよい。
ライセンスはパッケージやモデルの重みごとに異なり、非商用に限るものもある。`MODEL` の書き方と既定値は[バックエンドのドキュメント](https://klxuyfk.github.io/VPMDK/reference/backends/)にある。

## INCAR でどの計算ができる？

| `INCAR` | 計算 |
|---|---|
| `IBRION < 0`（または `NSW = 0`） | 一点計算：エネルギー・力・応力 |
| `IBRION = 1, 2, 3` と `ISIF` | 原子位置やセルの構造緩和（`EDIFFG` で収束を判定する。3 つとも ASE の BFGS） |
| `IBRION = 0` と `TEBEG`・`POTIM`・`MDALGO`・`SMASS` | 分子動力学（セルは固定）。0.6.2 以降、`SMASS` の意味は VASP と同じで、`MDALGO` が 0 か 2 のとき、`SMASS` を省くと熱浴なし（NVE）、`SMASS = 0` で温度一定になる |
| `IBRION = 5` か `6`（`POTIM`・`NFREE`） | 有限変位による力定数 |
| `IBRION = 7` か `8` | `IBRION = 5`・`6` と同じ有限変位の力定数を、VASP の線形応答と同じ形式で書き出す（DFPT ではない） |
| イメージのフォルダ `00/ 01/ …` と `IMAGES` | VTST 方式の NEB（climbing image は `LCLIMB = .TRUE.` のときだけ使う。既定では使わない） |

`ENCUT`・`ISMEAR`・`ISPIN`・`LDAU` のように電子状態にだけ関わるタグは、メッセージを出して無視する。
`MAGMOM` は読み込んで各原子に設定するが、対応しているポテンシャルはどれも初期磁気モーメントを使わないため、強磁性と反強磁性の配置は同じ結果になる。`MAGMOM` を指定すると、VPMDK はそのことを警告で知らせる。
`ISIF` の値ごとの扱いは [INCAR のドキュメント](https://klxuyfk.github.io/VPMDK/reference/incar-tags/)にある。

## ファイルを介さずに Python から呼び出せる？

呼び出せる。Python API は `ase.Atoms` を受け取り、既定では VASP のファイルを書き出さない。

```python
from ase.io import read
import vpmdk

atoms = read("POSCAR")
backend = vpmdk.BackendConfig(mlp="CHGNET", device="cpu")
result = vpmdk.single_point(atoms, backend)
relaxed = vpmdk.relax(atoms, backend, steps=200, fmax=0.02)
```

同じ構造でポテンシャルを比べたいときは、`mlp=` を変えるだけでよい。詳しくは [Python API のドキュメント](https://klxuyfk.github.io/VPMDK/user-guide/python-api/)にある。

## 短い計算を何度も実行するとき、モデルの読み込みを省くには？

サーバーモードを使う（Linux や macOS などの POSIX 環境に限る）。常駐サーバーがモデルを 1 つメモリに読み込んだまま、計算フォルダを 1 つずつ受け付ける。

```bash
cd model_config      # BCAR がある
vpmdk serve --daemon
cd ../calc_001
vpmdk run
vpmdk stop
```

タイムアウトや後始末については[サーバーモードのドキュメント](https://klxuyfk.github.io/VPMDK/user-guide/server-mode/)にまとめてある。

## 注意すること

- **MLP は DFT ではない。** 汎用ポテンシャルは対象の系で誤差が大きくなることがあるので、エネルギー・障壁・フォノン振動数は、いくつかの参照計算と比べてから使う。
- **電子状態に関わる量は得られない。** バンドギャップ、状態密度、磁気秩序、DFT+U の効果は、機械学習ポテンシャルでは扱えない。`CHGCAR` を書き出すのは、電荷密度のモデルを別に入れたときだけである。
- **NEB の既定値が VTST と 1 点違う。** `LCLIMB = .TRUE.` が無いと、VPMDK はふつうの NEB を実行して警告を出す（VTST の既定は climbing image）。
- **再現しているのはファイル形式であり、VASP のプログラムではない。** VASP は VASP Software GmbH の登録商標で、VPMDK は同社とは関係がない。
- **サーバーモードでは、同時に扱える計算は 1 つだけである。**

## この記事の用語

| 用語 | 意味 |
|---|---|
| MLP、汎用ポテンシャル | 機械学習ポテンシャル。汎用ポテンシャルは多くの物質のデータで学習済みのもの |
| バックエンド | ポテンシャルの種類ごとに計算を担う Python パッケージ（CHGNet、MACE など） |
| 構造緩和 | 力が 0 になるまで原子（とセル）を動かすこと |
| 一点計算 | 構造を固定して、エネルギー・力・応力を 1 回だけ求めること |
| NEB | nudged elastic band。2 つの構造のあいだのエネルギー障壁を求める方法 |
| 力定数 | 原子を単位長さだけ動かしたときに生じる力。phonopy はこれからフォノン振動数を求める |

## 動作を確認した環境 {#env}

| | バージョン・型番 |
|---|---|
| VPMDK | @VPMDK_RELEASE@（PyPI） |
| CHGNet | モデル v0.3.0（chgnet 0.4.2） |
| MACE-MPA-0 | medium モデル（mace-torch 0.3.14） |
| phonopy | 3.5.1 |
| VTST のスクリプト | vtstscripts-1040 |
| ASE | 3.27.0 |
| pymatgen | 2025.10.7 |
| PyTorch | 2.8.0（GPU では CUDA 12.6 対応のビルド） |
| Python | 3.13 |
| `PSTRESS` の比較 | VASP 6.5.1 |
| 計算機 | CPU は AMD Ryzen 9 5950X、GPU は NVIDIA TITAN V（12 GB） |

## よくある質問

### VPMDK を使うのに VASP のライセンスは要る？

要らない。VPMDK は VASP を一切動かさない。VASP 形式のファイルを読み書きし、計算は ASE を通して機械学習ポテンシャルで行う。

### 機械学習ポテンシャルとは何か？

DFT の計算結果で学習したモデルで、電子状態を解かずに、構造のエネルギー・各原子に働く力・応力を返すため、1 回の計算が DFT よりずっと軽い。CHGNet や MACE のような汎用ポテンシャルは多くの物質のデータで学習済みなので、自分で学習させなくても使える。ただし、対象の系での誤差は確かめる必要がある。

### 今の INCAR と POSCAR をそのまま使える？

ほぼそのまま使える。VPMDK は計算の種類を決めるタグ（IBRION・ISIF・NSW・EDIFFG・POTIM と、MD・NEB のタグ）を読み、ENCUT・ISMEAR・ISPIN のような電子状態に関わるタグはメッセージを出して無視する。注意が要るのは NEB で、LCLIMB = .TRUE. と書かないと VPMDK はふつうの NEB を実行する（VTST の既定は climbing image）。

### VASP の代わりに VPMDK を動かすには？

計算フォルダに移り、VASP を起動していたコマンドの代わりに vpmdk と打つ。mpirun は付けない。VPMDK は 1 つの Python プロセスで動く。

### GPU は使える？

使える。PyTorch が GPU を認識すれば GPU で動く。BCAR に DEVICE を書かなければ自動で決まり、DEVICE=cpu や DEVICE=cuda と書けば固定できる。

### どの機械学習ポテンシャルに対応している？

0.6.2 は 32 種のバックエンド（ポテンシャルの種類ごとに計算を担う Python パッケージ）に対応しており、CHGNet・MACE・SevenNet・ORB・MatterSim・FAIRChem・GRACE・DeePMD・NequIP・Allegro などを使える。どれを使うかは BCAR の MLP の行で選ぶ。選んだバックエンドのパッケージは、VPMDK と同じ Python 環境に入れておく。

### BCAR が無いときはどのポテンシャルになる？

CHGNet になる。PyTorch が GPU を認識していれば GPU、していなければ CPU で動く。

### VPMDK でできないことは？

電子状態が必要な量は一切計算できない。バンドギャップ、状態密度、磁気秩序、DFT+U の効果は、機械学習ポテンシャルでは扱えない。MAGMOM は受け付けるが、結果には影響しない。CHGCAR を書き出すのは、電荷密度のモデルを別に入れたときだけである。

### VPMDK が書き出した OUTCAR は ASE や pymatgen で読める？

読める。0.6.0 が書き出す OUTCAR と vasprun.xml は、ase.io.read と pymatgen の Outcar・Vasprun で読める。MD の XDATCAR も ASE で読める。

### PSTRESS の扱いは VASP と同じ？

PSTRESS を指定した計算の結果は、VASP と同じ規約で書き出す。OSZICAR の F= と E0= には P·V の項が入り、応力の行には入らない。MD では、どの行に P·V が入るかを、同じ入力で VASP 6.5.1 を実行した結果と比べて確かめてある。構造緩和も同じ規約で書き出すが、VASP との比較はしていない。

### phonopy や VTST のスクリプトで結果を読める？

読める。IBRION = 5・6・7・8 で求めた力定数は phonopy --fc vasprun.xml で、NEB のイメージのフォルダは nebresults.pl で読める。

### VASP 本体の学習済みポテンシャルの機能とどう違う？

VASP で汎用の機械学習力場を使うためのインターフェースは VASP 本体の中で動き、VASP 6.5 以降のライセンスが要る。VPMDK は VASP なしで動き、BCAR の 1 行で 32 種のバックエンドを切り替えられる。
VASP 側の説明は、VASP wiki の [Running universal machine-learned force fields](https://www.vasp.at/wiki/index.php/Running_universal_machine-learned_force_fields) にある。

### VPMDK は VASP Software GmbH と関係がある？

関係はない。VPMDK は、VASP のプログラムではなくファイル形式を再現した独立のプロジェクトで、同社とは関係がない。

### VPMDK を引用するには？

全バージョンをまとめた Zenodo の concept DOI（doi:10.5281/zenodo.20236617）を引用する。

## リンク

- ドキュメント：[klxuyfk.github.io/VPMDK](https://klxuyfk.github.io/VPMDK/)
- ソースと不具合の報告：[github.com/klxuyfk/VPMDK](https://github.com/klxuyfk/VPMDK)
- PyPI：[pypi.org/project/vpmdk](https://pypi.org/project/vpmdk/)
- Zenodo：[doi:10.5281/zenodo.20236617](https://doi.org/10.5281/zenodo.20236617)
