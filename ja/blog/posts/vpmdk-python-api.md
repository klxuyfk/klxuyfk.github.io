---
date:
  created: 2026-12-18
  updated: 2026-12-26
slug: vpmdk-python-api
description: >-
  ASE のスクリプトで VPMDK の BackendConfig を差し替えるだけで機械学習ポテンシャルを切り替えて比べる方法を、relax・single_point・md・get_calculator などの使い方とともに紹介する。Si・Al・MgO・NaCl を CHGNet と MACE で構造緩和すると、格子定数の実験値からのずれは −0.28〜+1.30 % だった。
categories:
  - VPMDK
translation: /blog/vpmdk-python-api/
about_software:
  - name: VPMDK
    repo: https://github.com/klxuyfk/VPMDK
    programmingLanguage: Python
    license: https://spdx.org/licenses/BSD-3-Clause
faq:
  - q: "Python API とコマンドラインのどちらを使えばよいか？"
    a: "すでに ase.Atoms で作業しているなら Python API を使うとよい。VASP の計算フォルダがすでにある場合や、phonopy・VTST のスクリプトのように VASP のファイルを読むツールに結果を渡す場合は、コマンドラインのほうが手早い。フォルダに移動して vpmdk と入力するだけでよい。"
  - q: "VPMDK の calculator は、各パッケージ自身の ASE の calculator と同じ値を返すか？"
    a: "本記事で確かめた範囲では同じである。Si・Al・MgO・NaCl の一点計算のエネルギーは、vpmdk.get_calculator で得た calculator と、MACECalculator・CHGNetCalculator を直接使った場合とで、出力した小数点以下 8 桁まですべて一致した。"
  - q: "Python API は OUTCAR や vasprun.xml を出力するか？"
    a: "出力しない。single_point・relax・md は Python のオブジェクトを返すだけで、既定では VASP 形式のファイルを書き出さない。これらのファイルが必要な場合は、VaspCompatObserver と、出力を有効にした VaspCompatConfig を渡す。"
  - q: "VPMDK の calculator を、自作の ASE のコードで使えるか？"
    a: "使える。vpmdk.get_calculator(BackendConfig(...)) は通常の ASE の calculator を返すので、どの Atoms にも設定できる。"
  - q: "どのバックエンドがインストールされているかを確かめるには？"
    a: "vpmdk.list_backends() を使う。すべてのバックエンドについて、既定のモデルと、現在の環境でそのパッケージを import できるかどうかを返す。"
---

# ASE で機械学習ポテンシャルを切り替えて比べる（VPMDK）

ASE と Python で計算を組み、複数の機械学習ポテンシャル（MLP）を比べようとすると、まずパッケージごとに読み込みのコードを書き分けなければならない。モデルの読み込み方も、ASE の calculator（原子構造を渡すとエネルギー・力・応力を返すオブジェクト）の作り方も、パッケージによって違うからだ。
[VPMDK](https://github.com/klxuyfk/VPMDK) の Python API では、この違いを `BackendConfig` という 1 つのオブジェクトにまとめてある。`mlp=`（モデルファイルが必要なパッケージでは `model=` も）を変えるだけで、同じ `relax`・`single_point`・`md` の呼び出しのまま、別のポテンシャルで計算できる。
本記事では、Si・Al・MgO・NaCl を CHGNet と MACE-MPA-0 で、それぞれセルの形と大きさも含めて構造緩和する。
8 通りの構造緩和はいずれも GPU で 0.1〜1.0 秒、CPU 2 コアで 0.1〜0.7 秒で収束し、格子定数の実験値からのずれは −0.28〜+1.30 % に収まる。
VASP の計算フォルダがすでにある場合や、phonopy・VTST のように VASP のファイルを読むツールに結果を渡す場合は、Python を書かずにコマンドラインの `vpmdk` を使うほうが手早い。

<!-- more -->

*対象は VPMDK @VPMDK_RELEASE@ 以降。使ったバージョンと計算機は[動作を確認した環境](#env)にまとめた。*

## 対象読者と、この記事で得られるもの

- **ASE を普段から使っている人**は、[最初の例](#switch)に進んでよい。
- **Python は少し書けるが ASE は知らない人**は、先に[背景](#background)を読んでほしい。コードを読むのに必要な ASE の基本概念を 3 つだけ説明する。

読み終えると、4 つの結晶を 2 つのポテンシャルで構造緩和して比較表を出力するスクリプトと、ポテンシャルや対象の構造を追加していくためのひな形が手に入る。

## 2 分でわかる背景 {#background}

**MLP と、本記事で比べる 2 つのポテンシャル：** 機械学習ポテンシャルは DFT 計算のデータで学習したモデルで、電子状態を解かずに、原子の位置からエネルギー・力・応力を予測する。
CHGNet と MACE-MPA-0 はどちらも**汎用ポテンシャル**である。多種多様な物質の DFT データで学習済みなので、自分で学習させなくても使える。2 つは別々の Python パッケージとして提供されており、モデルの読み込み方もそれぞれ異なる。

**ASE の 3 つの基本概念：** ASE（Atomic Simulation Environment）は、原子シミュレーションのための Python ライブラリである。

- `Atoms` は構造を表すオブジェクトである。`bulk("Si", "diamond", a=5.43, cubic=True)` は、8 原子からなる Si の立方体のセル（格子定数 5.43 Å）を作る。
- `atoms.calc` に設定した **calculator** がエネルギーと力を計算する。どの MLP のパッケージにも calculator が用意されている。
- `atoms.copy()` は独立した複製を作る。複製を構造緩和しても、元の構造は変わらない。

**VPMDK の位置づけ：**

```text
自分のスクリプト ──> vpmdk.BackendConfig(mlp="MACE", model=...) ──> vpmdk.relax / single_point / md
                                                                     │
                                      各パッケージの ASE の calculator（mace、chgnet …）──> 結果を Python のオブジェクトで返す
```

## 0. インストール

```bash
pip install vpmdk chgnet mace-torch
curl -LO https://github.com/ACEsuit/mace-foundations/releases/download/mace_mpa_0/mace-mpa-0-medium.model
```

CHGNet のモデルはパッケージに同梱されている。MACE-MPA-0 のモデルは、上のコマンドでダウンロードする。本記事では 2 つのパッケージを同じ環境にインストールした（バージョンは[動作を確認した環境](#env)を参照）。

**前提**

- VPMDK と、比べたい MLP のパッケージ（ここでは CHGNet と MACE）が、同じ Python 環境にインストールされていること。パッケージによって必要な PyTorch のバージョンが異なり、同じ環境に共存できないことがある。その場合は環境ごとに同じスクリプトを実行し、結果を並べて比べる。
- VPMDK 自体の説明は[VPMDK の紹介記事](vpmdk-introduction.md)にある。

## スクリプトを書き直さずにポテンシャルを切り替えるには？ {#switch}

ポテンシャルを `BackendConfig` で 1 回だけ指定し、それを各関数に渡す。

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

`mlp` にはバックエンド（ポテンシャルの種類ごとに計算を担う Python パッケージ）の名前を、`BCAR` の `MLP=` と同じ表記で指定する。`model` にはチェックポイントのパスかモデル名を、`device` には `cpu` か `cuda` を指定する（省略すると自動で選ばれる）。
`relax_cell=True` を指定した `relax` は、ASE の BFGS で原子の位置とセルを同時に最適化する（ASE の `UnitCellFilter` を介する）。応力も力と同じ単位に換算して収束の判定に含め、最大の力が `fmax`（eV/Å）を下回った時点で緩和を止める。

## API で何ができるか？

| 関数 | 戻り値 |
|---|---|
| `vpmdk.get_calculator(backend)` | 自作のコードで使える ASE の calculator |
| `vpmdk.single_point(atoms, backend)` | エネルギー・力・応力 |
| `vpmdk.relax(atoms, backend, relax_cell=..., fmax=..., steps=...)` | 緩和後の構造、各ステップの記録、収束したかどうか |
| `vpmdk.md(atoms, backend, temperature=..., steps=...)` | トラジェクトリ |
| `vpmdk.list_backends()` | すべてのバックエンドと、それぞれの既定のモデル、import できるかどうか |

結果は通常の Python のオブジェクトとして返り、`potential_energy`、`forces`、`stress`、`atoms`、`steps`、`converged` の属性で値を取り出せる。指定しないかぎり、`OUTCAR` や `vasprun.xml` は書き出さない。
本記事で実際に使うのは `relax` と `single_point` で、`md` は参考として一覧に載せた。
なお、`md` は既定では熱浴を使わない（NVE）。`temperature` は初速を決める温度で、その温度を保つには `thermostat` で熱浴も指定する。
VPMDK 0.6.2 以降では、渡した構造に 0 でない速度があればそれを引き継ぎ、初速を作り直さない。毎回作り直すには `initialize_velocities=True` を指定する（0.6.1 以前は、呼び出すたびに作り直していた）。

## 例：4 つの結晶で CHGNet と MACE を比べる

Si・Al・MgO・NaCl を両方のポテンシャルで、セルの形と大きさも含めて構造緩和し（`fmax = 0.005` eV/Å）、慣用単位胞の格子定数を室温の実験値と比べた。

| 結晶 | ポテンシャル | a（Å） | 実験値（Å） | ずれ | ステップ数 | GPU（秒） | CPU 2 コア（秒） |
|---|---|---|---|---|---|---|---|
| Si | CHGNet | 5.461 | 5.431 | +0.55 % | 5 | 0.8 | 0.2 |
| Al | CHGNet | 4.044 | 4.050 | −0.14 % | 3 | 0.1 | 0.1 |
| MgO | CHGNet | 4.256 | 4.212 | +1.05 % | 4 | 0.3 | 0.4 |
| NaCl | CHGNet | 5.695 | 5.640 | +0.97 % | 4 | 0.2 | 0.1 |
| Si | MACE-MPA-0 | 5.467 | 5.431 | +0.67 % | 4 | 1.0 | 0.7 |
| Al | MACE-MPA-0 | 4.039 | 4.050 | −0.28 % | 3 | 0.7 | 0.3 |
| MgO | MACE-MPA-0 | 4.256 | 4.212 | +1.05 % | 4 | 0.9 | 0.7 |
| NaCl | MACE-MPA-0 | 5.713 | 5.640 | +1.30 % | 4 | 0.3 | 0.5 |

8 通りの構造緩和はすべて収束した。ずれは丸める前の格子定数から計算しているため、表の丸めた値から計算し直すと、最後の桁が合わないものがある。
MgO の 2 つの値は同じに見えるが、実際には 4.2561 Å（CHGNet）と 4.2564 Å（MACE-MPA-0）で異なる。
4 つの結晶のうち 3 つは格子定数が室温の実験値より大きく、Al だけはわずかに小さい。実験値には熱膨張と零点振動の効果が含まれるが、静的な計算には含まれない。NaCl のような柔らかい結晶ではこの効果が小さくないので、表のずれをそのままポテンシャルの誤差とみなすことはできない。
また、同じ結晶について DFT 計算をしていないため、それぞれのずれのうち、どれだけがポテンシャルによるもので、どれだけが学習に使われた PBE のデータによるものかは分からない。
2 つのポテンシャルどうしの差は、最も大きい NaCl でも 0.018 Å だった。
この 4 つは単純な結晶なので、表面・欠陥・分子を含む系での差は、対象の系で別途確かめる必要がある。

表の時間は `vpmdk.relax` を 1 回呼び出すのにかかった時間で、GPU（NVIDIA TITAN V、`device="cuda"`）と CPU 2 コアで測った。calculator を作る時間を含み（ログから、呼び出しのたびにモデルを準備し直していることが分かる）、Python の import の時間は含まない。どれも小さなセルで 3〜5 ステップで終わるため、ポテンシャルを呼び出す回数が少なく、時間の大半は `relax` を呼び出すたびに行うモデルの準備に費やされる。そのため、GPU を使っても速くならない。格子定数とステップ数は、GPU と CPU とで、表に示した桁まで一致した。この時間は、大きな構造や対称性の低い構造の計算時間の目安にはならない。時間は、ほかの計算を走らせずに測った参考値で、計算機によって変わる。

**パッケージ自身の calculator との一致：** 別途確かめたところ、4 つの結晶の一点計算のエネルギーは、`vpmdk.get_calculator` で得た calculator と、`MACECalculator`・`CHGNetCalculator` を直接使った場合とで、出力した小数点以下 8 桁まですべて一致した（たとえば MACE-MPA-0 による Si のセルで −43.29905851 eV）。

## スクリプト {#the-script}

表の格子定数とステップ数を出したスクリプトをそのまま載せる（モデルのパスだけ短くした）。表の時間は、同じ呼び出しを 5 回繰り返し、最も短いものを採った。表の GPU の列は、`device="cpu"` を `device="cuda"` に替えて実行した結果である。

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

**出力の例：** PyTorch の警告や、`CHGNet v0.3.0 initialized with 412,525 parameters` のような初期化のメッセージに混じって、次の行が出力された。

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

`conv=True` は、各構造緩和の `converged` の値である。1 原子あたりのエネルギーは、2 つのポテンシャルで最大 0.33 eV（MgO）異なる。異なるポテンシャルのエネルギーを絶対値どうしで比べてはならない。比べるべきなのは、同じポテンシャルで計算したエネルギーの差である。
この出力は CPU 2 コアで別途実行したときのもので、時間の列は表と最大で 2 倍違う（CHGNet の MgO、MACE-MPA-0 の NaCl）。時間は計算機や、そのときの負荷によって変わる。

## calculator を自分のワークフローで使うには？

```python
calc = vpmdk.get_calculator(vpmdk.BackendConfig(mlp="MACE", model="/path/to/model"))
atoms.calc = calc
print(atoms.get_potential_energy())
```

あとは通常の ASE と同じで、ASE の最適化アルゴリズムや `ase.md`、自作の解析にそのまま使える。phonopy の Python API と組み合わせる場合は、変位を与えたセルを自分で作り、この calculator で力を計算して phonopy に渡す。
calculator を 1 回だけ作って多くの構造に使い回せば、構造ごとにモデルを読み込み直さずに済む。

## うまくいかないときは

| 症状 | よくある原因 | 対処 |
|---|---|---|
| 特定のバックエンドで import エラーが出る | その環境にパッケージがインストールされていない | `vpmdk.list_backends()` で import できるものを確かめ、パッケージをインストールする |
| `pip` が PyTorch のバージョンを下げる、または 2 つ目のパッケージをインストールできない | 2 つのパッケージが異なるバージョンの PyTorch を要求している | パッケージごとに環境を分けて同じスクリプトを実行し、出力された表を並べる |
| モデルファイルに関するエラーが出る | `model=` のパスが間違っている | ダウンロードしたファイルを絶対パスで指定する |
| 構造緩和の `converged` が False になる | `steps` が少ない、または収束しにくい構造である | `steps` を増やすか、よりよい初期構造から始める |

## コマンドラインを使うべきなのはどんなときか？

VASP のファイルを別のプログラムが読む場合は、コマンドライン（`cd my_calc && vpmdk`）を使う。別のプログラムとは、たとえば `--fc vasprun.xml` で力定数を読む phonopy（VPMDK は `IBRION = 6` の計算の力定数を `vasprun.xml` に書き出す）、VTST のスクリプト、実行ファイルを起動する構造探索のドライバなどである。
すでに `ase.Atoms` で作業しているなら、Python API が向いている。

## この記事で使う用語

| 用語 | 意味 |
|---|---|
| バックエンド | ポテンシャルの種類ごとに計算を担う Python パッケージ（CHGNet、MACE など） |
| calculator | `Atoms` のエネルギー・力・応力を計算する ASE のオブジェクト |
| `fmax` | 構造緩和を止める力のしきい値（eV/Å） |
| 慣用単位胞 | 立方体のセル（Si では 8 原子）。その一辺の長さが格子定数 `a` である |
| 零点振動 | 0 K でも残る原子の振動。格子をわずかに膨張させるが、静的な計算には含まれない |

## 次のステップ

- **対象の構造で比べる：** [スクリプト](#the-script)の `structures` を対象の構造に置き換え、同じループを実行する。
- **ポテンシャルを追加する：** `vpmdk.list_backends()` で現在の環境で使えるバックエンドを確かめ、`backends` に `BackendConfig` を追加する。
- **VASP のファイルが必要な段階ではコマンドラインに切り替える：** 比べて選んだポテンシャルを `BCAR` の `MLP=` に書けば、計算フォルダでの計算にも同じポテンシャルを使える。

## 動作を確認した環境 {#env}

| | バージョン・機種 |
|---|---|
| VPMDK | 0.6.0 |
| CHGNet | モデル v0.3.0（chgnet 0.4.2） |
| MACE-MPA-0 | medium モデル（mace-torch 0.3.14） |
| ASE | 3.27.0 |
| PyTorch | 2.8.0（GPU では CUDA 12.6 対応のビルド） |
| Python | 3.13 |
| 計算機 | CPU は AMD Ryzen 9 5950X、GPU は NVIDIA TITAN V（12 GB） |

## よくある質問

### Python API とコマンドラインのどちらを使えばよいか？

すでに ase.Atoms で作業しているなら Python API を使うとよい。VASP の計算フォルダがすでにある場合や、phonopy・VTST のスクリプトのように VASP のファイルを読むツールに結果を渡す場合は、コマンドラインのほうが手早い。フォルダに移動して vpmdk と入力するだけでよい。

### VPMDK の calculator は、各パッケージ自身の ASE の calculator と同じ値を返すか？

本記事で確かめた範囲では同じである。Si・Al・MgO・NaCl の一点計算のエネルギーは、vpmdk.get_calculator で得た calculator と、MACECalculator・CHGNetCalculator を直接使った場合とで、出力した小数点以下 8 桁まですべて一致した。

### Python API は OUTCAR や vasprun.xml を出力するか？

出力しない。single_point・relax・md は Python のオブジェクトを返すだけで、既定では VASP 形式のファイルを書き出さない。これらのファイルが必要な場合は、VaspCompatObserver と、出力を有効にした VaspCompatConfig を渡す。

### VPMDK の calculator を、自作の ASE のコードで使えるか？

使える。vpmdk.get_calculator(BackendConfig(...)) は通常の ASE の calculator を返すので、どの Atoms にも設定できる。

### どのバックエンドがインストールされているかを確かめるには？

vpmdk.list_backends() を使う。すべてのバックエンドについて、既定のモデルと、現在の環境でそのパッケージを import できるかどうかを返す。

## リンク

- [Python API のドキュメント](https://klxuyfk.github.io/VPMDK/user-guide/python-api/)と[API リファレンス](https://klxuyfk.github.io/VPMDK/reference/api-reference/)
- [バックエンドの一覧](https://klxuyfk.github.io/VPMDK/reference/backends/)
- ソース：[github.com/klxuyfk/VPMDK](https://github.com/klxuyfk/VPMDK)
