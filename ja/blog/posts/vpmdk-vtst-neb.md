---
date:
  created: 2026-12-11
  updated: 2026-12-26
slug: vpmdk-vtst-neb
description: >-
  VASP と VTST の NEB の手順のまま、DFT の代わりに機械学習ポテンシャルで climbing image NEB を計算する。nebmake.pl でイメージを作り、vpmdk で実行し、nebresults.pl で結果をまとめる。Al の空孔移動（31 原子、5 イメージ）は GPU で 14 秒（CPU 2 コアで 74 秒）、障壁は 0.60 eV だった。
categories:
  - VPMDK
translation: /blog/vpmdk-vtst-neb/
about_software:
  - name: VPMDK
    repo: https://github.com/klxuyfk/VPMDK
    programmingLanguage: Python
    license: https://spdx.org/licenses/BSD-3-Clause
faq:
  - q: 機械学習ポテンシャルの NEB はどれくらいで終わる？
    a: この記事の Al の空孔移動（31 原子、5 イメージ、climbing image）は、MACE-MPA-0 を使うと 32 ステップで収束し（GPU で 14 秒、CPU 2 コアで 74 秒）、障壁は 0.60 eV だった。時間は、ほかの計算を走らせずに測った参考値で、計算機によって変わる。障壁の精度はポテンシャル次第なので、代表的な経路で DFT の NEB と比べてから使う。
  - q: NEB（nudged elastic band）とは何か？
    a: 2 つの安定な構造のあいだの、エネルギーが最も低い経路を求める方法だ。両端のあいだに系の写し（イメージ）を並べてばねでつなぎ、まとめて緩和する。収束した経路のいちばん高い点から障壁が分かる。climbing image を使うと、いちばん高いイメージが鞍点まで押し上げられる。
  - q: climbing image は既定で有効？
    a: 有効ではない。INCAR に LCLIMB を書かないと、VPMDK はふつうの NEB を実行して警告を出す。VTST の既定と同じにするには LCLIMB = .TRUE. と書く。
  - q: VTST のどの機能に対応している？
    a: ふつうの NEB（ICHAIN = 0）と、そのオプションとしての climbing image、SPRING のばね定数、IOPT による最適化アルゴリズムの選択だ。IOPT の各値には ASE の最適化アルゴリズムを割り当てている（1 は LBFGS、3 は Quick-Min の代わりに MDMin、7 は FIRE。5 は BFGS で、2・4・6・8 は警告を出して BFGS を使う）。dimer など、ICHAIN で選ぶほかの方法は実装していない。
  - q: VTST のスクリプトを書き換える必要はある？
    a: ない。イメージのフォルダごとに OUTCAR・OSZICAR・CONTCAR・vasprun.xml ができ、OUTCAR には nebresults.pl が読む接線方向の力の行も入るので、nebresults.pl・nebbarrier.pl・nebmovie.pl は VASP の出力と同じように読める。nebef.pl が並べる力は、VPMDK 0.6.2 以降では NEB の力の最大値である（0.6.1 以前では、原子にかかる本当の力の最大値だった）。
---

# 機械学習ポテンシャルと VTST で NEB を回す（VPMDK）

VASP と VTST のスクリプトで nudged elastic band（NEB）を計算すると、ステップごとにイメージの数だけ DFT の計算が必要になる。
機械学習ポテンシャル（MLP）で経路の当たりを付けたくても、ASE の NEB を使うスクリプトに書き直すと、`nebmake.pl` や `nebresults.pl` といった使い慣れたスクリプトが使えなくなる。
[VPMDK](https://github.com/klxuyfk/VPMDK) は VTST と同じ入力（番号付きのイメージのフォルダと、`INCAR` の `IMAGES` や `LCLIMB`）をそのまま読み、各イメージのフォルダに VTST のスクリプトが読める `OUTCAR` を書き出す。
この記事では、Al の空孔移動（31 原子、5 イメージの climbing image NEB）を MACE-MPA-0 で計算する。32 ステップで収束し（GPU で 14 秒、CPU 2 コアでは 74 秒）、障壁 0.60 eV の左右対称な経路が得られる。
この方法は、多くの経路のスクリーニングや、DFT の NEB の初期経路づくりに向いている。ただし障壁の高さは、代表的な経路で DFT と比べてから使ってほしい。

<!-- more -->

*対象は VPMDK @VPMDK_RELEASE@ 以降。使ったバージョンと計算機は[動作を確認した環境](#env)にまとめた。*

## 対象読者と、この記事で得られるもの

- **VASP と VTST で NEB を計算したことがある人**は、[1. 両端を作って緩和する](#step-1)へ進んでよい。新しく覚えるのは `BCAR` と `vpmdk` コマンドだけだ。
- **VASP も VTST も使ったことがない人**は、先に[2 分でわかる背景](#background)を読んでほしい。VASP 本体もそのライセンスも必要ない。

この記事を読み終えると、Al の空孔移動のエネルギープロファイル（[結果の読み方](#result)の図）が得られ、同じフォルダ構成で自分の経路も計算できるようになる。
用意するのは、Python と Perl が動く Linux か macOS（Windows なら WSL）だ。VTST のスクリプトは Perl で書かれている。

## 2 分でわかる背景 {#background}

**NEB で求めるもの：** 原子は、ある安定な配置（始状態）から別の配置（終状態）へ、エネルギーの山（障壁）を越えて移る。障壁の高さが、拡散や反応の速さを決める。
NEB は、両端のあいだに系の写しを何枚か並べ（これを**イメージ**という）、隣り合うイメージをばねでつないで、まとめて緩和する。
各イメージは、本当の力のうち経路に垂直な成分と、経路に沿ったばねの力だけを受けるので、帯（バンド）はエネルギーが最も低い経路に落ち着く。
**climbing image** を使うと、いちばん高いイメージが鞍点まで押し上げられ、そのエネルギーから始状態のエネルギーを引いたものが障壁になる。

**機械学習ポテンシャルを使う理由：** NEB では、ステップごとにすべてのイメージのエネルギーと力が必要になる。DFT では、イメージの数 × ステップの数だけ電子状態の計算をすることになる。
MLP は DFT の結果で学習したモデルで、電子状態を解かずにエネルギーと力を返すため、1 回の計算がはるかに軽い。MACE-MPA-0 のような汎用ポテンシャルは自分で学習させなくても使えるが、障壁の値は確かめる必要がある。

**VPMDK と VTST の役割：** VTST のスクリプトは Henkelman のグループが作った Perl のツール群で、`nebmake.pl` がイメージを補間し、`nebresults.pl` が結果をまとめる。どちらも VASP のフォルダとファイルを前提にしている。
VPMDK はそのフォルダを読み、各イメージを ASE（Atomic Simulation Environment、Python のライブラリ）を通して MLP で計算し、VASP 形式のファイルを書き出す。

```text
ini/CONTCAR, fin/CONTCAR ──> nebmake.pl ──> 00/ … 06/（それぞれに POSCAR）
INCAR（IMAGES, LCLIMB …）+ BCAR ──> vpmdk ──> 各イメージのフォルダの OUTCAR, CONTCAR … ──> nebresults.pl
```

## 0. インストール

```bash
pip install vpmdk mace-torch
curl -LO https://github.com/ACEsuit/mace-foundations/releases/download/mace_mpa_0/mace-mpa-0-medium.model
```

VTST のスクリプトは [VTST scripts のページ](https://theory.cm.utexas.edu/vtsttools/scripts.html)からダウンロードして展開し、そのフォルダを `PATH` に入れる（`export PATH=/path/to/vtstscripts:$PATH`）。
使ったバージョンは[動作を確認した環境](#env)にまとめた。

計算で使うフォルダは 3 つだ。

```text
al-vacancy/
├── ini/    手順 1: 始状態（POSCAR, INCAR, BCAR）
├── fin/    手順 1: 終状態（POSCAR, INCAR, BCAR）
└── neb/    手順 2〜4: ここに INCAR と BCAR、イメージは 00/ … 06/
```

## VTST の構成のまま MLP で NEB を回すには？

両端を緩和したら、新しいフォルダで `nebmake.pl` を使ってイメージを補間し、そのフォルダで `vpmdk` を実行する。

```bash
mkdir neb && cd neb
nebmake.pl ../ini/CONTCAR ../fin/CONTCAR 5    # 00/ … 06/ ができる
cp ../ini/OUTCAR 00/ && cp ../fin/OUTCAR 06/
vpmdk
nebresults.pl
```

以下では、入力ファイルを順に用意していく。

## 1. 両端を作って緩和する {#step-1}

例として、空孔を 1 つ含む fcc Al（格子定数 4.04 Å）の 2 × 2 × 2 スーパーセル（31 原子）を使う。終状態では、最近接原子の 1 つが空孔へ移っている。
先に `mkdir ini fin` でフォルダを作り、`al-vacancy/` で次の Python（ASE）のコードを実行すると、両端の `POSCAR` ができる。この記事で使った構造と同じものである。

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

両端ともセルを固定して緩和する。`ini/` と `fin/` に置く `INCAR` は次のとおりだ。

```text
IBRION = 2
ISIF   = 2
NSW    = 200
EDIFFG = -0.01
```

| タグ | ここでの意味 |
|---|---|
| `IBRION = 2` | 原子位置を緩和する（`IBRION` が 1・2・3 のどれでも、VPMDK は ASE の BFGS を使う） |
| `ISIF = 2` | セルは固定する |
| `NSW = 200` | ステップは最大 200 回 |
| `EDIFFG = -0.01` | どの原子の力も 0.01 eV/Å を下回ったら止める |

どちらのフォルダにも同じ `BCAR` を置く（パスはダウンロードしたモデルの場所に書き換える）。

```ini
MLP=MACE
MODEL=/path/to/mace-mpa-0-medium.model
DEVICE=cpu
```

そのうえで、両端をそれぞれ緩和する。

```bash
cd ini && vpmdk && cd ..
cd fin && vpmdk && cd ..
```

どちらも `Calculation completed.` で終わる。ここでは両端とも 5 ステップで収束し、エネルギーはどちらも −115.26404 eV（`OSZICAR` の最後の `F=` の行）だった。2 つの空孔の位置は等価なので、これは期待どおりである。

## 2. イメージを作る

```bash
mkdir neb && cd neb
nebmake.pl ../ini/CONTCAR ../fin/CONTCAR 5
cp ../ini/OUTCAR 00/
cp ../fin/OUTCAR 06/
cp ../ini/BCAR .
```

`nebmake.pl` は両端のあいだに 5 つのイメージを補間し、`00/` から `06/` までのフォルダを作る。それぞれに `POSCAR` が入る。最後に `OK, ALL SETUP HERE` と表示され、`00` と `06` に `OUTCAR` を置くよう促す注意も出る。
VASP のときと同じく、両端のフォルダには緩和後のエネルギーを含む `OUTCAR` を置いておく。次の段階の `INCAR` と `BCAR` は、イメージのフォルダではなく `neb/` の直下に置く。

## 3. NEB を実行する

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

| タグ | ここでの意味 |
|---|---|
| `IMAGES = 5` | 両端のあいだで動くイメージは 5 つ |
| `IBRION = 3`、`POTIM = 0` | 最適化を VTST の最適化アルゴリズム（`IOPT`）に任せるときの書き方 |
| `IOPT = 7` | 最適化アルゴリズムは FIRE |
| `SPRING = -5` | イメージのあいだのばね定数（符号は VTST の慣例に従う） |
| `LCLIMB = .TRUE.` | climbing image を使う |
| `ICHAIN = 0` | ふつうの NEB |
| `NSW = 300` | ステップは最大 300 回 |
| `EDIFFG = -0.03` | すべてのイメージで NEB の力が 0.03 eV/Å を下回ったら止める |

```bash
vpmdk
```

これらのタグを VPMDK は次のように扱う。

- 番号付きのイメージのフォルダと `IMAGES` があり、かつ `NSW > 0`・`IBRION` が 1〜3 のとき、ばねでつないだ NEB を実行する（中身は ASE の NEB で、接線は improved tangent）。
- `LCLIMB = .TRUE.` で climbing image を使う。**書かないと無効**で、VTST の既定とは逆だ。その場合 VPMDK は警告を出す。
- `SPRING = -5` の符号は VTST の慣例によるもので、VPMDK は絶対値をばね定数として使う。
- `IOPT` で ASE の最適化アルゴリズムを選ぶ。`7` は FIRE、`1` は LBFGS、`3` は MDMin（VTST の Quick-Min の代わり）だ。`5` は BFGS で、`2`・`4`・`6`・`8` は警告を出して BFGS になる。
- イメージのフォルダごとに `OUTCAR`・`OSZICAR`・`CONTCAR`・`vasprun.xml` を書き出す。

ログは `Running VTST-style NEB (5 moving images, spring=5, climb=True, method=improvedtangent, optimizer=FIRE)` で始まり、`NEB converged in 32 ionic steps (fmax <= 0.03).` で終わる。
収束の判定には NEB の力を使う。これは、本当の力のうち経路に垂直な成分と、経路に沿ったばねの力を合わせたものである。ただし climbing image だけは、ばねの力の代わりに、本当の力の経路に沿った成分を逆向きにしたものを使う。

NEB の計算にかかった時間は、GPU（NVIDIA TITAN V、`BCAR` に `DEVICE=cuda`）で 14 秒、CPU 2 コアで 74 秒で、GPU のほうが約 5 倍速かった。5 イメージを 32 ステップ動かすとエネルギーと力の計算を 160 回ほど行うことになり、全体に占める起動とモデルの読み込みの割合が小さいためである。一方、両端の緩和（GPU で約 5 秒、CPU で 6〜7 秒）は計算の回数が少なく、時間の大半を Python の起動とモデルの読み込みが占めるので、差は小さい。どれも `vpmdk` コマンド全体の実行時間で、ほかの計算を走らせずに測った参考値である。計算機によって変わる。なお、GPU と CPU の `neb.dat` は表示される桁まで同じだった。

## 4. VTST のスクリプトで読む

```bash
nebresults.pl
```

`nebresults.pl` は各イメージのエネルギーと力を `neb.dat` にまとめ、スプライン（`spline.dat`、`mep.eps`）とバンドの動画を作る。
スプラインには、VPMDK が各 `OUTCAR` に書き出す接線方向の力（`NEB: projections on to tangent` の行）を使うので、VASP のときと同じ描き方になる。この空孔移動では、エネルギープロファイルは左右対称になり、climbing image は中央に来る。

## 結果の読み方 {#result}

![MACE-MPA-0 による Al の空孔移動のエネルギープロファイル。7 つのイメージ（点）と nebresults.pl のスプライン（線）を示す。エネルギーは始状態の 0 から、長さ 3.0 Å の経路の中央にある climbing image で 0.60 eV まで上がり、終状態で 0 に戻る。](images/vpmdk-vtst-neb-al-profile-ja.png)

| イメージ | 経路に沿った距離（Å） | エネルギー（eV） |
|---|---|---|
| 0 | 0.000 | 0.000 |
| 1 | 0.502 | 0.142 |
| 2 | 1.002 | 0.445 |
| 3 | 1.499 | 0.602 |
| 4 | 1.996 | 0.445 |
| 5 | 2.496 | 0.142 |
| 6 | 2.998 | 0.000 |

エネルギーは始状態との差である。障壁は、いちばん高いイメージ（ここでは climbing image であるイメージ 3）のエネルギーになる。
原子は等価な 2 つの位置のあいだを跳ぶので、両端のエネルギーは等しく、プロファイルは左右対称になる。この移動は対称になるはずなので、対称なプロファイルはバンドが正しく収束したことの目安にはなるが、障壁の値が正しいことまでは示さない。

MACE-MPA-0 によるこの移動の障壁は 0.60 eV だった。同じ 31 原子のセルを DFT（PBE）の NEB で計算すると障壁は 0.57〜0.59 eV[^dft] で、エネルギープロファイルはほぼ重なった（下の図。実験値は 0.61 ± 0.03 eV[^exp]）。
MACE-MPA-0 は、この移動について DFT をよく再現している。

![Al の空孔移動のエネルギープロファイルを、DFT（PBE、青の実線と丸）と MACE-MPA-0（橙の破線と四角）で比べた図。横軸は経路上の位置で 0 が始状態、1 が終状態。2 本の曲線はほぼ重なり、中央の最高点は DFT が 0.58 eV、MACE-MPA-0 が 0.60 eV。灰色の帯は実験の 0.61 ± 0.03 eV。](images/vpmdk-vtst-neb-al-dft-ja.png)

ここで示したのは、VTST の手順が MLP でもそのまま使え、左右対称な経路が GPU で 14 秒（CPU 2 コアでも 74 秒）で得られることである。

`nebresults.pl` が書き出す `nebef.dat` には、各イメージの `OUTCAR` にある力が並ぶ。VPMDK 0.6.2 以降では、動くイメージの値は最適化に使う NEB の力の最大値で、収束の判定に使う値と同じである。0.6.2 で計算し直すと、イメージ 1〜5 で 0.019〜0.023 eV/Å となり、どれも `EDIFFG` で指定した 0.03 eV/Å を下回った。

0.6.1 以前では、同じ欄に原子にかかる本当の力の最大値が入るので、収束したバンドでもイメージ 1・2・4・5 の値は 0.53〜0.55 eV/Å と大きい。経路の坂の途中では、本当の力に経路に沿った成分が残るためで、失敗のしるしではない。エネルギーと障壁は、どちらのバージョンでも同じである。

[^dft]: VASP 6.5.1、PBE（PAW）、`ENCUT = 300` eV、格子定数 4.04 Å（この記事と同じ）の 31 原子のセルで、3 イメージの NEB（経路が左右対称なので、中央のイメージが最高点になる）。両端は DFT で緩和した。k 点は 6 × 6 × 6 で 0.585 eV（図の値）、同じ構造のまま 8 × 8 × 8 で一点計算すると 0.574 eV だった。GGA の表面補正は入れていない。MACE-MPA-0 のほうが 0.02〜0.03 eV 高い。k 点を増やすだけで DFT の値が 0.011 eV 変わる（k 点についてまだ収束していない）。したがって、この差は DFT の計算条件による不確かさと同程度である。この DFT の NEB は 16 ステップで、CPU 3 コアで 1 時間程度だった。
[^exp]: Ehrhart（Landolt-Börnstein, New Series III/25, 1991）の値を、[Sandberg ほか、Phys. Rev. Lett. 89, 065901](https://doi.org/10.1103/PhysRevLett.89.065901) の Table II から引用した（原典は確認していない）。

## うまくいかないときは

| 症状 | よくある原因 | 直し方 |
|---|---|---|
| `nebresults.pl` が失敗する、両端のエネルギーが無い | 両端の `OUTCAR` をコピーしていない | `cp ../ini/OUTCAR 00/ && cp ../fin/OUTCAR 06/` |
| climbing image の警告が出て、障壁が低い | `LCLIMB` が無い | `LCLIMB = .TRUE.` を足して計算し直す |
| 対称なはずの移動で形が非対称、または障壁が負 | 両端の緩和が甘いか、経路の途中に極小がある（実在の極小か、ポテンシャルが生んだ見かけの極小） | `EDIFFG` を小さくして `ini/` と `fin/` を緩和し直す。極小の近くのイメージを見て、その構造を新しい端点として緩和する |
| `NSW` に達しても収束しない | 難しい経路か、ステップが足りない | `NSW` を増やす。`IOPT = 1` を試す。補間したイメージで原子が近づきすぎていないか確かめる |
| 自分の系で障壁の値が疑わしい | ポテンシャルのせいか、セルが小さい | 経路を 1 本選んで DFT と比べる。大きなスーパーセルで試す |

## 注意すること

- **まず両端を確かめてほしい。** 端点の緩和が甘いと、エネルギープロファイル全体がずれる。
- **障壁の精度はポテンシャル次第だ。** 汎用ポテンシャルは主に平衡に近い構造で学習されている。多くの経路を調べる前に、代表的な 1 本で DFT の NEB と障壁の高さを比べてほしい。
- **セルの大きさを確かめる。** 例の計算を速くするために 2 × 2 × 2（31 原子）のセルにしたので、空孔とその周期像との距離は約 8 Å しかない。
  同じ移動を 3 × 3 × 3（107 原子、約 12 Å）で計算し直すと、障壁は 0.602 eV から 0.606 eV に変わっただけだった。MACE-MPA-0 でのこの移動なら、小さなセルで足りる。自分の系とポテンシャルでも同じ確認をしてほしい。
- **実装しているのはふつうの NEB だけだ**（`ICHAIN = 0`）。dimer、string 法などは使えない。

## この記事の用語

| 用語 | 意味 |
|---|---|
| イメージ | 両端のあいだの経路に並べた、系の写し 1 つ |
| 両端 | 緩和した始状態（`00/`）と終状態（`06/`） |
| climbing image | いちばん高いイメージ。鞍点まで押し上げられる |
| 最小エネルギー経路、鞍点 | 両端を結ぶ、エネルギーがいちばん低い経路と、その経路上の最高点 |
| 移動障壁 | 鞍点のエネルギーから始状態のエネルギーを引いたもの |
| NEB の力 | 最適化に使う力。経路に垂直な向きは本当の力、経路に沿う向きはばねの力 |
| VTST のスクリプト | VASP の NEB のための Perl のスクリプト群（`nebmake.pl`、`nebresults.pl` など） |

## 次のステップ

- **自分の系で試す。** `ini/` と `fin/` の `POSCAR` を差し替えて、同じ 4 つの手順を実行する。
- **ポテンシャルを比べる。** `BCAR` の `MLP=` と `MODEL=` を替えて、同じ経路を計算し直す。
- **DFT で確かめる。** 代表的な経路を 1 本選ぶ。両端を VASP で緩和し直し、その `OUTCAR` を `00/` と `06/` に置く（MLP のエネルギーのままだと DFT と合わない）。
  各イメージの `CONTCAR` を `POSCAR` にコピーする。`INCAR` に電子状態のタグを足し、`KPOINTS` と `POTCAR` を置けば、MLP で収束したバンドを初期経路にして、同じフォルダで VASP の NEB を実行できる。

## 動作を確認した環境 {#env}

| | バージョン・型番 |
|---|---|
| VPMDK | 0.6.0（障壁とプロファイルは 0.6.2 でも同じ。`nebef.dat` の 0.019〜0.023 eV/Å は 0.6.2 の値） |
| VTST のスクリプト | vtstscripts-1040 |
| MACE-MPA-0 | medium のモデル（mace-torch 0.3.14） |
| ASE | 3.27.0 |
| DFT の比較 | VASP 6.5.1 |
| PyTorch | 2.8.0（GPU では CUDA 12.6 用のビルド） |
| Python | 3.13 |
| 計算機 | CPU は AMD Ryzen 9 5950X、GPU は NVIDIA TITAN V（12 GB） |

## よくある質問

### 機械学習ポテンシャルの NEB はどれくらいで終わる？

この記事の Al の空孔移動（31 原子、5 イメージ、climbing image）は、MACE-MPA-0 を使うと 32 ステップで収束し（GPU で 14 秒、CPU 2 コアで 74 秒）、障壁は 0.60 eV だった。時間は、ほかの計算を走らせずに測った参考値で、計算機によって変わる。障壁の精度はポテンシャル次第なので、代表的な経路で DFT の NEB と比べてから使う。

### NEB（nudged elastic band）とは何か？

2 つの安定な構造のあいだの、エネルギーが最も低い経路を求める方法だ。両端のあいだに系の写し（イメージ）を並べてばねでつなぎ、まとめて緩和する。収束した経路のいちばん高い点から障壁が分かる。climbing image を使うと、いちばん高いイメージが鞍点まで押し上げられる。

### climbing image は既定で有効？

有効ではない。INCAR に LCLIMB を書かないと、VPMDK はふつうの NEB を実行して警告を出す。VTST の既定と同じにするには LCLIMB = .TRUE. と書く。

### VTST のどの機能に対応している？

ふつうの NEB（ICHAIN = 0）と、そのオプションとしての climbing image、SPRING のばね定数、IOPT による最適化アルゴリズムの選択だ。IOPT の各値には ASE の最適化アルゴリズムを割り当てている（1 は LBFGS、3 は Quick-Min の代わりに MDMin、7 は FIRE。5 は BFGS で、2・4・6・8 は警告を出して BFGS を使う）。dimer など、ICHAIN で選ぶほかの方法は実装していない。

### VTST のスクリプトを書き換える必要はある？

ない。イメージのフォルダごとに OUTCAR・OSZICAR・CONTCAR・vasprun.xml ができ、OUTCAR には nebresults.pl が読む接線方向の力の行も入るので、nebresults.pl・nebbarrier.pl・nebmovie.pl は VASP の出力と同じように読める。nebef.pl が並べる力は、VPMDK 0.6.2 以降では NEB の力の最大値である（0.6.1 以前では、原子にかかる本当の力の最大値だった）。

## リンク

- VPMDK のドキュメント：[CLI の使い方](https://klxuyfk.github.io/VPMDK/user-guide/cli-workflows/)、[INCAR の一覧](https://klxuyfk.github.io/VPMDK/reference/incar-tags/)
- NEB の例：[examples/neb_nequip_vtst](https://github.com/klxuyfk/VPMDK/tree/main/examples/neb_nequip_vtst)
- VTST scripts（Apache License 2.0）：[theory.cm.utexas.edu/vtsttools/scripts.html](https://theory.cm.utexas.edu/vtsttools/scripts.html)
