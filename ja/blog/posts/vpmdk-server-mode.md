---
date:
  created: 2026-12-15
  updated: 2026-12-26
slug: vpmdk-server-mode
description: >-
  機械学習ポテンシャルで短い計算を大量に実行するとき、モデルの読み込みを 1 回で済ませる VPMDK のサーバーモード。各フォルダで vpmdk の代わりに vpmdk run と打つだけで、出力も変わらない。8 原子の Si の 20 フォルダ分は、起動を含めて GPU で 99 秒が 14 秒に（CPU 4 コアでは 93 秒が 19 秒に）短くなった。1 回の計算が長いほど差は小さい。
categories:
  - VPMDK
translation: /blog/vpmdk-server-mode/
about_software:
  - name: VPMDK
    repo: https://github.com/klxuyfk/VPMDK
    programmingLanguage: Python
    license: https://spdx.org/licenses/BSD-3-Clause
    softwareVersion: "0.6.0"
faq:
  - q: サーバーモードでどれくらい時間が減る？
    a: この記事の計測（8 原子の Si の短い計算を 20 フォルダ、MACE-MPA-0）では、GPU（NVIDIA TITAN V）で 1 回ずつ起動すると 99.2 秒、サーバーモードでは起動を含めて 13.8 秒だった。CPU 4 コアでは、それぞれ 92.9 秒と 18.6 秒だった。時間は、ほかの計算を走らせずに測った参考値で、計算機によって変わる。これはサーバーモードに最も有利な条件での値である。省けるのは起動の時間なので、1 回の計算が長いほど差は小さくなる。
  - q: サーバーモードが効くのはどんなとき？
    a: 同じポテンシャルで短い計算を大量に実行するときだ。vpmdk を 1 回ずつ起動するとそのたびにモデルを読み込むが、サーバーはモデルを 1 回だけ読み込んでメモリに保持する。
  - q: サーバーモードの結果は 1 回ずつ起動したときと同じ？
    a: 同じだ。どの依頼も、フォルダで vpmdk を実行したときと同じ処理を通り、同じファイルを書き出す。この記事の計測では、20 フォルダすべてで、最終エネルギーが OSZICAR に表示されるすべての桁で一致した。力と構造は比べていない。
  - q: 自分の Python のスクリプトの中でモデルを読み込んだままにできる？
    a: できる。ase.Atoms のエネルギーを Python のループで順に計算するなら、vpmdk.get_calculator で ASE の calculator を 1 回だけ作り、使い回せばよい。サーバーモードは、多数のフォルダで vpmdk コマンドを呼び出す使い方のためのものだ。
  - q: 1 つのサーバーで並列に計算できる？
    a: できない。サーバーは待ち行列から 1 件ずつ依頼を取り出す。並列にしたいときは、ソケットを分けてサーバーを複数起動する。
  - q: Windows で使える？
    a: そのままでは使えない。サーバーモードは Unix ドメインソケットを使うので、Linux や macOS などの POSIX 環境で動く。Windows では WSL を使う。
  - q: ソケットは守られている？
    a: ファイルのアクセス権で守られているだけだ。認証は無いので、自分だけがアクセスできるフォルダにソケットを置く。
  - q: クライアントがタイムアウトしたらどうなる？
    a: クライアントが待つのをやめるだけで、サーバーが受け付けた計算は取り消されない。
---

# モデルの読み込みを 1 回にして、短い計算を大量に回す（VPMDK）

構造探索やスクリーニングで、何百ものフォルダに分かれた短い計算（一点計算や短い構造緩和）を `vpmdk` で順に実行すると、時間の大半は計算そのものではなく、Python の起動、PyTorch の import、モデルの読み込みを繰り返すことに費やされる。
[VPMDK](https://github.com/klxuyfk/VPMDK) のサーバーモードは、ポテンシャルを読み込んだプロセスを 1 つ常駐させる。
各フォルダで `vpmdk` の代わりに `vpmdk run` と打つと、そのプロセスが計算し、これまでと同じ `OUTCAR`・`OSZICAR`・`CONTCAR`・`vasprun.xml` を書き出す。
この記事では、サーバーモードに最も有利な条件（8 原子の Si の短い計算を 20 フォルダ）で計測した。GPU では、フォルダごとに起動すると 99.2 秒、サーバーを通すと起動を含めて 13.8 秒かかった（CPU 4 コアでは 92.9 秒と 18.6 秒）。最終エネルギーは、表示されるすべての桁で一致した。
省けるのは起動の時間なので、効果があるのは 1 回の計算が短いときだけで、計算が長いほど差は縮む。また、1 つのサーバーは一度に 1 つの計算しか実行しない。動かすには Linux、macOS、WSL のいずれかが必要である。

<!-- more -->

*対象は VPMDK @VPMDK_RELEASE@ 以降。使ったバージョンと計算機は[動作を確認した環境](#env)にまとめた。*

## 対象読者と、この記事で得られるもの

- **多数のフォルダで `vpmdk` を実行している人**は、[2. サーバーを起動する](#step-2)へ進んでよい。新しく覚えるのは `vpmdk serve`・`vpmdk run`・`vpmdk stop` だけだ。
- **VPMDK を初めて使う人**は、先に[背景](#background)を読んでほしい。VPMDK は、VASP 形式の入力フォルダのまま機械学習ポテンシャルで計算するツールで、VASP 本体は必要ない。

この記事では、一度読み込んだモデルで 20 個の短い計算を実行するスクリプトと、同じやり方が自分のフォルダでも効果があるかを確かめる方法を示す。

## 2 分でわかる背景 {#background}

**短い計算でも時間がかかる理由：** 機械学習ポテンシャル（MLP）は、モデルファイルに保存されたニューラルネットワークである。
`vpmdk` コマンドを実行すると、最初のエネルギーを計算する前に Python が起動し、PyTorch とポテンシャルのパッケージが import され、モデルがメモリに読み込まれる。
数原子のセルなら計算そのものはすぐ終わるので、この起動の時間が大半を占める。フォルダを順に計算するループでは、この時間がフォルダごとにかかる。

**サーバーモードで変わること：** `vpmdk serve` は、モデルを 1 回だけ読み込んで待ち続けるバックグラウンドプロセス（**サーバー**）を起動する。
計算フォルダで打つ `vpmdk run` は小さな**クライアント**で、**Unix ドメインソケット**（同じ計算機の中のプログラムどうしがやりとりするための特別なファイル）を通してフォルダをサーバーに渡し、結果を待つ。
サーバーは、そのフォルダを `vpmdk` と同じように計算し、出力ファイルを書き出す。

```text
model_config/BCAR ──> vpmdk serve（MACE を 1 回だけ読み込んで待つ）
                          ▲
calc_000/ ── vpmdk run ───┤   依頼ごとに POSCAR + INCAR を渡し、
calc_001/ ── vpmdk run ───┤   OUTCAR, OSZICAR, CONTCAR, vasprun.xml が書かれる
   …                      │
calc_019/ ── vpmdk run ───┘
```

## 0. インストールとフォルダの準備

```bash
pip install vpmdk mace-torch
curl -LO https://github.com/ACEsuit/mace-foundations/releases/download/mace_mpa_0/mace-mpa-0-medium.model
```

```text
batch/
├── model_config/
│   └── BCAR
├── calc_000/   POSCAR, INCAR
├── calc_001/   POSCAR, INCAR
└── …
```

この並びは `mkdir -p batch/model_config && cd batch` で作る。`calc_*` のフォルダは、次の節の Python コードで作る。
ここで使った `model_config/BCAR` は次の 3 行だ（パスはダウンロードしたモデルの場所に書き換える）。

```ini
MLP=MACE
MODEL=/path/to/mace-mpa-0-medium.model
DEVICE=cpu
```

## 1. 計算フォルダを作る

計測では、原子を乱数で約 0.03 Å ずらした 8 原子の Si のセルを 20 個使った。偶数番のフォルダは一点計算、奇数番は短い構造緩和である。
`batch/` で次の Python（ASE）コードを実行すると作れる。

```python
import os, numpy as np
from ase.build import bulk
for i in range(20):
    d = f"calc_{i:03d}"; os.makedirs(d, exist_ok=True)
    at = bulk("Si", "diamond", a=5.43, cubic=True)
    at.positions += np.random.default_rng(1000 + i).normal(0, 0.03, at.positions.shape)
    at.write(f"{d}/POSCAR", format="vasp", direct=True)
    incar = "IBRION = -1\nNSW    = 0\n" if i % 2 == 0 else "IBRION = 2\nISIF   = 2\nNSW    = 20\nEDIFFG = -0.02\n"
    open(f"{d}/INCAR", "w").write(incar)
```

| `INCAR` | 意味 |
|---|---|
| `IBRION = -1`、`NSW = 0` | 一点計算。構造を動かさずに、エネルギー・力・応力を求める |
| `IBRION = 2`、`ISIF = 2`、`NSW = 20`、`EDIFFG = -0.02` | セルを固定して原子位置を緩和する。最大 20 ステップで、すべての原子にかかる力が 0.02 eV/Å を下回ったら止める |

## 2. サーバーを起動する {#step-2}

ポテンシャルを指定する `BCAR` を専用のフォルダに置き、そこでサーバーを起動する。

```text
model_config/
└── BCAR       # MLP=..., MODEL=..., DEVICE=...
```

```bash
cd model_config
vpmdk serve --daemon --idle-timeout 3600
vpmdk status
```

`--daemon` を付けると、コマンドはサーバーのプロセスが立ち上がった時点で終了する。ただし、計算を受け付けるのはモデルの読み込みが終わってからである。
スクリプトでは、`vpmdk status` が成功するまで待つ。`--idle-timeout` を付けると、指定した秒数のあいだ依頼が無ければサーバーが止まる。
モデルを読み込み終わると、サーバーのログに `VPMDK server ready at …/vpmdk.sock (pid …)` のような行が出る。

## 3. 計算を送る

計算フォルダに移り、`vpmdk` の代わりに `vpmdk run` と打つ。

```bash
cd ../calc_001
vpmdk run
cd ../calc_002
vpmdk run
vpmdk stop
```

フォルダにはいつもどおり `POSCAR` と `INCAR` を置く。ポテンシャルはサーバー側の `BCAR` で決まるので、依頼する側のフォルダにはポテンシャルの設定を書かなくてよい。
`vpmdk stop` でサーバーを止める。
`vpmdk run` は、`vpmdk` と同じ形式でステップごとの行を出力する。短い緩和の `calc_001` なら、`1 F= -.43222796E+02 …` で始まり、12 ステップ目の `F= -.43299019E+02` で終わる。フォルダには `CONTCAR`・`OUTCAR`・`OSZICAR`・`vasprun.xml` ができる。
各行の最初の数はステップ番号で、`F=` はセルのエネルギー（eV）だ。`OSZICAR` にも同じ行が残り、最後の行の `F=` がそのフォルダの最終エネルギーになる。

フォルダが多いときは、シェルのループで順に送る。下の計測もこの形で実行した。

```bash
for d in calc_*/; do (cd "$d" && vpmdk run); done
```

全体を 1 つのスクリプトにまとめると次のようになる（`batch/` で実行する）。

```bash
(cd model_config && vpmdk serve --daemon --idle-timeout 3600)
until vpmdk status > /dev/null 2>&1; do sleep 0.5; done      # モデルの読み込みが終わるまで待つ
for d in calc_*/; do (cd "$d" && vpmdk run); done
vpmdk stop
```

上の手順 2 と 3 ではコマンドを 1 つずつ示した。このスクリプトは、それらをまとめて実行するものである。
1 回ずつ起動するやり方と比べるときは、計算フォルダ一式をもう 1 組コピーし、各フォルダに `BCAR` をコピーして、同じループでふつうの `vpmdk` コマンドを実行する（コピーしたフォルダ、たとえば `batch/oneshot/` の中で実行する）。計測では、互いの出力が混ざらないよう `oneshot/` と `server/` に分けた。

```bash
for d in calc_*/; do cp ../model_config/BCAR "$d"; done
for d in calc_*/; do (cd "$d" && vpmdk); done
```

## どれだけ速くなる？

原子を乱数で少しずらした 8 原子の Si のセルを 20 フォルダ用意した。半分は一点計算、半分は短い構造緩和（20 ステップまで）で、MACE-MPA-0 を GPU（NVIDIA TITAN V、`BCAR` に `DEVICE=cuda`）と CPU 4 コアで実行した。

| | GPU | CPU 4 コア |
|---|---|---|
| 1 回ずつ起動（各フォルダで `vpmdk`） | 99.2 秒 | 92.9 秒 |
| サーバーモード（起動を含む） | 13.8 秒 | 18.6 秒 |

1 回ずつ起動する場合、8 原子の計算自体はすぐ終わり、時間の大半をフォルダごとの Python の起動とモデルの読み込み（GPU では CUDA の初期化も）が占めるので、GPU を使っても速くならない。
サーバーモードではそれが 1 回で済むので、GPU の速さが活きて、CPU より速くなる。1 回の計算が長くなるほど、全体に占める起動時間の割合は小さくなる。
最終エネルギー（`OSZICAR` の最後の `F=`）は、4 通り（GPU と CPU、1 回ずつとサーバー）すべてで、20 フォルダとも表示される桁まで一致した（力と構造は比べていない）。

時間は、ループの直前と直後の時刻の差とした。サーバーモードでは `vpmdk serve` の実行から最後の `vpmdk run` が終わるまでを測った。GPU の計測でも CPU の計測でもプロセスを CPU の 4 コアに固定し、モデルは倍精度で動かした。
この系は最も有利な場合（小さなセル、短い計算）で、大きなセルや長い緩和は測っていない。時間は、ほかの計算を走らせずに測った参考値で、計算機によって変わる。

## Python のスクリプトで回している場合は？

サーバーは必要ない。ASE の calculator（原子構造を渡すとエネルギー・力・応力を返すオブジェクト）を 1 回だけ作り、すべての構造で使い回せばよい。

```python
from ase.io import read
import vpmdk

calc = vpmdk.get_calculator(vpmdk.BackendConfig(mlp="MACE", model="/path/to/mace-mpa-0-medium.model", device="cpu"))
for path in ["calc_000/POSCAR", "calc_002/POSCAR"]:
    atoms = read(path)
    atoms.calc = calc
    print(path, atoms.get_potential_energy())
```

一方、サーバーモードは、ドライバプログラムやシェルのループがフォルダごとに `vpmdk` コマンドを呼び出し、VASP 形式の出力ファイルを読み込む使い方に向いている。

## うまくいかないときは

| 症状 | よくある原因 | 直し方 |
|---|---|---|
| `vpmdk run` がサーバーにつながらない | サーバーがまだ読み込み中か、起動していない | `until vpmdk status …` で待つ。`BCAR` のフォルダで `vpmdk serve` を実行したか確かめる |
| サーバーは動いているのに `vpmdk run` が見つけられない | `serve` だけに `--socket` を付けた | すべてのコマンドに同じ `--socket PATH` を付ける（または `VPMDK_SOCKET` を設定する） |
| まとめて実行しても速くならない | 1 回の計算が起動に比べて長い | 1 フォルダを `time vpmdk` で測る。起動の割合が大きいときだけ効く |
| 異常終了の後にサーバーが残る | スクリプトが `vpmdk stop` の前で止まった | `vpmdk stop` を打つ。`--idle-timeout` を付けておけば、依頼の途絶えたサーバーも止まる |
| 終了コード 5 で断られる | 依頼側の `BCAR` の設定がサーバーと違う。または、サーバーの起動後にモデルのファイルが変わった（0.6.2 以降。更新時刻だけの変化でも起きる） | 依頼側の `BCAR` からポテンシャルの設定を消す。新しい重みを使うにはサーバーを起動し直す |
| Windows でコマンドが無い | Unix ドメインソケットが無い | WSL を使う |

## 使う前に知っておくこと

- **計算は一度に 1 つ。** 依頼は先着順の待ち行列に入る。計算中でも `status` と `stop` には応答する。並列にしたいときは、ソケットを分けて独立したサーバーを起動し、それぞれに十分な CPU コアや GPU メモリを用意する。
- **ソケットに認証は無い。** 問題になるのは主に、ほかの人と共有する計算機（`XDG_RUNTIME_DIR` が無く `/tmp` を共有するクラスタのノードなど）を使うときである。ソケットに接続できる人は誰でも、サーバーを起動したユーザーの権限で、サーバーに計算フォルダを読み書きさせることができる。既定のソケットは `${XDG_RUNTIME_DIR:-/tmp}/vpmdk-<uid>/default.sock` で、自分のユーザーだけがアクセスできるフォルダにある。
  別の場所に置くときは `--socket PATH` か `VPMDK_SOCKET` を使い、権限 `0700` のフォルダに置く。
- **クライアントのタイムアウトは計算を止めない。** `vpmdk run --timeout SEC` は待つのをやめるだけで、受け付けた計算は続く。
- **依頼ごとに同じ乱数列が使われる。** 影響するのは、初速度を乱数で決める MD のように、乱数を使う計算だけである。どの依頼もサーバーが保存した NumPy の乱数の状態から始まるので、乱数を使う同じ入力を送ると同じ乱数列になる。独立な MD を何本も実行するなら、初期構造を変えるか、サーバーを分けるか、1 回ずつ起動する方法を使う。
- **POSIX 環境のみ。** サーバーモードは Unix ドメインソケットを使う（Linux、macOS、WSL）。

設定項目、終了コード、Python クライアントの詳細は[サーバーモードのドキュメント](https://klxuyfk.github.io/VPMDK/user-guide/server-mode/)にある。

## この記事の用語

| 用語 | 意味 |
|---|---|
| 1 回ずつの起動 | フォルダで `vpmdk` と打つこと。起動し、モデルを読み込み、計算して終わる |
| サーバー、クライアント | 動き続ける `vpmdk serve` のプロセスと、サーバーにフォルダを渡してすぐ終わる `vpmdk run` |
| デーモン | コマンドが終了した後も裏で動き続けるプロセス |
| Unix ドメインソケット | 同じ計算機の中のプログラムどうしがやりとりするための特別なファイル |
| 一点計算 | 構造を固定して、エネルギー・力・応力を 1 回だけ求めること |
| `POSCAR`、`INCAR`、`BCAR` | 構造、何を計算するか、VPMDK がどのポテンシャルを使うか（モデルファイル、CPU か GPU か） |
| `OSZICAR`、`OUTCAR`、`CONTCAR`、`vasprun.xml` | VASP 形式の出力。ステップごとのエネルギー、詳しい記録、最後の構造、同じ内容を XML で記録したもの |

## 次のステップ

- **自分のワークフローで測る。** フォルダごとに起動したとき、1 フォルダにかかる時間のうち、起動が占める割合が大きければ、サーバーモードが効く。
- **ループを差し替える。** フォルダを順に処理するスクリプトの `vpmdk` を `vpmdk run` に替える。ループの前に `BCAR` のフォルダで `vpmdk serve --daemon` を起動して `vpmdk status` が成功するまで待ち、ループの後に `vpmdk stop` を置く。
- **並列にしたいときはサーバーを分ける。** `--socket` を変えてサーバーを複数起動し、フォルダを振り分ける。

## 動作を確認した環境 {#env}

| | バージョン・型番 |
|---|---|
| VPMDK | 0.6.0 |
| MACE-MPA-0 | medium のモデル（mace-torch 0.3.14） |
| ASE | 3.27.0 |
| PyTorch | 2.8.0（GPU では CUDA 12.6 用のビルド） |
| Python | 3.13 |
| 計算機 | CPU は AMD Ryzen 9 5950X、GPU は NVIDIA TITAN V（12 GB） |

## よくある質問

### サーバーモードでどれくらい時間が減る？

この記事の計測（8 原子の Si の短い計算を 20 フォルダ、MACE-MPA-0）では、GPU（NVIDIA TITAN V）で 1 回ずつ起動すると 99.2 秒、サーバーモードでは起動を含めて 13.8 秒だった。CPU 4 コアでは、それぞれ 92.9 秒と 18.6 秒だった。時間は、ほかの計算を走らせずに測った参考値で、計算機によって変わる。これはサーバーモードに最も有利な条件での値である。省けるのは起動の時間なので、1 回の計算が長いほど差は小さくなる。

### サーバーモードが効くのはどんなとき？

同じポテンシャルで短い計算を大量に実行するときだ。vpmdk を 1 回ずつ起動するとそのたびにモデルを読み込むが、サーバーはモデルを 1 回だけ読み込んでメモリに保持する。

### サーバーモードの結果は 1 回ずつ起動したときと同じ？

同じだ。どの依頼も、フォルダで vpmdk を実行したときと同じ処理を通り、同じファイルを書き出す。この記事の計測では、20 フォルダすべてで、最終エネルギーが OSZICAR に表示されるすべての桁で一致した。力と構造は比べていない。

### 自分の Python のスクリプトの中でモデルを読み込んだままにできる？

できる。ase.Atoms のエネルギーを Python のループで順に計算するなら、vpmdk.get_calculator で ASE の calculator を 1 回だけ作り、使い回せばよい。サーバーモードは、多数のフォルダで vpmdk コマンドを呼び出す使い方のためのものだ。

### 1 つのサーバーで並列に計算できる？

できない。サーバーは待ち行列から 1 件ずつ依頼を取り出す。並列にしたいときは、ソケットを分けてサーバーを複数起動する。

### Windows で使える？

そのままでは使えない。サーバーモードは Unix ドメインソケットを使うので、Linux や macOS などの POSIX 環境で動く。Windows では WSL を使う。

### ソケットは守られている？

ファイルのアクセス権で守られているだけだ。認証は無いので、自分だけがアクセスできるフォルダにソケットを置く。

### クライアントがタイムアウトしたらどうなる？

クライアントが待つのをやめるだけで、サーバーが受け付けた計算は取り消されない。

## リンク

- [サーバーモードのドキュメント](https://klxuyfk.github.io/VPMDK/user-guide/server-mode/)
- リポジトリの[まとめて実行する例](https://github.com/klxuyfk/VPMDK/tree/main/examples/server_batch)
- ソース：[github.com/klxuyfk/VPMDK](https://github.com/klxuyfk/VPMDK)
