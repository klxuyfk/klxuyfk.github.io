---
date:
  created: 2026-12-15
  updated: 2026-12-26
slug: vpmdk-server-mode
description: >-
  VPMDK's server mode loads an ML potential once for many short runs and writes the same files. Twenty
  8-atom Si folders: 99 s to 14 s on a GPU, 93 s to 19 s on four CPU cores; long runs gain less.
categories:
  - VPMDK
translation: /ja/blog/vpmdk-server-mode/
about_software:
  - name: VPMDK
    repo: https://github.com/klxuyfk/VPMDK
    programmingLanguage: Python
    license: https://spdx.org/licenses/BSD-3-Clause
    softwareVersion: "0.6.0"
faq:
  - q: How much time does server mode save?
    a: In the measurement in this post (twenty folders of an 8-atom Si cell with short jobs, MACE-MPA-0) one-shot runs took 99.2 s on a GPU (NVIDIA TITAN V) and server mode 13.8 s including its start-up; on four CPU cores, 92.9 s and 18.6 s. These are reference wall times measured on an otherwise idle machine and depend on the hardware. This is the most favourable case. What is saved is the start-up, so the gain shrinks as each calculation gets longer.
  - q: When does server mode help?
    a: When you run many short calculations with the same potential. Each one-shot run loads the model again; the server loads it once and keeps it in memory.
  - q: Does server mode give the same results as a one-shot run?
    a: Yes. Each request goes through the same code as vpmdk run in the folder and writes the same files. In the measurement in this post the final energies of all twenty folders agreed in every digit that OSZICAR prints; forces and structures were not compared.
  - q: Can I keep a model loaded inside my own Python script instead?
    a: Yes. If your workflow is a Python loop over ase.Atoms objects, build the calculator once with vpmdk.get_calculator and reuse it; server mode is for workflows that call the vpmdk command in many folders.
  - q: Can one server run calculations in parallel?
    a: No. A server takes requests one at a time from a queue. For parallel work, start several servers with different sockets.
  - q: Does it work on Windows?
    a: Not natively. Server mode uses a Unix-domain socket and runs on POSIX systems such as Linux and macOS; on Windows, use WSL.
  - q: Is the socket protected?
    a: Only by file permissions. There is no authentication, so keep the socket in a directory that only you can access.
  - q: What happens if the client times out?
    a: The client stops waiting, but a calculation that the server has accepted is not cancelled.
---

# Load an ML potential once for many short calculations (VPMDK)

When a structure search or a screening run calls `vpmdk` on hundreds of folders of short jobs
(single points, short relaxations), most of the time goes not into the calculations but into
starting Python, importing PyTorch and loading the model, once per folder.
[VPMDK](https://github.com/klxuyfk/VPMDK)'s server mode keeps one process with the potential
loaded. In each folder you type `vpmdk run` instead of `vpmdk`; that process does the work and
writes the same `OUTCAR`, `OSZICAR`, `CONTCAR` and `vasprun.xml` as before. In the measurement in
this post, the most favourable case (twenty folders of an 8-atom Si cell with short jobs), the
batch took 99.2 s one folder at a time and 13.8 s through the server, start-up included, on a GPU
(92.9 s and 18.6 s on four CPU cores), and the final energies agreed in every printed digit. What is saved is the start-up, so
the gain is large only when each calculation is short and shrinks as calculations get longer; one
server runs one calculation at a time, and it needs Linux, macOS or WSL.

<!-- more -->

*Applies to VPMDK @VPMDK_RELEASE@ and later. The versions and the machine are listed under
[Tested environment](#env).*

## Who is this for, and what will you have at the end?

- **If you already run `vpmdk` in many folders,** skip to
  [Step 2](#step-2-start-the-server). Only `vpmdk serve`, `vpmdk run` and `vpmdk stop` are new.
- **If you are new to VPMDK,** read the [background](#background-in-two-minutes) first. VPMDK runs a
  machine-learning potential on VASP-style input folders; VASP itself is not needed.

At the end you will have a script that runs twenty small calculations through one loaded model, and
a way to measure whether the same trick pays off for your own folders.

## Background in two minutes

**Why is a short run slow?** A machine-learning potential (MLP) is a neural network stored in a
model file. Before the first energy can be computed, the `vpmdk` command has to start Python,
import PyTorch and the potential's package, and read the model into memory. For a cell of a few
atoms the calculation itself is quick, so this start-up dominates, and a loop over folders pays it
again in every folder.

**What does server mode change?** `vpmdk serve` starts a background process (a *server*) that
loads the model once and then waits. `vpmdk run`, typed in a calculation folder, is a small
*client*: it sends the folder to the server through a *Unix-domain socket* (a special file through
which programs on the same computer talk) and waits for the answer. The server computes the folder
exactly as `vpmdk` would and writes the files into it.

```text
model_config/BCAR ──> vpmdk serve (loads MACE once, waits)
                          ▲
calc_000/ ── vpmdk run ───┤   each request: POSCAR + INCAR in,
calc_001/ ── vpmdk run ───┤   OUTCAR, OSZICAR, CONTCAR, vasprun.xml out
   …                      │
calc_019/ ── vpmdk run ───┘
```

## Step 0: install and lay out the folders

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

Create the top folders with `mkdir -p batch/model_config && cd batch`; the Python below makes the
`calc_*` folders. The `BCAR` used here, `model_config/BCAR`, has three lines (replace the path with
that of the downloaded model):

```ini
MLP=MACE
MODEL=/path/to/mace-mpa-0-medium.model
DEVICE=cpu
```

## Step 1: make the calculation folders

The measurement used twenty 8-atom Si cells with the atoms moved randomly by about 0.03 Å: even
folders are single points, odd folders short relaxations. These lines of Python (ASE), run in
`batch/`, make them:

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

| `INCAR` | Meaning |
|---|---|
| `IBRION = -1`, `NSW = 0` | single point: energy, forces and stress of the structure as it is |
| `IBRION = 2`, `ISIF = 2`, `NSW = 20`, `EDIFFG = -0.02` | relax the atoms at fixed cell, at most 20 steps, until every force is below 0.02 eV/Å |

## Step 2: start the server

Put the `BCAR` that selects the potential in a folder of its own and start the server there:

```text
model_config/
└── BCAR       # MLP=..., MODEL=..., DEVICE=...
```

```bash
cd model_config
vpmdk serve --daemon --idle-timeout 3600
vpmdk status
```

`--daemon` returns once the server process has started, but the server accepts work only after the
model has loaded. In scripts, poll `vpmdk status` until it succeeds. `--idle-timeout` stops a
server that has received nothing for that many seconds. When the model is loaded, the server's log
shows a line like `VPMDK server ready at …/vpmdk.sock (pid …)`.

## Step 3: send the calculations

Go into the calculation folder and type `vpmdk run` instead of `vpmdk`:

```bash
cd ../calc_001
vpmdk run
cd ../calc_002
vpmdk run
vpmdk stop
```

The folder needs `POSCAR` and `INCAR` as usual. The potential comes from the server's `BCAR`, so the
request folder can leave the calculator settings out. `vpmdk stop` ends the server. `vpmdk run`
prints the same step lines as `vpmdk`; for `calc_001`, a short relaxation, they begin
`1 F= -.43222796E+02 …` and end after twelve steps at `F= -.43299019E+02`, and the folder gets
`CONTCAR`, `OUTCAR`, `OSZICAR` and `vasprun.xml`. In each line the first number is the step and
`F=` the energy of the cell in eV; `OSZICAR` keeps the same lines, so its last `F=` is the final
energy of the folder.

With many folders, send them from a shell loop. The measurement below was run this way:

```bash
for d in calc_*/; do (cd "$d" && vpmdk run); done
```

The whole batch as one script, from `batch/`:

```bash
(cd model_config && vpmdk serve --daemon --idle-timeout 3600)
until vpmdk status > /dev/null 2>&1; do sleep 0.5; done      # wait until the model is loaded
for d in calc_*/; do (cd "$d" && vpmdk run); done
vpmdk stop
```

Steps 2 and 3 above show the commands one by one; this script is the same thing in one go. For the
one-shot comparison, use a second copy of the folders (the measurement kept separate `oneshot/`
and `server/` copies, so neither mode saw the other's output), put a copy of the `BCAR` into each
of them and run the plain command in the same loop, from inside that copy (for example `batch/oneshot/`):

```bash
for d in calc_*/; do cp ../model_config/BCAR "$d"; done
for d in calc_*/; do (cd "$d" && vpmdk); done
```

## How much time does it save?

Twenty folders, each an 8-atom Si cell with randomly displaced atoms: ten single points and ten
short relaxations (up to 20 steps), MACE-MPA-0 on a GPU (NVIDIA TITAN V, `DEVICE=cuda` in `BCAR`)
and on four CPU cores.

| | GPU | four CPU cores |
|---|---|---|
| One-shot (`vpmdk` in each folder) | 99.2 s | 92.9 s |
| Server mode (start-up included) | 13.8 s | 18.6 s |

In one-shot runs the 8-atom calculation is over at once and most of the time is starting Python and
loading the model in every folder (and, on a GPU, setting up CUDA), so the GPU does not help. The
server pays that once, so the GPU's speed shows and it beats the CPU. The gain shrinks as each
calculation gets longer. The final `F=` in `OSZICAR` agreed in every printed digit in all twenty
folders between any two of the four ways of running (GPU or CPU, one-shot or server); forces and
structures were not compared.

The times are the clock difference around each loop; for server mode, from `vpmdk serve` until the
last `vpmdk run` returned. Both the GPU and the CPU runs were pinned to four CPU cores, with the
model in double precision. The test system is the most favourable case (tiny cells, short jobs);
larger cells and longer relaxations were not measured. The times were measured on an otherwise idle machine;
treat them as reference figures, which depend on the hardware.

## What if my workflow is a Python script?

Then you do not need a server: build the calculator once and reuse it for every structure.

```python
from ase.io import read
import vpmdk

calc = vpmdk.get_calculator(vpmdk.BackendConfig(mlp="MACE", model="/path/to/mace-mpa-0-medium.model", device="cpu"))
for path in ["calc_000/POSCAR", "calc_002/POSCAR"]:
    atoms = read(path)
    atoms.calc = calc
    print(path, atoms.get_potential_energy())
```

Server mode is for the other case: a driver or a shell loop that calls the `vpmdk` command once per
folder and reads VASP files back.

## What goes wrong, and how do I fix it?

| Symptom | Likely cause | Fix |
|---|---|---|
| `vpmdk run` cannot connect | the server has not finished loading, or was never started | wait with `until vpmdk status …`; check that `vpmdk serve` ran in the `BCAR` folder |
| `vpmdk run` finds no server although one is running | a custom `--socket` was used for `serve` but not for `run` | pass the same `--socket PATH` (or set `VPMDK_SOCKET`) for every command |
| the batch is not faster | each calculation is long compared with the start-up | measure one folder with `time vpmdk`; server mode helps only if start-up is a large share |
| a server is left running after a crash | the script stopped before `vpmdk stop` | run `vpmdk stop`; `--idle-timeout` also ends an idle server |
| `vpmdk run` stops with exit code 5 | the `BCAR` in the calculation folder asks for a different setup than the server, or (0.6.2 and later) the model file changed after the server started, even if only its timestamp did | remove the potential settings from that `BCAR`; restart the server to use new weights |
| the command is missing on Windows | no Unix-domain sockets | use WSL |

## What should I know before using it?

- **One calculation at a time.** Requests wait in a first-in, first-out queue. `status` and
  `stop` still answer while a calculation runs. For parallel work, start independent servers
  with different sockets, each with enough CPU or GPU memory.
- **The socket is not authenticated.** This matters mostly on machines shared with other users,
  such as cluster nodes where `XDG_RUNTIME_DIR` may be unset and `/tmp` is shared. Anyone who can connect to it can make the server read and
  write calculation folders as you. The default socket is
  `${XDG_RUNTIME_DIR:-/tmp}/vpmdk-<uid>/default.sock`, in a directory private to your user. A
  custom path goes through `--socket PATH` or `VPMDK_SOCKET`; keep it in a directory with mode
  `0700`.
- **A client timeout does not cancel work.** `vpmdk run --timeout SEC` stops waiting; the
  accepted calculation still runs.
- **Random numbers repeat.** This matters only for calculations that draw random numbers, such
  as MD with random initial velocities. Each request starts from the server's saved NumPy random state, so
  identical stochastic inputs replay the same random stream. For independent MD replicas, use
  different starting structures, separate servers or one-shot runs.
- **POSIX only.** Server mode uses a Unix-domain socket (Linux, macOS, WSL).

The [server-mode guide](https://klxuyfk.github.io/VPMDK/user-guide/server-mode/) lists every option,
the exit codes and a Python client.

## Terms used in this post

| Term | Meaning |
|---|---|
| one-shot run | typing `vpmdk` in a folder: start, load the model, compute, exit |
| server, client | the long-lived `vpmdk serve` process, and the short `vpmdk run` that sends it a folder |
| daemon | a process that keeps running in the background after the command returns |
| Unix-domain socket | a file through which programs on the same computer exchange messages |
| single point | one evaluation of energy, forces and stress for a fixed structure |
| `POSCAR`, `INCAR`, `BCAR` | the structure, the calculation to run, and VPMDK's choice of potential (model file, CPU or GPU) |
| `OSZICAR`, `OUTCAR`, `CONTCAR`, `vasprun.xml` | output in VASP's formats: energies per step, the full log, the final structure, the same data as XML |

## What next?

- **Measure your own workflow.** If start-up takes a large share of the time of a one-shot run
  per folder, server mode helps.
- **Swap the loop.** In the script that walks the folders, replace `vpmdk` with `vpmdk run`.
  Before the loop, start `vpmdk serve --daemon` in the folder with the `BCAR` and wait until
  `vpmdk status` succeeds; after the loop, call `vpmdk stop`.
- **For parallel work, split the servers.** Start several servers with different `--socket`
  paths and divide the folders among them.

## Tested environment {#env}

| | Version or model |
|---|---|
| VPMDK | 0.6.0 |
| MACE-MPA-0 | medium model (mace-torch 0.3.14) |
| ASE | 3.27.0 |
| PyTorch | 2.8.0 (CUDA 12.6 build on the GPU) |
| Python | 3.13 |
| Machine | CPU: AMD Ryzen 9 5950X; GPU: NVIDIA TITAN V (12 GB) |

## FAQ

### How much time does server mode save?

In the measurement in this post (twenty folders of an 8-atom Si cell with short jobs, MACE-MPA-0) one-shot runs took 99.2 s on a GPU (NVIDIA TITAN V) and server mode 13.8 s including its start-up; on four CPU cores, 92.9 s and 18.6 s. These are reference wall times measured on an otherwise idle machine and depend on the hardware. This is the most favourable case. What is saved is the start-up, so the gain shrinks as each calculation gets longer.

### When does server mode help?

When you run many short calculations with the same potential. Each one-shot run loads the model again; the server loads it once and keeps it in memory.

### Does server mode give the same results as a one-shot run?

Yes. Each request goes through the same code as vpmdk run in the folder and writes the same files. In the measurement in this post the final energies of all twenty folders agreed in every digit that OSZICAR prints; forces and structures were not compared.

### Can I keep a model loaded inside my own Python script instead?

Yes. If your workflow is a Python loop over ase.Atoms objects, build the calculator once with vpmdk.get_calculator and reuse it; server mode is for workflows that call the vpmdk command in many folders.

### Can one server run calculations in parallel?

No. A server takes requests one at a time from a queue. For parallel work, start several servers with different sockets.

### Does it work on Windows?

Not natively. Server mode uses a Unix-domain socket and runs on POSIX systems such as Linux and macOS; on Windows, use WSL.

### Is the socket protected?

Only by file permissions. There is no authentication, so keep the socket in a directory that only you can access.

### What happens if the client times out?

The client stops waiting, but a calculation that the server has accepted is not cancelled.

## Links

- [Server-mode guide](https://klxuyfk.github.io/VPMDK/user-guide/server-mode/)
- [Batch example](https://github.com/klxuyfk/VPMDK/tree/main/examples/server_batch) in the repository
- Source: [github.com/klxuyfk/VPMDK](https://github.com/klxuyfk/VPMDK)
