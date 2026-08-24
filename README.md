# Parallel Computing — CS633 (IIT Kanpur)

Assignments for the **Parallel Computing (CS633)** course at IIT Kanpur. Each assignment implements distributed-memory parallel algorithms in **C** using **MPI** and includes SLURM job scripts for HPC cluster execution, timing analysis, and visualization.

---

## Repository Structure

```
.
├── Assignment1/
│   └── Assignment1/
│       ├── src.c                 # MPI source code
│       ├── plot.py               # Timing box-plot script
│       ├── Report.pdf            # Analysis report
│       ├── Timing_Boxplot.pdf    # Generated timing plot
│       ├── job_scripts/          # SLURM batch scripts
│       ├── timing_data/          # Raw timing measurements
│       ├── output/               # Program outputs
│       └── error/                # SLURM error logs
├── Assignment2/
│   └── Assignment2/
│       ├── src.c                 # MPI source code
│       ├── plot.py               # Scaling plot script
│       ├── requirements.txt      # Python dependencies
│       ├── Report.pdf            # Analysis report
│       ├── timing_data.csv       # Timing measurements
│       ├── job_scripts/          # SLURM batch scripts
│       ├── output/               # Program outputs
│       └── error/                # SLURM error logs
└── LICENSE                       # GNU GPL v3
```

---

## Assignment 1 — Iterative Distance-Based Communication

### Overview

Implements an iterative MPI communication pattern where processes exchange data with partners at two configurable distances (`D1`, `D2`). Each iteration involves:

1. **D1 Communication** — Sender processes transmit data to partners at distance `D1`; receivers compute element-wise squares and return the results.
2. **D2 Communication** — Same structure, but receivers apply a logarithmic transformation instead.
3. **Buffer Update** — Senders prepare data for the next iteration using modular arithmetic and scaling.
4. **Final Reduction** — Local maxima are gathered at rank 0 and the global maximum is printed along with the elapsed time.

A two-phase send/receive ordering prevents deadlocks by alternating which group of processes sends first based on `(rank / D) % 2`.

### Build & Run

```bash
cd Assignment1/Assignment1

# Compile
mpicc -O2 -o src src.c -lm

# Run
mpirun -np <P> ./src <M> <D1> <D2> <T> <seed>
```

| Parameter | Description |
|-----------|-------------|
| `P` | Number of MPI processes |
| `M` | Size of the data array per process |
| `D1` | Distance to first communication partner |
| `D2` | Distance to second communication partner |
| `T` | Number of iterations |
| `seed` | Random number generator seed |

**Example:**

```bash
mpirun -np 16 ./src 1048576 2 4 10 1000
```

### Plotting

```bash
python3 plot.py
```

Generates `Timing_Boxplot.pdf` — box-plots of execution time vs. number of processes for two message sizes (M = 262 144 and M = 1 048 576).

---

## Assignment 2 — 3D Stencil Computation with Halo Exchange

### Overview

Implements a parallel 3D stencil computation over a decomposed domain with multi-field support and iso-surface edge counting. Key features:

1. **3D Domain Decomposition** — The global grid is partitioned across a `px × py × pz` process topology with configurable local grid sizes (`nx × ny × nz`).
2. **Halo Exchange** — Non-blocking `MPI_Isend`/`MPI_Irecv` operations exchange boundary data along all six faces (±x, ±y, ±z). Halo depth is derived from the stencil size: `halo_depth = (d − 1) / 6`.
3. **Computation–Communication Overlap** — Interior stencil points are computed while halo data is in transit; boundary points are computed after `MPI_Waitall`.
4. **Iso-surface Edge Counting** — After each stencil update, edges that cross a user-specified isovalue are counted using a sign-change test along the +x, +y, +z directions.
5. **Global Reduction** — Per-field edge counts are summed across all processes via `MPI_Reduce` and reported by rank 0.

### Build & Run

```bash
cd Assignment2/Assignment2

# Compile
mpicc -O2 -o src src.c -lm

# Run
mpirun -np <P> ./src <d> <ppn> <px> <py> <pz> <nx> <ny> <nz> <T> <seed> <F> <isovalue>
```

| Parameter | Description |
|-----------|-------------|
| `d` | Stencil size (7 → halo depth 1, 13 → halo depth 2) |
| `ppn` | Processes per node |
| `px, py, pz` | Process grid dimensions (must satisfy `px × py × pz = P`) |
| `nx, ny, nz` | Local grid dimensions per process |
| `T` | Number of time steps |
| `seed` | Random number generator seed |
| `F` | Number of scalar fields |
| `isovalue` | Threshold for iso-surface edge detection |

**Example:**

```bash
mpirun -np 32 ./src 7 32 4 4 2 120 120 120 5 1000 2 500
```

### Plotting

```bash
pip install pandas matplotlib
python3 plot.py timing_data.csv
```

Generates `plot.pdf` — a scaling plot of execution time vs. number of processes for different grid sizes.

---

## HPC Environment

All experiments were run on a SLURM-managed HPC cluster. Job scripts are provided in each assignment's `job_scripts/` directory.

**Modules used:**

```bash
module load compiler/oneapi-2024/mpi
```

To submit a job:

```bash
sbatch job_scripts/<script_name>.sh
```

---

## Prerequisites

- **MPI implementation** — Intel MPI (oneAPI 2024), OpenMPI, or MPICH
- **C compiler** — `mpicc` (wraps `gcc`/`icc`)
- **Python 3** — with `numpy`, `matplotlib`, and `pandas` for plotting

---

## License

This project is licensed under the [GNU General Public License v3.0](LICENSE).
