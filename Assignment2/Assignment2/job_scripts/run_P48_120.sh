#!/bin/bash
#SBATCH --job-name=assign2_48_120
#SBATCH -N 1
#SBATCH --ntasks-per-node=48
#SBATCH --output=assign2_48_120_%j.out
#SBATCH --error=assign2_48_120_%j.err
#SBATCH --partition=cpu
#SBATCH --time=00:10:00

module load compiler/oneapi-2024/mpi

D=7
P=48
PPN=48
PX=6
PY=4
PZ=2
NX=120
NY=120
NZ=120
T=5
SEED=1000
F=2
ISOVALUE=500

for i in {1..5}; do
  mpirun -np $P ./src \
    $D $PPN $PX $PY $PZ \
    $NX $NY $NZ \
    $T $SEED $F $ISOVALUE
done
