#!/bin/bash
#SBATCH --job-name=assign2_32_240
#SBATCH -N 1
#SBATCH --ntasks-per-node=32
#SBATCH --output=assign2_32_240_%j.out
#SBATCH --error=assign2_32_240_%j.err
#SBATCH --partition=cpu
#SBATCH --time=00:10:00

module load compiler/oneapi-2024/mpi

D=7
P=32
PPN=32
PX=4
PY=4
PZ=2
NX=240
NY=240
NZ=240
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
