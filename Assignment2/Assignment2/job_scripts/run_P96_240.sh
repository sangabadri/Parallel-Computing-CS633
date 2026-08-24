#!/bin/bash
#SBATCH --job-name=assign2_96_240
#SBATCH -N 2
#SBATCH --ntasks-per-node=48
#SBATCH --output=assign2_96_240_%j.out
#SBATCH --error=assign2_96_240_%j.err
#SBATCH --partition=cpu
#SBATCH --time=00:10:00

module load compiler/oneapi-2024/mpi

D=7
P=96
PPN=48
PX=6
PY=4
PZ=4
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
