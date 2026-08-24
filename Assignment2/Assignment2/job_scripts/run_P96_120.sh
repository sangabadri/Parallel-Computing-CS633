#!/bin/bash
#SBATCH --job-name=assign2_96_120
#SBATCH -N 2
#SBATCH --ntasks-per-node=48
#SBATCH --output=assign2_96_120_%j.out
#SBATCH --error=assign2_96_120_%j.err
#SBATCH --partition=cpu
#SBATCH --time=00:10:00

module load compiler/oneapi-2024/mpi

D=7
P=96
PPN=48
PX=6
PY=4
PZ=4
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
