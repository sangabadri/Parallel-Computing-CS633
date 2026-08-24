#!/bin/bash
#SBATCH --job-name=assign_1
#SBATCH -N 2
#SBATCH --ntasks-per-node=16
#SBATCH --output=assign_1%j.out
#SBATCH --error=assign_1%j.err
#SBATCH --partition=cpu
#SBATCH --time=00:15:00

module load compiler/oneapi-2024/mpi

P=32
M=1048576
D1=31
D2=36
T=10
SEED=1000

OUTFILE=Timing_try_P${P}_M${M}.dat
>$OUTFILE

for RUN in {1..5}; do
  mpirun -np $P ./assignment_try $M $D1 $D2 $T $SEED >>$OUTFILE
done
