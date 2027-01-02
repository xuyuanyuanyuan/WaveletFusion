#!/bin/bash
set -euo pipefail
export OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 PYTHONNOUSERSITE=1
export CUBLAS_WORKSPACE_CONFIG=:4096:8
pool=(A B C)
"${PYTHON:-python}" -B -u fit.py "${pool[$SLURM_ARRAY_TASK_ID]}" WaveDSTN TimeMixer MultiWave
