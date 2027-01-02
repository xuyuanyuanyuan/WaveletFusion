#!/bin/bash
set -euo pipefail
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 PYTHONNOUSERSITE=1
PY=${PYTHON:-python}
pool=(A B C)
"$PY" -B -u alpha158.py "${pool[$SLURM_ARRAY_TASK_ID]}"
