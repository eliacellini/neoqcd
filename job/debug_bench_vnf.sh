#!/bin/bash
#SBATCH --account=INF26_sft
#SBATCH --job-name=neoqcd-bench-vnf
#SBATCH -e reports/errors_%x_%j
#SBATCH -o reports/output_%x_%j
#SBATCH --gpus-per-node=4
#SBATCH --nodes=1
#SBATCH --ntasks-per-node=1
#SBATCH --cpus-per-task=32
#SBATCH -p boost_usr_prod
#SBATCH --qos=boost_qos_dbg
#SBATCH --time=00:30:00

# Cost ratios of the swap-protocol components at 30^4 (main/bench_flow_cost.py): four independent
# single-GPU processes (base, res, class, trex) on the GPUs of one node, then the summary.
# Submit from the checkout to run, with its src first on the path:
#   sbatch --chdir=<checkout> --export=ALL,PYTHONPATH=<checkout>/src job/debug_bench_vnf.sh
# FLOWS: the converted flows of the phase-C job (copied, read-only, into the output directory).

set -euo pipefail

module load profile/deeplrn
module load cineca-ai/
source .sunenv/bin/activate
export OMP_NUM_THREADS=1
export NCCL_SHM_DISABLE=1
export NCCL_ASYNC_ERROR_HANDLING=0

FLOWS="${FLOWS:-/leonardo_scratch/large/userexternal/rdionisi/neoqcd/reports/phaseC_30x4/flows}"
OUT="reports/bench_vnf_${SLURM_JOB_ID}"
mkdir -p "$OUT/flows"
cp "$FLOWS"/{res_K3,res_K5,res_K8,res_K13,class_K6,class_K9,class_K15,class_K24,trex-res_K1}_neorex.pt "$OUT/flows/"
echo "commit $(git rev-parse HEAD)  host $(hostname)  $(date)"
nvidia-smi --query-gpu=index,name,memory.total,clocks.max.sm --format=csv
python -c "import neoqcd; print('neoqcd from', neoqcd.__file__)"

# kernel libraries built (or loaded from ~/.cache/neoqcd/kernels) once, before the four processes
CUDA_VISIBLE_DEVICES=0 python main/bench_flow_cost.py --prebuild

pids=()
gpu=0
for part in base res class trex; do
  CUDA_VISIBLE_DEVICES=$gpu python main/bench_flow_cost.py --part "$part" --out "$OUT" --flows "$OUT/flows" \
    > "$OUT/log_$part.txt" 2>&1 &
  pids+=($!)
  gpu=$((gpu + 1))
done
status=0
for pid in "${pids[@]}"; do
  wait "$pid" || status=1
done
python main/bench_flow_cost.py --summarize "$OUT" > "$OUT/summary.md" || status=1
tail -n 5 "$OUT"/log_*.txt
echo "done status=$status  outputs in $OUT"
exit $status
