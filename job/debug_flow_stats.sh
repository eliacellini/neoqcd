#!/bin/bash
#SBATCH --account=INF26_sft
#SBATCH --job-name=neoqcd-flow-stats
#SBATCH -e reports/errors_%x_%j
#SBATCH -o reports/output_%x_%j
#SBATCH --gpus-per-node=4
#SBATCH --nodes=1
#SBATCH --ntasks-per-node=1
#SBATCH --cpus-per-task=32
#SBATCH -p boost_usr_prod
#SBATCH --qos=boost_qos_dbg
#SBATCH --time=00:30:00

# Operation count of the flows (src/neoqcd/flow_stats.py): one 30^4 NEO-REX run of the production tau chains at
# A = 0.50 (job/bprod_scheduler.py flags), eager (no CUDA graphs) so that the counters can read the device, from the
# export the chain left in job B (66320957). Prints, per rank, the links each forward call changes per
# configuration, the halo plaquettes of the action change and the iterations per link of the inverse.
# Usage, from the checkout: METHOD=res|class sbatch job/debug_flow_stats.sh
# The checkout may be a worktree: the venv is the production one, the code this checkout's src.

set -euo pipefail

module load profile/deeplrn
module load cineca-ai/
source /leonardo_work/INF26_sft/ecellini/neoqcd/.sunenv/bin/activate
export PYTHONPATH="$PWD/src${PYTHONPATH:+:$PYTHONPATH}"
export OMP_NUM_THREADS=1
export NCCL_SHM_DISABLE=1
export NEOQCD_FLOW_STATS=1

R=/leonardo_scratch/large/userexternal/rdionisi
case "${METHOD:?set METHOD=res or class}" in
  res)
    K=13; LADDER=ladders/30x4_Ld3_n4_pinn_reseta.json
    FLOW=(--nf-layer-type residual --hyper-hidden-dim 16 --hyper-depth 2 --residual-n-pt 1 --residual-mask-mod 4
          --residual-mode class --residual-quadratic --residual-include-imag --residual-coeff-max 0
          --residual-eta-mode hyper) ;;
  class)
    K=24; LADDER=ladders/30x4_Ld3_n4_pinn_class.json
    FLOW=(--nf-layer-type smearing --use-hyper-smearing --hyper-smearing-mode class --hyper-hidden-dim 16
          --hyper-depth 2 --hyper-scale-by-delta --hyper-no-normalize-by-nstep --hyper-rho-eps 0 --hyper-rho-max 0) ;;
  *) echo "METHOD=$METHOD: expected res or class" >&2; exit 2 ;;
esac
OUT="$SCRATCH/flow_stats/${METHOD}_${SLURM_JOB_ID}"
mkdir -p "$OUT"

echo "job $SLURM_JOB_ID: $METHOD K $K, commit $(git rev-parse --short HEAD)"
python -m torch.distributed.run --standalone --nproc_per_node=4 main/main_pt_obc.py \
  --D 4 --T 30 --L 30 --N 3 --beta 6.4 --defect-size 3 --time-slice 15 --space-slice 13 --parameter-min 0 \
  --parameter-max 1 --batch-size 16 --orsteps 4 --thermal-steps 0 \
  --algorithm neorex "${FLOW[@]}" --neorex-protocol-steps "$K" --neorex-heatbath-steps-per-step 1 \
  --fused-kernels --protocol-box --periodic-translation --protocol-symmetric-updates \
  --topology-every 100000 --cooling-steps 60 --topology-replicas top --no-cfg-cache \
  --parameter-ladder "$LADDER" --protocol-patch-halfsize 1 --steps 2000 --max-run-minutes 22 \
  --init-cfgs-from "$R/neoqcd_bprod/scaling_30x4/exports/${METHOD}_n4_K${K}_h1_ext3" \
  --neorex-load-flow "$R/neoqcd/reports/scaling_30x4/flows/${METHOD}_K${K}_neorex.pt" --neorex-eval-flow \
  --main-dir "$PWD" --output-dir "$OUT"
grep -h "flow_stats" "reports/output_${SLURM_JOB_NAME}_${SLURM_JOB_ID}" > "$OUT/flow_stats.txt" || true
