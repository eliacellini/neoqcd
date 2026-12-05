#!/bin/bash
#SBATCH --job-name=classfix
#SBATCH -o reports/classfix_%j.out
#SBATCH -e reports/classfix_%j.err
#SBATCH --nodes=1
#SBATCH --ntasks-per-node=1
#SBATCH --gpus-per-node=4
#SBATCH --cpus-per-task=32
#SBATCH -p boost_usr_prod
#SBATCH --qos=boost_qos_dbg
#SBATCH --time=00:30:00

# Debug jobs of the class-flow inverse fix (branch class-inverse-fix). From the root of the worktree:
#   sbatch -A <account> --chdir=$PWD --export=ALL,MODE=diag job/debug_classfix.sh
#   sbatch -A <account> --chdir=$PWD --export=ALL,MODE=tests job/debug_classfix.sh
#   sbatch -A <account> --chdir=$PWD --nodes=4 --export=ALL,MODE=validate job/debug_classfix.sh --only a,b,c,d
# MODE=diag: main/diag_class_inverse.py on the four GPUs (CASES0..CASES3), then its summary.
# MODE=tests: the unit tests of the fused smearing kernels and of the class-layer inverse (CPU emulation and GPU),
#   and with WITH_DIAG=1 (default) main/diag_class_inverse.py on GPUs 1-3.
# MODE=validate: job/debug_classfix.py, phase-C runs of plan/classfix_test_runs.json side by side.

set -euo pipefail

module load profile/deeplrn
module load cineca-ai/4.1.1
# the virtual environment of the main checkout (a worktree has none); the code is the worktree's, via PYTHONPATH
source /leonardo_work/INF26_sft/ecellini/neoqcd/.sunenv/bin/activate
export PYTHONPATH="$PWD/src${PYTHONPATH:+:$PYTHONPATH}"  # before the production src, after nothing else
export NEOQCD_KERNEL_CACHE="$PWD/.kernel_cache"           # libraries built from this worktree's sources only
export OMP_NUM_THREADS=1
export NCCL_SHM_DISABLE=1
# CUDA graph captures abort if NCCL's cleanup thread polls its events meanwhile (torch 2.0)
export NCCL_ASYNC_ERROR_HANDLING=0

MODE="${MODE:-diag}"
echo "job $SLURM_JOB_ID ($MODE): $SLURM_JOB_NUM_NODES nodes, commit $(git rev-parse --short HEAD), $(git status --porcelain --untracked-files=no | wc -l) local changes, $(date)"
python -c "import neoqcd, torch; print('neoqcd from', neoqcd.__file__, 'torch', torch.__version__)"
# kernel libraries built once, before the processes that share the cache
CUDA_VISIBLE_DEVICES=0 python main/bench_flow_cost.py --prebuild

code=0
case "$MODE" in
diag)
    OUT="reports/classfix_diag_${SLURM_JOB_ID}"
    mkdir -p "$OUT"
    cases=("${CASES0:-K6n4}" "${CASES1:-K9n4}" "${CASES2:-K15n3}" "${CASES3:-K15n4,K24n4}")
    pids=()
    for gpu in 0 1 2 3; do
        CUDA_VISIBLE_DEVICES=$gpu python main/diag_class_inverse.py --cases "${cases[$gpu]}" --out "$OUT" \
            --rounds "${ROUNDS:-3}" > "$OUT/log_gpu$gpu.txt" 2>&1 &
        pids+=($!)
    done
    for pid in "${pids[@]}"; do wait "$pid" || code=1; done
    python main/diag_class_inverse.py --summarize "$OUT" > "$OUT/summary.md" || code=1
    tail -n 3 "$OUT"/log_gpu*.txt
    ;;
tests)
    OUT="reports/classfix_tests_${SLURM_JOB_ID}"
    mkdir -p "$OUT"
    # GPU 0: the fused smearing tests (CUDA builds against the torch path, the captured layer; CPU emulation);
    # CPU: the torch inverses; GPUs 1-3 (WITH_DIAG=1): main/diag_class_inverse.py after the fix (GPU 1 shared
    # with the residual LinkTest)
    CUDA_VISIBLE_DEVICES=0 OMP_NUM_THREADS=8 python -m unittest -v test.test_fused_smearing \
        > "$OUT/test_fused_smearing.txt" 2>&1 &
    pids=($!)
    # the residual-flow kernels next to them (LinkTest: the inverse cap of origin/main 2962d82)
    CUDA_VISIBLE_DEVICES=1 OMP_NUM_THREADS=8 python -m unittest -v test.test_fused_residual.LinkTest \
        > "$OUT/test_fused_residual.txt" 2>&1 &
    pids+=($!)
    CUDA_VISIBLE_DEVICES="" OMP_NUM_THREADS=8 python -m unittest -v test.test_flow_inverses \
        > "$OUT/test_flow_inverses.txt" 2>&1 &
    pids+=($!)
    if [ "${WITH_DIAG:-1}" = 1 ]; then
        cases=("" "${CASES1:-K6n4,K9n4}" "${CASES2:-K15n3}" "${CASES3:-K15n4}")
        for gpu in 1 2 3; do
            CUDA_VISIBLE_DEVICES=$gpu python main/diag_class_inverse.py --cases "${cases[$gpu]}" --out "$OUT" \
                --rounds "${ROUNDS:-3}" > "$OUT/log_gpu$gpu.txt" 2>&1 &
            pids+=($!)
        done
    fi
    for pid in "${pids[@]}"; do wait "$pid" || code=1; done
    [ "${WITH_DIAG:-1}" = 1 ] && { python main/diag_class_inverse.py --summarize "$OUT" > "$OUT/summary.md" || code=1; }
    tail -n 5 "$OUT"/test_*.txt
    ;;
validate)
    # no runs without the CUDA build of the smearing kernels of this worktree
    python -c "import neoqcd.fused_smearing as fs, torch; ok, why = fs.backend_status('cuda', torch.device('cuda:0')); print(ok, why); assert ok"
    python job/debug_classfix.py "$@" || code=$?
    ;;
*)
    echo "unknown MODE $MODE"; code=2
    ;;
esac
echo "done status=$code $(date)"
exit "$code"
