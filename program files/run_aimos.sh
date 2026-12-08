#!/bin/bash
set -euo pipefail
#SBATCH --job-name=nmf_bench
#SBATCH --nodes=1
#SBATCH --ntasks-per-node=6
#SBATCH --gres=gpu:6
#SBATCH --gres=nvme
#SBATCH --time=00:20:00
#SBATCH --output=nmf_bench_%j.out

module load spectrum-mpi
module load cuda

cd "$SLURM_SUBMIT_DIR/program files"
make clean
make

SCRATCH_DIR="/gpfs/u/scratch/$(id -gn)/$(whoami)/nmf_data"
NVME_DIR="/mnt/nvme/uid_${SLURM_JOB_UID}/job_${SLURM_JOB_ID}"
mkdir -p "$SCRATCH_DIR"
mkdir -p "$NVME_DIR"

F=2048
T_STRONG=262144   # ~2.1 GB (scale up to 1048576 for ~8.5 GB on multi-node)
K=64
ITERS=30

echo "=== 1. Generate input on GPFS ==="
mpirun -np 6 ./nmf_cuda --input "$SCRATCH_DIR/V_strong.bin" --generate \
    --f $F --t $T_STRONG --k $K --iters 1

echo "=== 2. GPU Strong Scaling (1, 2, 4, 6 V100 GPUs on GPFS) ==="
for P in 1 2 4 6; do
    mpirun -np $P ./nmf_cuda --input "$SCRATCH_DIR/V_strong.bin" \
        --output "$SCRATCH_DIR/ckpt_gpu_${P}" --f $F --t $T_STRONG --k $K \
        --iters $ITERS --checkpoint 15
done

echo "=== 3. CPU Baseline (6 POWER9 ranks on same problem) ==="
mpirun -np 6 ./nmf_cpu --input "$SCRATCH_DIR/V_strong.bin" \
    --output "$SCRATCH_DIR/ckpt_cpu_6" --f $F --t $T_STRONG --k $K \
    --iters 5 --checkpoint 5

echo "=== 4. NVMe vs GPFS I/O Comparison (6 GPUs) ==="
cp "$SCRATCH_DIR/V_strong.bin" "$NVME_DIR/V_strong.bin"
mpirun -np 6 ./nmf_cuda --input "$NVME_DIR/V_strong.bin" \
    --output "$NVME_DIR/ckpt_nvme" --f $F --t $T_STRONG --k $K \
    --iters $ITERS --checkpoint 15