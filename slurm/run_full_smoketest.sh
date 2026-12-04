#!/bin/bash
# End-to-end smoke test + timing probe for configs/hqmrboc_132kb_full.yaml (full
# fine-tuning, no LoRA) on a workstation without Slurm (sasselab11, sasselab3).
#
#   cd ~/sds/sd17d003/Anamaria/alphagenome_genomicsxai_code
#   nohup slurm/run_full_smoketest.sh > logs/full_smoketest.log 2>&1 &
#   BATCH=2 nohup slurm/run_full_smoketest.sh > ...     # if batch 3 runs out of GPU memory
#
# Same model, data files, losses, batch size and compile setting as the real run, but on
# small random subsets of the fold0 BEDs (TRAIN_N train / VAL_N val windows per species,
# so oversampling gives 7*TRAIN_N/BATCH micro-batches per epoch) and accumulation 4.
#   Phase A: 3 epochs from the pretrained weights. Checks: forward/backward of the full
#            model at this batch size, epoch 1 -> 2 switch-on of the trajectory losses,
#            validation, checkpoint save. Epochs 2-3 give post-compile timings.
#   Phase B: --epochs 4 with resume auto -> loads epoch_03.pth (weights + AdamW state
#            of all parameters) and trains one more epoch. Checks resume.
# Then prints peak GPU memory of this process, steady-state time per micro-batch, and
# the extrapolated time for one real epoch (44,380 train micro-batches at batch 3,
# 6,294 val batches) and for 10 epochs.
#
# Outputs go to <output_dir>/full_emb_traj_tiss2_hqmrboc_132kb_smoketest/. Its
# checkpoints (~5 GB each) are deleted at the end unless KEEP_CKPT=1.
# Takes roughly 30-60 min depending on the GPU. Check `nvidia-smi` first: the GPU
# should be free, otherwise both the memory and the timing numbers are off.

set -euo pipefail

AG_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
export AG_ROOT
export AG_CLUSTER=${AG_CLUSTER:-sasselab3}

BATCH=${BATCH:-3}
TRAIN_N=${TRAIN_N:-60}
VAL_N=${VAL_N:-9}
KEEP_CKPT=${KEEP_CKPT:-0}
BASE_CONFIG="${AG_ROOT}/configs/hqmrboc_132kb_full.yaml"

# conda env etc. (env.sh does `set -e` and verifies CUDA)
source "${AG_ROOT}/slurm/env.sh"
set -uo pipefail

echo "=== GPU state before start ==="
nvidia-smi --query-gpu=index,name,memory.total,memory.used,utilization.gpu --format=csv
echo

RUN_DIR=$(python - "${BASE_CONFIG}" <<'EOF'
import os, sys, yaml
c = yaml.safe_load(open(sys.argv[1]))
print(os.path.join(os.path.expandvars(c["output_dir"]), c["run_name"] + "_smoketest"))
EOF
)
mkdir -p "${RUN_DIR}"
if ls "${RUN_DIR}"/epoch_*.pth >/dev/null 2>&1; then
    echo "ERROR: ${RUN_DIR} already has checkpoints; remove them first so phase A starts fresh." >&2
    exit 1
fi
SMOKE_CONFIG="${RUN_DIR}/smoketest_config.yaml"

# Subset BEDs + smoke config
python - "${BASE_CONFIG}" "${RUN_DIR}" "${SMOKE_CONFIG}" "${TRAIN_N}" "${VAL_N}" "${BATCH}" <<'EOF'
import os, random, sys, yaml
base, run_dir, out, train_n, val_n, batch = sys.argv[1:7]
train_n, val_n, batch = int(train_n), int(val_n), int(batch)
c = yaml.safe_load(open(base))
rng = random.Random(1950)
for sp in c["species"]:
    d = os.path.join(run_dir, "beds", sp["name"]); os.makedirs(d, exist_ok=True)
    for key, n, fn in (("train_bed", train_n, "train.bed"), ("val_bed", val_n, "valid.bed")):
        lines = open(os.path.expandvars(sp[key])).read().splitlines()
        sub = sorted(rng.sample(lines, min(n, len(lines))))
        p = os.path.join(d, fn); open(p, "w").write("\n".join(sub) + "\n")
        sp[key] = p
c.update(run_name=os.path.basename(run_dir), output_dir=os.path.dirname(run_dir),
         epochs=3, batch_size=batch, gradient_accumulation_steps=4,
         warmup_steps=5, log_every=2, resume="auto")
yaml.safe_dump(c, open(out, "w"), sort_keys=False)
print(f"smoke config: {out}")
EOF

# Peak GPU memory of the training process (not of other users on the same GPU)
GPU_LOG="${RUN_DIR}/gpu_mem.csv"
: > "${GPU_LOG}"
(
    while sleep 5; do
        pids=$(pgrep -f "finetune_splice.py.*smoketest_config" | tr '\n' '|')
        [[ -z "${pids}" ]] && continue
        nvidia-smi --query-compute-apps=pid,used_memory --format=csv,noheader,nounits 2>/dev/null \
            | awk -F', ' -v p="|${pids}" -v t="$(date +%s)" 'index(p, "|"$1"|") {print t","$1","$2}' >> "${GPU_LOG}"
    done
) &
MON_PID=$!
trap 'kill ${MON_PID} 2>/dev/null' EXIT

T0=$(date +%s)
echo "=== Phase A: 3 epochs from pretrained weights (batch ${BATCH}) ==="
bash "${AG_ROOT}/slurm/jobs/finetune_splice.sh" "${SMOKE_CONFIG}" || { echo "PHASE A FAILED"; exit 1; }
T1=$(date +%s)
echo "=== Phase B: resume from epoch_03.pth, one more epoch ==="
bash "${AG_ROOT}/slurm/jobs/finetune_splice.sh" "${SMOKE_CONFIG}" --epochs 4 || { echo "PHASE B FAILED"; exit 1; }
T2=$(date +%s)
kill ${MON_PID} 2>/dev/null || true

echo
echo "=== Summary ==="
python - "${RUN_DIR}" "${BATCH}" "${TRAIN_N}" "${VAL_N}" "$((T1 - T0))" "$((T2 - T1))" <<'EOF'
import csv, glob, os, re, sys
from datetime import datetime
run_dir, batch, train_n, val_n, ta, tb = sys.argv[1:7]
batch, train_n, val_n, ta, tb = int(batch), int(train_n), int(val_n), int(ta), int(tb)

mem = [int(r[2]) for r in csv.reader(open(os.path.join(run_dir, "gpu_mem.csv"))) if len(r) == 3]
print(f"Peak GPU memory (this process): {max(mem)/1024:.1f} GiB" if mem else "Peak GPU memory: not captured")

rows = list(csv.DictReader(open(os.path.join(run_dir, "epoch_log.csv"))))
ts = {int(r["epoch"]): datetime.fromisoformat(r["timestamp"]) for r in rows}
for r in rows:
    print(f"  epoch {r['epoch']}: train_loss={float(r['train_loss']):.3f} val_loss={float(r['val_loss']):.3f} lr={float(r['learning_rate']):.2e}")
resumed = any("Auto-resume: found" in open(f).read() and "epoch_03.pth" in open(f).read()
              for f in glob.glob(os.path.join(run_dir, "train_*.log")))
print(f"Resume from epoch_03.pth in phase B: {'OK' if resumed and 4 in ts else 'NOT CONFIRMED'}")

# steady-state per-micro-batch time from epochs 2-3 (post-compile)
bt = []
for f in sorted(glob.glob(os.path.join(run_dir, "train_*.log"))):
    for line in open(f):
        m = re.search(r"Epoch ([23]) step .*batch_time=([\d.]+)s", line)
        if m:
            bt.append(float(m.group(2)))
n_train_mb = -(-7 * train_n // batch)          # oversampled to the largest species
n_val_b = sum(-(-val_n // batch) for _ in range(7))
if bt and 2 in ts and 3 in ts:
    t_mb = sorted(bt)[len(bt) // 2]
    ep = (ts[3] - ts[2]).total_seconds()        # train + val + checkpoint save, post-compile
    t_train = n_train_mb * t_mb
    t_valsave = max(ep - t_train, 0.0)
    real_mb = 44380 * 3 / batch                 # 133,140 windows per epoch (oversampled)
    real_vb = 18873 / batch
    # val/save overhead: scale val part by batch count; assume ~2 min of it is the ckpt save
    est_val = max(t_valsave - 120, 0) * real_vb / n_val_b
    est_ep = real_mb * t_mb * 1.08 + est_val + 120    # +8% data-loader / optimizer-step stalls (LoRA run: 33 s/step vs 64 x 0.47 s)
    print(f"Median batch_time epochs 2-3: {t_mb:.2f} s per micro-batch of {batch}  (LoRA run on Helix: 0.47 s at batch 3)")
    print(f"Smoke epoch 3: {ep/60:.1f} min ({n_train_mb} train micro-batches, {n_val_b} val batches)")
    print(f"Estimated real epoch: train {real_mb*t_mb*1.08/3600:.1f} h + val/save {(est_val+120)/3600:.1f} h = {est_ep/3600:.1f} h")
    print(f"Estimated 10 epochs: {10*est_ep/3600:.0f} h = {10*est_ep/86400:.1f} days (+ ~10 min startup/compile per restart)")
else:
    print("Not enough timing data for an estimate (see train_*.log).")
print(f"Wall time: phase A {ta/60:.0f} min, phase B {tb/60:.0f} min")
if batch != 3:
    print(f"NOTE: ran at batch {batch}; for the real run set batch_size: {batch} and "
          f"gradient_accumulation_steps: {192 // batch} in configs/hqmrboc_132kb_full.yaml (effective 192).")
EOF

if [[ "${KEEP_CKPT}" != 1 ]]; then
    rm -f "${RUN_DIR}"/epoch_*.pth "${RUN_DIR}"/best_model.pth
    echo "Deleted smoke-test checkpoints (KEEP_CKPT=1 keeps them)."
fi
