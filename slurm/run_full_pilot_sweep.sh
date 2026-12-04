#!/bin/bash
# Short pilot runs for configs/hqmrboc_132kb_full.yaml (full fine-tuning) on a single
# workstation GPU without Slurm (sasselab11), to check that full fine-tuning trains well
# and to choose the lr before the full run on HoreKa 2.
#
#   cd ~/sds/sd17d003/Anamaria/alphagenome_genomicsxai_code
#   nohup slurm/run_full_pilot_sweep.sh > logs/full_pilot_sweep.log 2>&1 &
#
# Re-running the same command continues where it stopped: finished pilots are skipped,
# an interrupted pilot resumes from its checkpoint_step.pth (written every 5 steps).
# PILOTS="full_lr5e-5 full_lr1e-5" runs only those (in that order); SKIP_RESUME_TEST=1
# skips phase 0.
#
# Phase 0 (~20 min): resume test on the real model. Trains with checkpoint_step.pth every
#   2 optimizer steps, SIGKILLs the whole job right after the first one is written, runs
#   it again and checks that it continued mid-epoch and finished.
# Pilots (each ~7 h on the GB10; LoRA faster): same data, losses, batch 3 x 64 as the
#   real run, but 4 "epochs" of 25 optimizer steps (max_steps_per_epoch; each draws fresh
#   windows from the full fold0 training set) = 100 steps = 19,200 windows (~14% of a
#   real epoch), validation after every 25 steps on one fixed subset of 60 val windows
#   per species (the same for all pilots, so the comparison is paired). warmup 20
#   steps then constant lr (no cosine decay), trajectory losses on from step 1
#   (usage_traj_warmup_epochs 0) so the full loss is what is compared.
#     full_lr2e-5         current plan for the full run
#     lora_ref            the LoRA run's settings (rank 64, lr 1e-4): matched baseline
#     full_lr5e-5
#     full_lr2e-5_head10  trunk 2e-5, new usage heads 2e-4 (head_lr_mult 10)
#     full_lr1e-5
#     full_lr5e-5_head4   trunk 5e-5, heads 2e-4 (head_lr_mult 4): added 2026-12-04 after
#                         head10 beat LoRA; does a faster trunk help once heads are fast?
#                         Not in the default list: run with PILOTS=full_lr5e-5_head4.
# Checkpoints (~5 GB each) are deleted when a pilot finishes. Results:
#   <models>/full_pilot_sweep/summary.tsv and summary.png (updated after every pilot).

set -uo pipefail

AG_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
export AG_ROOT
export AG_CLUSTER=${AG_CLUSTER:-sasselab3}
BASE_CONFIG="${AG_ROOT}/configs/hqmrboc_132kb_full.yaml"
PILOTS=${PILOTS:-"full_lr2e-5 lora_ref full_lr5e-5 full_lr2e-5_head10 full_lr1e-5"}

source "${AG_ROOT}/slurm/env.sh"
set +e

echo "=== GPU processes before start (should be none) ==="
nvidia-smi --query-compute-apps=pid,process_name,used_memory --format=csv
echo

SWEEP_DIR=$(python -c "import os,yaml; c=yaml.safe_load(open('${BASE_CONFIG}')); print(os.path.join(os.path.expandvars(c['output_dir']), 'full_pilot_sweep'))")
mkdir -p "${SWEEP_DIR}/configs"

# ---------------------------------------------------------------------------
# Configs: fixed val subset + one config per pilot (+ the resume test)
# ---------------------------------------------------------------------------
python - "${BASE_CONFIG}" "${SWEEP_DIR}" <<'EOF'
import os, random, sys, yaml
base, sweep = sys.argv[1:3]
c0 = yaml.safe_load(open(base))
rng = random.Random(1950)
for sp in c0["species"]:
    d = os.path.join(sweep, "val_subset", sp["name"]); os.makedirs(d, exist_ok=True)
    p = os.path.join(d, "valid.bed")
    if not os.path.exists(p):   # keep it fixed across re-runs
        lines = open(os.path.expandvars(sp["val_bed"])).read().splitlines()
        open(p, "w").write("\n".join(sorted(rng.sample(lines, min(60, len(lines))))) + "\n")
    sp["val_bed"] = p

common = dict(output_dir=sweep, epochs=4, max_steps_per_epoch=25, warmup_steps=20,
              lr_schedule="constant", usage_traj_warmup_epochs=0, checkpoint_every_steps=5,
              save_every=1000, log_every=5, resume="auto")
lora = dict(mode="lora", lr=1e-4, lora_rank=64, lora_alpha=128,
            lora_targets="q_proj,v_proj,k_proj,linear_embedding", train_components="embedder_1bp")
pilots = {
    "full_lr2e-5": dict(lr=2e-5),
    "lora_ref": lora,
    "full_lr5e-5": dict(lr=5e-5),
    "full_lr2e-5_head10": dict(lr=2e-5, head_lr_mult=10.0),
    "full_lr1e-5": dict(lr=1e-5),
    "full_lr5e-5_head4": dict(lr=5e-5, head_lr_mult=4.0),
    # phase 0: tiny, frequent step checkpoints
    "resume_test": dict(lr=2e-5, epochs=2, max_steps_per_epoch=6, gradient_accumulation_steps=4,
                        checkpoint_every_steps=2, warmup_steps=2, log_every=1),
}
for name, over in pilots.items():
    c = dict(c0); c.update(common); c.update(over); c["run_name"] = name
    if name == "resume_test":   # 9 val windows per species is enough here
        species = []
        for sp in c0["species"]:
            p = sp["val_bed"].replace("valid.bed", "valid_resume_test.bed")
            open(p, "w").write("\n".join(open(sp["val_bed"]).read().splitlines()[:9]) + "\n")
            species.append(dict(sp, val_bed=p))
        c["species"] = species
    yaml.safe_dump(c, open(os.path.join(sweep, "configs", f"{name}.yaml"), "w"), sort_keys=False)
print(f"configs in {sweep}/configs")
EOF

n_epochs_done() {   # rows in a run's epoch_log.csv
    local f="${SWEEP_DIR}/$1/epoch_log.csv"
    [[ -f "$f" ]] && echo $(( $(wc -l < "$f") - 1 )) || echo 0
}

# ---------------------------------------------------------------------------
# Phase 0: kill / resume test
# ---------------------------------------------------------------------------
if [[ "${SKIP_RESUME_TEST:-0}" != 1 && $(n_epochs_done resume_test) -lt 2 ]]; then
    echo "=== Phase 0: kill/resume test ==="
    RT="${SWEEP_DIR}/resume_test"
    rm -rf "${RT}"
    setsid bash "${AG_ROOT}/slurm/jobs/finetune_splice.sh" "${SWEEP_DIR}/configs/resume_test.yaml" \
        > "${SWEEP_DIR}/resume_test_run1.log" 2>&1 &
    PGID=$!
    for _ in $(seq 1 1200); do          # up to 60 min for startup + 2 steps
        [[ -f "${RT}/checkpoint_step.pth" ]] && break
        kill -0 "${PGID}" 2>/dev/null || break
        sleep 3
    done
    if [[ -f "${RT}/checkpoint_step.pth" ]]; then
        kill -9 -- "-${PGID}" 2>/dev/null
        sleep 5
        echo "Killed run 1 (SIGKILL to the job's process group) after checkpoint_step.pth appeared."
        bash "${AG_ROOT}/slurm/jobs/finetune_splice.sh" "${SWEEP_DIR}/configs/resume_test.yaml" \
            > "${SWEEP_DIR}/resume_test_run2.log" 2>&1
        if grep -q "Mid-epoch checkpoint" "${SWEEP_DIR}/resume_test_run2.log" \
           && grep -q "Continuing epoch" "${SWEEP_DIR}/resume_test_run2.log" \
           && [[ $(n_epochs_done resume_test) -ge 2 ]]; then
            echo "RESUME TEST PASSED:"
            grep -E "Mid-epoch checkpoint|Continuing epoch|^Epoch [12]:" "${SWEEP_DIR}/resume_test_run2.log" | cut -c1-140
            rm -f "${RT}"/*.pth
        else
            echo "RESUME TEST FAILED -- see ${SWEEP_DIR}/resume_test_run2.log. Stopping."; exit 1
        fi
    else
        echo "RESUME TEST FAILED: no checkpoint_step.pth -- see ${SWEEP_DIR}/resume_test_run1.log. Stopping."
        exit 1
    fi
    echo
fi

# ---------------------------------------------------------------------------
# Pilots
# ---------------------------------------------------------------------------
for name in ${PILOTS}; do
    if [[ $(n_epochs_done "${name}") -ge 4 ]]; then
        echo "=== ${name}: done, skipping ==="; continue
    fi
    echo "=== ${name}: start $(date) ==="
    bash "${AG_ROOT}/slurm/jobs/finetune_splice.sh" "${SWEEP_DIR}/configs/${name}.yaml"
    status=$?
    echo "=== ${name}: exit ${status} $(date) ==="
    if [[ $(n_epochs_done "${name}") -ge 4 ]]; then
        rm -f "${SWEEP_DIR}/${name}"/*.pth
    fi
    python "${AG_ROOT}/scripts/summarize_full_pilots.py" "${SWEEP_DIR}" || true
done
echo "Sweep finished $(date). Summary: ${SWEEP_DIR}/summary.tsv, summary.png"
