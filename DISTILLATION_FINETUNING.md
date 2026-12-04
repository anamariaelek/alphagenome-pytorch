# Fine-tuning with distillation from the pretrained AlphaGenome

This document explains how splice fine-tuning can keep what the pretrained AlphaGenome already predicts while
it learns a new dataset (here Brawand et al., six primates, six tissues). It covers the idea, every loss term,
how the teacher is run inside the training loop, the configuration, logging, tests, and the first comparison
experiment. The code is in:

| file | what it holds |
|---|---|
| [`src/alphagenome_pytorch/extensions/finetuning/splice_distill.py`](src/alphagenome_pytorch/extensions/finetuning/splice_distill.py) | `SpliceDistiller` (the frozen teacher) and the loss functions |
| [`src/alphagenome_pytorch/extensions/finetuning/splice_training.py`](src/alphagenome_pytorch/extensions/finetuning/splice_training.py) | `train_epoch_splice` / `validate_splice`: where the teacher and the losses are called |
| [`scripts/finetune_splice.py`](scripts/finetune_splice.py) | command-line options, building the teacher, epoch logging |
| [`configs/brawand_132kb_junctions_distill.yaml`](configs/brawand_132kb_junctions_distill.yaml) | full run: `lora_64_emb_tiss_obs_jx_brawand_132kb` plus distillation |
| [`configs/brawand_132kb_junctions_distill_quick.yaml`](configs/brawand_132kb_junctions_distill_quick.yaml), [`configs/brawand_132kb_junctions_quick.yaml`](configs/brawand_132kb_junctions_quick.yaml) | matched short runs with and without distillation |
| [`tests/unit/test_splice_distill.py`](tests/unit/test_splice_distill.py) | unit tests |

---

## 1. The problem: fine-tuning forgets

The Brawand fine-tune `lora_64_emb_tiss_obs_jx_brawand_132kb` (LoRA rank 64 on q/k/v and the linear embedding,
trained 1 bp embedder, per-species organism embeddings, per-species usage heads, junction head; 10 epochs) fits
the Brawand usage data, but it also changes predictions that the pretrained model got right. The clearest case is
in the human-lineage analysis (`archaic_hominin_splicing`, steps file 08, Step 12). Each model predicts which
splice sites the human-lineage substitutions create; those sites are then looked up in Brawand:

| new splice sites predicted by the substitutions | pretrained AG1 | Brawand fine-tune |
|---|---|---|
| sites predicted | 5,334 | 2,148 |
| human-specific in Brawand, of the testable sites | 98.6% | 74.4% |

The fine-tune predicts fewer than half as many new sites, and a quarter of the ones it predicts are used by
the apes as well, so they are not human-specific gains. The pretrained model's sequence-to-splice-site mapping,
learned from far more data than Brawand, has been partly overwritten.

## 2. The idea: the pretrained model as a frozen teacher

This is *learning without forgetting* (Li & Hoiem 2017), also called self-distillation. Next to the model being
fine-tuned (the **student**), a frozen copy of the pretrained AlphaGenome (the **teacher**) runs on every training
window. The teacher's predictions on that window become extra soft targets for the student. The student
therefore learns the new data where the new data has something to say, and is pulled back towards the pretrained
predictions everywhere else.

```
                        one batch of 131,072-bp windows (one species)
                                        |
              +-------------------------+--------------------------+
              |                                                    |
   TEACHER: pretrained AlphaGenome, frozen,          STUDENT: model being fine-tuned (LoRA, ...)
   torch.no_grad, organism -> human (0)              organism = its own species index
              |                                                    |
       1 bp embeddings (deleted after use)                 1 bp embeddings
              |                                                    |
   +----------+-----------+---------------+          +-------------+--------------+-------------+
   |                      |               |          |             |              |             |
 cls head          usage head (734)  junction head  cls head   new usage head  new junction  pretrained usage /
 (pretrained)      at selected sites (32 tissues)  (fine-tuned) (per species)  head          junction heads,
   |                      |               |          |             |              |        FROZEN, at the
   |                      |               |          |        task losses on Brawand data   teacher's sites
   |                      |               |          |        (cls CE, usage BCE +          |
   |                      |               |          |         tissue contrast, junctions)  |
   +------ KL ------------|---------------|----------+                                      |
                          |               |   
                          +------------------------- Bernoulli KL ------------------------- +
                                          |                                                 | 
                                          +--------- junction KL + Poisson deviance ------- +

   total loss = task losses + w_cls * L_cls + w_usage * L_usage + w_junction * L_junction
```

Three things are distilled:

1. **Splice-site classification**: the 5-class softmax (donor +, acceptor +, donor −, acceptor −, background)
   at every position. The student's classification head is the one being fine-tuned; the target is the
   teacher's softmax.
2. **Pretrained usage tracks**: the pretrained usage head predicts 734 tracks (GTEx-style tissues × strands).
   The new data has only six tissues, so the student gets new per-species usage heads and the pretrained head
   is not used by the fine-tuned model. Distillation keeps a **frozen** copy of that pretrained head and applies
   it to both the teacher's and the student's embeddings. The student's trunk must keep producing embeddings
   from which the pretrained head still reads the pretrained usage.
3. **Pretrained junction tracks**: the same for the pretrained junction head (367 human tissues × 2 strands),
   applied at the sites the teacher predicts, on a random subset of tissues per batch.

Terms 2 and 3 constrain the **trunk**, not a head: they are what prevents the representation itself from
drifting, while the new heads are free to fit the new data.

### Why a live teacher and not cached predictions

Running the teacher costs one extra forward pass per batch. The alternative would be to predict every training
window once and store the predictions as extra targets. The two are equivalent here, because training has no data
augmentation (no shifts, no reverse complement), so every epoch sees exactly the same windows. The live teacher
was chosen because it needs no extra storage (the classification logits alone are 131,072 × 5 values per window,
for ~125,000 windows, plus the site-level usage and junction targets), no preprocessing step, and stays correct if
windows, augmentation or the site selection change later.

## 3. The teacher

`SpliceDistiller.from_pretrained` loads the pretrained weights (`distill_teacher_weights`, by default the run's
`pretrained_weights`, i.e. `checkpoints/model_fold_0.safetensors`) with the same dtype policy as the student
(float32 parameters, bfloat16 compute). It then:

- removes the genomic-track heads and the contact-map head, which distillation does not use;
- removes the junction head unless the junction term is on;
- puts the model in eval mode and sets `requires_grad = False` on every parameter, so the teacher receives no
  gradients and is not in the optimizer;
- is not part of the student, so it is **not saved** in checkpoints.

### Organism mapping

The pretrained model knows two organisms (0 = human, 1 = mouse); the student has one index per Brawand species
(0 human, 1 chimpanzee, 2 bonobo, 3 gorilla, 4 orangutan, 5 macaque). The teacher needs a pretrained organism
for each window. The map is taken from `organism_embedding_init`, the same setting that initialises the student's
primate embeddings from the human one; in the Brawand configs every species maps to 0 (human). The teacher's
trunk and the frozen pretrained heads run with the mapped index; the student keeps its own. The constructor
refuses a map that points outside the pretrained organisms.

So for a chimpanzee window, the target is "what the pretrained model predicts for this sequence as if it were
human". That is what we want to preserve: the pretrained sequence-to-splicing mapping. Species-specific
deviations are learned from the Brawand data by the task losses.

## 4. The loss terms

All three terms are written so that they are **exactly 0 when the student matches the teacher**. At the start of
training the student is (almost) a copy of the teacher (LoRA starts at zero, the primate embeddings start from the
human one), so the distillation loss starts near 0 (logged values ~3 × 10⁻⁴) and grows only as fine-tuning moves
the student away. A cross-entropy against soft targets would instead start at the teacher's entropy, which carries
no gradient signal but makes the logged value hard to read.

### 4.1 Classification: KL on the splice-class softmax

`classification_distill_loss(student_logits, teacher_logits, loss_mask, site_threshold)`

$$
L_\text{cls} = \frac{1}{N_\text{sites}} \sum_{b,\,i \in \text{mask}} \;\sum_{c=1}^{5} p^T_{bic}\,\big(\log p^T_{bic} - \log p^S_{bic}\big)
$$

- $p^T$, $p^S$: teacher and student softmax over the 5 classes at position $i$ of window $b$.
- The sum runs over every position in the window's `loss_mask` (the same mask as the task's classification loss).
- **Normalisation by teacher sites:** $N_\text{sites}$ is the number of positions where the teacher's
  P(not background) > `distill_site_threshold` (0.1), at least 1. A mean over all ~131,000 positions would be
  dominated by confident background, where the KL is ~0, and the term would vanish. Dividing the sum by the number
  of splice sites puts the loss on a per-site scale, comparable to the classification cross-entropy.

### 4.2 Pretrained usage: Bernoulli KL at selected sites

**Where.** Usage is only meaningful at splice sites, so the term is computed at a set of positions per window
(`select_distill_positions`):

- the teacher's top `distill_max_sites` (512) positions by P(not background), kept only if above the threshold and
  inside the `loss_mask`. This includes sites the pretrained model uses but the new data does not measure, which
  are the sites most at risk of being forgotten;
- the dataset's annotated usage sites (`batch["usage_positions"]`), so the measured sites are covered too.
  Annotated sites that are already among the teacher's valid sites are dropped, so no site is counted twice.

**What.** The teacher's and the student's 1 bp embeddings are gathered at those positions and passed through the
same frozen pretrained usage head, with the teacher's organism index. The head returns logits for the 734 tracks
and an organism-specific track mask.

$$
L_\text{usage} = \frac{1}{|M|}\sum_{(b,k,t)\in M} \Big[ q^T \big(\log\sigma(u^T) - \log\sigma(u^S)\big) + (1-q^T)\big(\log\sigma(-u^T) - \log\sigma(-u^S)\big) \Big]
$$

where $u^T, u^S$ are the teacher's and student's usage logits, $q^T = \sigma(u^T)$, and $M$ is the set of valid
(window, site, track) entries. This is the KL between two Bernoulli distributions, equal to the soft-target BCE
minus the teacher's entropy, so its scale does not depend on how uncertain the teacher is.

Gradients flow through the student's embeddings into the trunk (LoRA weights, 1 bp embedder, organism embedding).
The pretrained usage head itself is frozen.

### 4.3 Pretrained junctions: partner-split KL + total-count deviance

**Where.** Positions are chosen the way the pretrained model chooses them, with
`generate_splice_site_positions` on the teacher's class probabilities (masked by `loss_mask`): for each of the four
site lists (donor +, acceptor +, donor −, acceptor −) the top `distill_junction_sites` (256) positions above the
threshold. (The pretrained model uses 512; 256 is the fine-tuning junction head's list length.)

**Which tissues.** The pretrained junction head predicts counts for every donor × acceptor pair in each of 367
tissues; the intermediate tensors (batch × sites × tissues × 768) for all tissues would need tens of GB. Each batch
therefore uses a random subset of `distill_junction_tissues` (32) of the organism's tissues. A small head with 32
tissue slots shares the pretrained head's projection (`conv`); the sampled tissues' RoPE parameters are copied into
it for each batch. Teacher and student use the same subset within a batch. Each batch covers 32 of the 367
tissues, so over the thousands of batches of an epoch every tissue is covered many times.

Two random generators are used: one for training, which continues across epochs, and one for validation, reset at
the start of every validation pass. Validation therefore always scores the same tissue subsets and its value is
comparable between epochs.

The junction head runs in float32 outside autocast, as the fine-tuning junction loss does: the donor × acceptor
products overflow or lose precision in bfloat16.

**Loss.** The pretrained junction loss is a cross-entropy on how a site's reads split over its partner sites (per
donor over acceptors, per acceptor over donors) plus 0.2 × a Poisson loss on each site's total reads.
`junction_distill_loss` rewrites both parts so they are 0 at a perfect match. With $t$, $s$ the teacher and
student counts (window × donor × acceptor × tissue), masked by the head's `splice_junction_mask`:

$$
L_\text{junction} = \underbrace{\mathrm{KL}_\text{donor axis}(t\,\|\,s) + \mathrm{KL}_\text{acceptor axis}(t\,\|\,s)}_\text{how reads split over partners}
\;+\; 0.2\,\underbrace{\big(D(\textstyle\sum_\text{acc} t,\, \sum_\text{acc} s) + D(\sum_\text{don} t,\, \sum_\text{don} s)\big)}_\text{total reads per site}
$$

- each KL normalises the counts along one axis into a distribution (with ε = 10⁻⁷, as the pretrained loss) and is
  averaged over the slices that have any unmasked entry;
- $D(t, s) = s - t + t\log(t/s)$ is the Poisson deviance, averaged over unmasked sites;
- the totals are **not** soft-clipped. The pretrained loss compresses observed totals above 10; applied to the
  teacher's predictions, that would push the student below the teacher.

### 4.4 Combined objective

```
total = cls_weight * L_cls_task + usage_weight * L_usage_task + junction_weight * L_junction_task
      + distill_cls_weight * L_cls + distill_usage_weight * L_usage + distill_junction_weight * L_junction
```

All distillation weights are 1.0 in the distillation configs. With the weights at 0 (the default), the distiller is
not built and training is exactly as before.

## 5. Inside the training step

In `train_epoch_splice` (and the same way in `validate_splice`):

1. `distiller.train()` at the start of the epoch (`distiller.eval()` before validation) selects the tissue-subset
   generator.
2. For each batch, inside the same autocast context as the student:
   `targets = distiller.teacher_targets(seq, org_idx, batch)` under `torch.no_grad`. The teacher runs **before**
   the student, and only small tensors are kept: classification logits, the selected positions, the usage logits
   at those positions, the junction positions, tissues, counts and mask. The teacher's full 1 bp embeddings
   (channels × 131,072 per window) are deleted before the student's forward pass, so they do not coexist with the
   student's activations.
3. The student's forward pass and task losses run unchanged (classification, usage, junction).
4. `d_loss, parts = distiller.loss(targets, emb_1bp, cls_logits)` computes the three terms from the student's
   1 bp embeddings and classification logits; the weighted sum is added to the total loss, and `targets` is freed.
5. Backward and the optimizer step are unchanged. Gradient accumulation works as before (the distillation loss
   is part of the per-batch loss).

The organism index of the batch decides the teacher's organism. Batches are single-species
(`SpeciesGroupedSampler`), so one tissue subset per batch is valid for all windows in it.

### Cost

- **Time:** one extra forward pass without backward per batch. The estimate was +25–35% per step with gradient
  checkpointing. Measured on kaessmannserver (RTX 3090, batch 2, 131 kb, junctions on): 1.76 s per batch with
  distillation. A matched measurement without distillation on the same GPU has not been made yet; the sasselab3
  numbers (1.1 s without, 2.0 s with) were taken at different load of a shared GPU and are not comparable.
- **GPU memory:** 18.5 GB at batch 2 on the RTX 3090, all terms on. The teacher's parameters (a second copy
  of the pretrained model, float32) are the main addition; its activations are freed before the student runs.
- **Host memory:** unchanged. (`--cache-genome` holds the six genomes in RAM, ~72 GB peak, independent of
  distillation.)

## 6. Configuration

Options (YAML key / command-line flag), all in the "Distillation" group of `finetune_splice.py`:

| key | default | meaning |
|---|---|---|
| `distill_cls_weight` | 0 | weight of the classification KL (0 = off) |
| `distill_usage_weight` | 0 | weight of the pretrained-usage Bernoulli KL |
| `distill_junction_weight` | 0 | weight of the pretrained-junction term |
| `distill_teacher_weights` | `pretrained_weights` | teacher checkpoint |
| `distill_max_sites` | 512 | teacher sites per window for the usage term (plus annotated sites) |
| `distill_site_threshold` | 0.1 | P(not background) for a teacher site (cls normalisation, usage sites); per-class probability for junction sites |
| `distill_junction_sites` | 256 | sites per list for the junction term |
| `distill_junction_tissues` | 32 | pretrained junction tissues per batch |

The teacher is built when any weight is > 0. Its tissue generators are seeded with `seed` (0 if unset). The
options are saved in the run's `config.json` with everything else.

### Configs

- `configs/brawand_132kb_junctions_distill.yaml`: a copy of `brawand_132kb_junctions.yaml` (the config of
  `lora_64_emb_tiss_obs_jx_brawand_132kb`) that differs only in the distillation block (all three weights 1.0)
  and `run_name: lora_64_emb_tiss_obs_jx_distill_brawand_132kb`. This is the full comparison run.
- `configs/brawand_132kb_distill.yaml`: the same without the junction head and junction distillation.
- `configs/brawand_132kb_junctions{,_distill}_quick.yaml`: the matched short pair (Section 9).

Example:

```bash
slurm/submit.sh --gpu-mem 80 --mem 64G --cpus 4 --time 48:00:00 \
    finetune_splice configs/brawand_132kb_junctions_distill.yaml --batch-size 6 --gradient-accumulation-steps 32
```

Batch size × accumulation steps should stay 192 to match the baseline. Because `RMSBatchNorm` normalises with
stored statistics, not per-batch ones, 2 × 96, 3 × 64 and 6 × 32 give the same optimisation.

## 7. Logging

- **Step log** (stdout / `train_*.log`): after the task losses, `distill=<weighted total> (cls=… usage=…
  junction=…)`, the unweighted terms averaged since the last log line.
- **Step CSV** (`training_log.csv`): `train_distill_loss`, `train_distill_cls_loss`, `train_distill_usage_loss`,
  `train_distill_junction_loss`.
- **Epoch CSV** (`epoch_log.csv`): `train_distill_*` and `val_distill_*` (loss, cls, usage, junction), also per
  species in validation.
- **Plots:** `alphagenome_genomicsxai/scripts/plot_epoch_log.py` adds one row per distillation term that is
  non-zero (teal), after the task-loss rows.

`val_loss` includes the weighted distillation loss (it is the training objective). To compare a distillation run
with a run without distillation, compare the task losses (`val_cls_loss`, `val_usage_loss`,
`val_junction_loss`) or the downstream evaluations, not `val_loss`. The best checkpoint (`best_model.pth`) is chosen
on this `val_loss`.

## 8. Tests

`tests/unit/test_splice_distill.py` (11 tests; together with the junction and loss tests, 49 pass):

- the losses are 0 at a perfect match (Bernoulli KL also against its closed form; classification KL normalised by
  teacher sites; junction KL and deviance);
- the loss mask and the track mask exclude entries;
- position selection is the union of teacher sites and annotated sites, without duplicates; gathering embeddings
  at positions;
- the distiller refuses an organism map that points outside the pretrained organisms;
- a student identical to the teacher gets a distillation loss of 0;
- junction tissue subsets are valid tissues of the organism and repeat exactly in validation;
- with a stub model (trunk + cls/usage/junction heads) trained for a few steps, the distillation terms (with and
  without the junction term) go down while the teacher stays unchanged and receives no gradients.

A CPU smoke test with the real checkpoint (16 kb window) confirmed that the terms are ~0 at initialisation, that
gradients reach the student, that the teacher gets none, and that the junction term reacts to a perturbation of the
student.

## 9. First experiment: matched short runs (2026-12-01/02)

The full run (20-epoch schedule, ~31 h per epoch on an A40 or RTX 3090) could not finish in time, so a matched pair
of short runs compares distillation against no distillation directly:

| | `..._jx_distill_brawand_132kb_quick` | `..._jx_brawand_132kb_quick` (control) |
|---|---|---|
| config | `brawand_132kb_junctions_distill_quick.yaml` | `brawand_132kb_junctions_quick.yaml` |
| distillation weights | 1.0, 1.0, 1.0 | 0 |
| everything else | identical: | |
| data | 1,700 train / 150 validation windows per species, seeded random subset of fold 0 (`alphagenome_genomicsxai/data/quick_subset_132kb/`) | |
| schedule | 2 epochs × 318 steps, batch 2 × 16 (effective 32), warmup 50, lr 1e-4 cosine, seed 1950 | |
| host | kaessmannserver (RTX 3090) | sasselab3 (RTX PRO 6000, shared) |

**Evaluation.** Step 12 of `archaic_hominin_splicing/scripts/steps_08_finetuned_benchmark.sh` on the 6,152
candidate human-lineage substitutions on chromosomes 1, 2, 4, 8, 9, 12, 14, 15, 19, 20, 21 (`epoch_02.pth`):
hg38 versus ancestral allele, every site whose predicted usage or site probability changes by ≥ 0.08, then the
Brawand lookup (09.1) and the paired comparison with AG1 (08.9). The question is whether the distillation run keeps
the pretrained model's share of human-specific predicted gains (98.6% for AG1, 74.4% for the full fine-tune) while
the control drifts.

640 steps at batch 32 is about 16% of one epoch of the full run. For the quick runs, "trained" in the held-out split
means inside their 1,700 human training windows, so the results below use all sites. The full run
(`lora_64_emb_tiss_obs_jx_brawand_132kb`, `epoch_08.pth`) is included on the same substitutions (08.9 with
`--ft-sites-dir` of a quick run). AG1's rows are identical in all three comparisons.

### Results (2026-12-02)

![What Brawand shows for the predicted new sites](../archaic_hominin_splicing/presentation/ag_gains_distill_quick_classes.png)

*Predicted new sites (gains) of the 6,152 substitutions, as site × tissue, by what Brawand shows for them; number
of predictions on the right. Left: new by usage (≤ 0.05 → ≥ 0.1); right: new by splice-site probability (≤ 0.1 →
≥ 0.5). Script: `archaic_hominin_splicing/manuscript/figures/presentation_distill_quick.py`.*

New by splice-site probability (`on_off_ss`, gains; site × tissue):

| | predicted | human-specific | shared with apes | absent in human | human-specific / (human-specific + shared) | human-specific / testable |
|---|---|---|---|---|---|---|
| pre-trained AG1 | 2,754 | 118 | 3 | 230 | 97.5% | 33.6% |
| fine-tuned + distillation (quick) | 3,048 | 103 | 3 | 692 | **97.2%** | 12.9% |
| fine-tuned (quick control) | 858 | 90 | 39 | 131 | 69.8% | 34.6% |
| fine-tuned, 10 epochs (full run) | 930 | 97 | 24 | 139 | 80.2% | 37.3% |

New by usage (`on_off_usage`, gains): human-specific / (human-specific + shared) 69.9% (AG1), 95.4% (distillation),
51.9% (control), 56.3% (full run); human-specific / testable 24.0%, 11.5%, 26.1%, 29.9%. ("Testable" excludes
"human uses it, apes untested" and "untestable", as in 08.9's precision.)

Validation task losses after 2 epochs (distillation vs control): classification 0.0016 vs 0.0006, usage 0.847 vs
0.829, junctions 2.513 vs 2.499.

**What it shows:**

1. **Fine-tuning forgets fast.** After only 640 steps the control already predicts a third as many new sites as AG1
   and calls ape-shared sites human gains (39 shared vs 3), about as much as the 10-epoch run does. Forgetting is not
   a late-training effect.
2. **Distillation prevents that drift.** The distillation run predicts about as many new sites as AG1, 75% of AG1's
   site × tissue predictions are among them (control 14%, full run 16%), and almost none are shared with apes (3).
3. **Its lower precision is mostly not new errors.** It has 692 site × tissue gains that Brawand calls absent in
   human, against AG1's 230 (289 sites vs 111), so its precision (human-specific / testable) is 13% against 34%.
   A follow-up analysis (`archaic_hominin_splicing/tables/12_predicted_site_changes_in_brawand_finetuned/comparison/distill_extra_sites/REPORT.md`)
   shows where they come from:
   - **157 rows** are rows AG1 also calls absent.
   - **336 rows are AG1 sites that AG1's lookup calls untestable.** The "absent in human" test is powered by the
     model's own predicted usage (expected reads = predicted hg38 usage × coverage). The fine-tune predicts higher
     usage at these sites (median 0.28 vs 0.04), so they become testable.
   - **199 rows (93 sites) are extra sites.** AG1 predicts a weaker gain at almost all of them (median Δp 0.35, p hg38
     0.38), mostly missing only the p hg38 ≥ 0.5 threshold. The distillation run's hg38 site probabilities are
     about 0.12 higher at its gains, with no change in the ancestral ones, so these gains cross the threshold. Only 4
     have no AG1 site.

   Precision therefore depends on each model's usage scale and is not a fair comparison between AG1 and a fine-tune;
   specificity does not use predicted usage. AG1 was run here with 524 kb windows, the fine-tunes and the teacher with
   131 kb, so part of the hg38 shift may be context length.
4. **Learning the new data:** usage and junction validation losses are only 1–2% worse than the control. The
   classification loss does not move from its starting value (0.0016) while the control's drops to 0.0006: the
   classification KL (0.005, about 3× the classification task loss) effectively freezes the classification head.
   Loss curves of both runs: `alphagenome_genomicsxai/scripts/plot_quick_distill_losses.py`.

**Caveats.** One seed, 16% of an epoch, 8% of the training windows; the human-specific counts are ~100 per model, so
differences of a few points in the shares are within noise (08.9's `precision.csv` has Wilson intervals). The large
effects (shared with apes: 3 vs 39; absent in human: 692 vs 230) are well outside it.

**Next checks:**

- ~~Where the extra "absent in human" sites come from~~: done (point 3 above).
- A quick pair with `distill_cls_weight` 0.1 (classification can learn; usage and junction distillation keep the
  trunk), and a second seed, for sasselab3 (`slurm/run_quick_train_eval.sh` with
  `configs/brawand_132kb_junctions_distill_cls01_quick{,_seed2}.yaml` and `configs/brawand_132kb_junctions_quick_seed2.yaml`).
- AG1 at 131 kb on the same substitutions (08.8-style run of the pretrained model), the matched baseline for the
  teacher the student was distilled towards.
- The full run with the chosen weights, evaluated at a fixed epoch on the task losses and on this benchmark.

## 10. Design choices and limitations

- **Teacher organism.** All primates are distilled towards the pretrained *human* predictions. Where a primate's
  true splicing differs from human, the task losses and the distillation pull in different directions; the
  weights set the balance. Species-specific differences that the Brawand data does not measure are pulled
  towards human.
- **Weights.** All 1.0, chosen so that the distillation terms are on the scale of the task losses (per-site
  normalisation for the classification KL; means for the others), not tuned. If the student cannot fit Brawand,
  lower them; if it still forgets, raise them.
- **Usage and junction distillation constrain only the trunk**, through frozen pretrained heads. The new usage
  and junction heads are free. This is deliberate: the pretrained tracks are not the new tissues, and only the
  shared representation should be preserved. It also means the usage distillation cannot keep the new usage
  heads' response to sequence differences; see Section 11.
- **Junction tissues are subsampled** (32 of 367 per batch), which makes the term noisy per batch but unbiased
  over training.
- **Model selection.** `best_model.pth` is chosen on a validation loss that includes distillation; for
  comparisons use a fixed epoch or the task losses.
- **Not done:** caching teacher predictions (equivalent without augmentation; Section 2), distilling the genomic
  tracks (the run trains no genomic-track heads), and a log-only mode (computing the distillation terms with weight
  0 to measure forgetting in a run without distillation).

## 11. Usage heads started from the pretrained usage tracks (2026-12-05)

**Why.** In the quick runs, distillation keeps the pretrained splice-site probabilities but not the way usage
predictions respond to sequence differences between orthologs (archaic_hominin_splicing deck
`ag_gains_distill_quick.md`, slide 9: 59% sign agreement with measured human − ape usage differences, against 67%
for the pretrained model). Raising `distill_usage_weight` to 100 held the trunk 10× closer to the teacher (usage
distillation term 0.0001 against 0.0011) and left this at 59%. So the trunk is not where it is lost. The new
per-species usage heads are: they start from random weights, no distillation term reaches them, and they learn
their response to sequence differences from Brawand alone. The classification and junction heads, in contrast,
start from the pretrained heads.

**What.** With `usage_head_init_tracks` in the config, each species' usage head is a
`StrandMergedSpliceUsageHead` (`extensions/finetuning/heads.py`) and starts from one pretrained usage track per
tissue:

- The pretrained head is stranded (each track has a + and a − output, rows `i` and `i + 367`). At a site only the
  site's strand is non-zero; the opposite-strand output predicts about 0.002. Brawand usage is unstranded, and
  no single linear output reproduces a track on both strands. Measured with the pretrained model on 40 human
  validation windows (1,260 annotated sites × 6 tissues), against the strand-matched track:

  | unstranded output started from | r | mean usage (track: 0.64) |
  |---|---|---|
  | the + row | 0.44 | 0.31 |
  | the − row | 0.48 | 0.34 |
  | the mean of both rows | 0.63 | 0.07 |
  | **+ and − outputs, merged** | **1.000** | **0.64** |

- So the head keeps a + and a − output per condition, copied from the track's two rows (weights and bias, per
  organism through `organism_embedding_init`), and merges them as p = 1 − (1 − u₊)(1 − u₋). It returns
  logit(p) as `logits`, so the usage loss and all inference code are unchanged.
- **Tracks:** for each Brawand tissue, the AlphaGenome track whose usage best follows measured Brawand usage
  across tissues within sites (archaic_hominin_splicing `tables/04_alphagenome_usage_tracks/selected_tracks.csv`,
  `scripts/04.7_benchmark_usage_tracks.py`, Supplementary Methods Fig. 4): Brain ← GTEx Brain_Cortex,
  Cerebellum ← GTEx Brain_Cerebellum, Heart ← GTEx Heart_Left_Ventricle, Kidney ← ENCODE kidney (polyA+),
  Liver ← GTEx Liver, Testis ← GTEx Testis. Rows are looked up by name in `usage_init_metadata` (default
  `junction_init_metadata`). Tissues without a track keep a random start.
- **Checkpoints:** `config.json` records `usage_head_stranded` and `usage_head_init_tracks`; `build_model`
  (`evaluate_splice.py`, used by archaic_hominin_splicing) and `load_model_for_inference` rebuild the stranded
  head from `usage_head_stranded`. Older checkpoints (no key) load as before.
- **Tests:** `tests/unit/test_usage_head_init.py` (row lookup, copying, merge, extreme logits, gradients). A
  3-step run on kaessmannserver trained, validated, saved, and reloaded with both loaders (identical outputs).

**Starting loss.** The started head is on the pretrained (GTEx) usage scale, not Brawand's: in the 3-step test the
first-step BCE was 1.04, against about 0.8 for a random start. Training adjusts the scale; whether it keeps the
response to sequence differences while doing so is what the quick runs test.

**Quick runs** (same subset, seed and settings as Section 9):

| config | run | pair with |
|---|---|---|
| `brawand_132kb_junctions_distill_usageinit_quick.yaml` | `lora_64_emb_tiss_obs_jx_distill_usageinit_brawand_132kb_quick` | distillation run (all weights 1) |
| `brawand_132kb_junctions_usageinit_quick.yaml` | `lora_64_emb_tiss_obs_jx_usageinit_brawand_132kb_quick` | control (no distillation) |

Evaluate with Step 12 (`slurm/run_quick_train_eval.sh`) and, for the question that motivated them, the paired
ortholog prediction (archaic_hominin_splicing Step 13 (c), 08.13 + 08.14).
