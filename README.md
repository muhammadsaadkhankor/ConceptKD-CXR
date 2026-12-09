# ConceptKD-CXR

Concept-guided knowledge distillation for multi-label chest X-ray classification on CheXpert.

**Project status: experimental phase complete and frozen.** The 5,000- and 10,000-image experiment matrices, expert-validation evaluation, statistical comparisons, visualizations, audit, and final publication artifacts are complete. No 20,000-image expansion or additional architecture is currently planned.

## Final research findings

1. **Knowledge distillation consistently improves disease classification.**
2. **Image-level concept supervision does not demonstrate a consistent improvement over KD.**
3. **Spatial concept-map supervision substantially improves alignment with BioViL-T visual concept maps.**
4. **Spatial supervision is directionally promising clinically, but the improvement is not yet statistically consistent across seeds.**

At 10k, mean expert-validation macro AUROC was:

| Method | Mean AUROC | Mean AUPRC |
|---|---:|---:|
| Supervised B1 | 0.8272 | 0.6477 |
| KD B2 | **0.8673** | **0.7069** |
| Concept B3 | 0.8246 | 0.6580 |
| KD+Concept Ours | 0.8477 | 0.6622 |
| KD+Concept+Map Ours+map | 0.8627 | 0.6958 |
| Teacher | **0.8850** | **0.7277** |

The decisive 10k Ours-minus-B2 effect was negative in both seeds: −0.0194 and −0.0198 macro AUROC. Ours+map increased mean spatial Pearson agreement with BioViL-T maps to approximately 0.776 versus 0.254 for Ours.

## Architecture and experiments

- Teacher: frozen chest-xray-bench ConvNeXt-Tiny, cached logits.
- Student: EfficientNet-B0 (`efficientnet_b0.ra_in1k`), approximately 4.01M inference-path parameters.
- Concepts: frozen BioViL-T, 10 fixed visual concepts, cached scores/raw similarities/spatial maps/validity masks.
- Diseases: Atelectasis, Cardiomegaly, Consolidation, Edema, Pleural Effusion.
- Modes: B1 supervised, B2 KD, B3 concept, Ours KD+concept, Ours+map spatial concept supervision, C1 shuffled-concept negative control.
- Seeds: 42 and 43; patient split seed fixed to 42.
- Final validation: 202 fully observed frontal expert-labeled CheXpert validation images from 200 patients.
- Statistics: aligned patient-cluster bootstrap, 2,000 iterations, seed 123.

## Most important artifacts

```text
COMPLETE_PROJECT_REPORT.md                     complete A-to-Z project report
results/final_project/FINAL_PROJECT_REPORT.md   concise paper-oriented report
results/final_project/figure*.png/.pdf          publication-quality figures
results/final_project/table*.csv/.md            publication tables
results/final_audit/AUDIT_REPORT.md             final engineering audit
results/train5000_final/FINAL_REPORT.md         detailed 5k report
results/train10000_final/FINAL_REPORT.md        detailed 10k report
REPRODUCIBILITY.md                              exact commands and artifact lineage
```

## Layout

```text
common.py                         paths, labels, preprocessing, patient split
teachers.py                       teacher registry and cache CLI
concepts.py                       BioViL-T concept extraction/cache/subset CLI
concept_vocab.json                frozen 10-concept vocabulary
students.py                       timm student definitions
train.py                          training/evaluation entry point
evaluate_expert.py                reproducible expert-validation statistics
run_train5000_matrix.py           controlled 5k matrix launcher
run_train10000_matrix.py          controlled 10k matrix launcher
finalize_train5000_report.py      5k aggregation/report
finalize_train10000_report.py     10k aggregation/report
generate_concept_visuals.py       best-checkpoint concept-CAM visualization
audit_final_project.py            final read-only audit
make_final_publication.py         publication figures/tables/final report
make_train10000.py                reproducible nested 10k subset construction
configs/default.yaml              default hyperparameters
cache/                            teacher/concept caches
runs/                             experiment checkpoints/configs/metrics
results/                          evaluation, reports, figures, audit artifacts
```

## Quick reproduction entry points

Full details and exact commands are in [REPRODUCIBILITY.md](REPRODUCIBILITY.md).

```bash
# Final audit and publication artifacts; no training is rerun
python audit_final_project.py
python make_final_publication.py

# Reaggregate existing evaluation outputs
python finalize_train5000_report.py \
  --eval-dir results/expert_valid_train5000_best \
  --out-dir results/train5000_final

python finalize_train10000_report.py \
  --eval-dir results/expert_valid_train10000_best \
  --out-dir results/train10000_final \
  --train5000-dir results/train5000_final
```

## Interpretation warnings

- BioViL-T concept scores/maps are pseudo-labels, not expert concept annotations.
- High concept AUROC or spatial Pearson means agreement with BioViL-T, not independent clinical correctness.
- Clinical conclusions should use only the expert-validation disease AUROC/AUPRC and paired bootstrap analyses.
- Some concept CAMs show broad or boundary-shaped activation patterns; treat them as interpretability evidence with caution.

## Artifact preservation policy

The final experimental record intentionally preserves completed and historical partial artifacts. Do not overwrite or delete `runs/`, `cache/`, or `results/` when reproducing reports. Matrix launchers skip complete runs and refuse to reuse incomplete run directories unless they are moved aside.
