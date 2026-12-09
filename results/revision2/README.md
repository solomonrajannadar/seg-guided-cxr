# Revision 2 aggregate results

Aggregate tables behind the second-round revision of the manuscript. All files are summaries
(per run, per configuration or per comparison); no per-image COVIDGR-1.0 data are included,
because that dataset states no licence.

- `internal/`: pooled guided-minus-unguided tests (two-level bootstrap over images and seeds),
  faithfulness tests (blur baseline), training-history summary, lung-energy references,
  paediatric exclusion, source composition, and the summaries/comparisons of the control,
  no-paediatric, fixed-b, ConvNeXt-T and schedule runs (`r2_summary.csv`, `r2_comparisons.csv`).
- `external/`: COVIDGR-1.0 AUC by configuration and paired comparisons (two-level bootstrap,
  Holm within family, per-seed t-test), operating points, severity-grade sensitivities with
  seed-ensemble Clopper-Pearson intervals, and the RAD-DINO linear probe.
- `explanations/`: border energy and Integrated Gradients (`explain_extra.csv`), mean-value
  baseline faithfulness, mask-channel perturbation check, CPU mask post-processing timing.
- `patient_audit/`: BIMCV subject and NIH ChestX-ray14 patient overlap between splits,
  accuracy on seen- versus unseen-patient test images, validation/test image-statistic SMDs,
  and the patient-disjoint retraining comparisons.

Scripts: `revision/scripts/analysis.py`, `analysis_r2.py`, `analysis_r3.py`, `pertest.py`
(they read the run folders produced by `run_pipeline.py`; edit the paths at the top).
The patient audit is `tools/patient_audit.py`. The lists of COVID-QU-Ex image IDs used for
retraining are in `data/`: `paediatric_ids.txt` (5,169 images matched to the Kermany paediatric
collection) and `patient_overlap_train_ids.txt` (4,332 training images of NIH patients who also
have validation or test images).
