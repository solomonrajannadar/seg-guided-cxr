# Revision 4 (fourth review round)

No new experiment was run in this round. The two files here replace those in `results/revision3` with one added column each:

- `external_comparisons_one_family.csv` (20 external AUC comparisons, Tables 26 and 28)
- `faithfulness_tests_v3.csv` (28 faithfulness comparisons, Table 17)

Added columns: `t_p_holm`, the per-seed t-test p-value Holm-adjusted within the same family, and `sig_both`, true when both the Holm-corrected bootstrap p and the Holm-adjusted t-test p are below 0.05 ("confirmed" in the paper). The bootstrap p-value has a resolution floor of 1/5,000; Holm values on that floor are printed as "≤" in the paper.

Per-image COVIDGR predictions of all 92 models are in `results/external_covidgr`.

Round 5: `r2_comparisons_t.csv` (internal control, ConvNeXt-T, guidance, paediatric and fixed-b comparisons) with the added column `t_p_holm`, the per-seed t-test Holm-adjusted within each family (Tables 10 and 22 of the paper).
