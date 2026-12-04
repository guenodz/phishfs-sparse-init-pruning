# Exploratory and development studies: disclosure (spec section 7)

This disclosure is required by the pre-registered design (spec §7); the paper must carry it in
substance.

1. **Exploratory study used to form the hypotheses.** The hypotheses H1 (the enhancement
   E2'+E3' selects significantly fewer features) and H2 (it is not significantly worse on
   XGBoost test MCC) were formed after an exploratory study with **one run per method** on the
   same six main datasets (`results_main1`). That study is not used in the confirmatory
   analysis; it is committed as evidence before the confirmatory run (tag
   confirmatory-start).

2. **Fresh seeds.** The confirmatory runs use run indices **101-110** (`run_offset: 100`),
   never used before, so every seed (split, evaluator, optimizer, classifier) is new; earlier
   studies used runs 1-10 (development) and run 1 (exploratory).

3. **How rho = 0.25, s = 0.10 was chosen (full disclosure).**
   - The phase-2 pre-registered selection (10 runs on three development datasets with a
     mechanical rule) was started and then stopped by the user after **158 of 900** runs. No
     selection was made from it. Its partial results are committed as `results_dev`.
   - The setting was then chosen with a simpler rule on a **one-run** development study
     (`results_dev1`: Spambase and Ionosphere only; Musk incomplete). The rule picked the
     setting with the most configurations within 0.005 MCC of the best baseline, then the
     fewest features.
   - That choice was made **after** the one-run main-dataset study (`results_main1`) had
     produced results for all four (rho, s) settings. The setting was therefore **not** chosen
     blind to the main data, and the paper must not claim that it was.
   - `results_dev` (partial, 158 runs) and `results_dev1` are committed as evidence before the
     confirmatory run (tag confirmatory-start), as they are, with a
     README stating that they are partial and why. They were not finished, because finishing
     them now would not undo the fact that the main data had already been seen.

4. **Known limitation: over-pruning on Vrbančič-2020.** In the exploratory study the
   enhancement over-pruned on Vrbančič-2020 (fewer features at a cost in MCC). This is reported
   as a known limitation whether or not it recurs in the confirmatory runs.

5. **Outcome reporting.** The confirmatory claim (`tables/confirmatory_success.json`) is
   reported as pre-registered, whatever the outcome; if it fails, the paper says so and reports
   for which optimizers and datasets it held.
