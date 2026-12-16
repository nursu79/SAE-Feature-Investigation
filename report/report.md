# SAE Feature Investigation in GPT-2 Small (`blocks.8.hook_resid_pre`)

**Model:** `gpt2-small` (frozen) | **SAE:** `gpt2-small-res-jb` (`blocks.8.hook_resid_pre`, frozen) | **Env:** Python 3.13.18, PyTorch 2.14.1+cu130, TransformerLens 3.9.0, SAELens 6.57.1 | **Compute:** `cpu` (1 thread, 2 vCPUs), peak RSS 3226.6 MB (`tracemalloc` 250.6 MB), runtime 208.4 s.

## 1. Hypotheses, Feature Selection & Development Diagnostics (Page 1)

| Feature (Opt.) | Latent ID | Pos / Contrast | Frozen `s` / `2s` | Competing Explanations & Test Family B Prediction |
| :--- | :---: | :---: | :---: | :--- |
| `negation_polarity` (Opt. 1) | `15008` | `last_token` (` No` - ` Yes`) | `4.893` / `9.785` | **H_A:** Latent 15008 encodes generalized claim negation / polarity inversion propagated to the answer position, independent of the literal word 'not'. **H_B:** Latent 15008 acts primarily as a surface lexical detector for explicit 'not'/'n't' constructions rather than abstract negation meaning. **Pred:** If Hypothesis A holds, Latent 15008 should remain active and causally shift logits on Test Family B ('never', 'no longer', 'failed to', 'without', 'refused to'), which contains zero 'not'/'n't' tokens. If Hypothesis B holds, Test Family B activations and ablation effects will drop sharply toward zero. |
| `past_vs_present` (Opt. 4) | `1786` | `last_token` (` was` - ` is`) | `7.390` / `14.780` | **H_A:** Latent 1786 encodes past-vs-present temporal framing at the subject noun immediately preceding 'was'/'is', generalizing across diverse time expressions. **H_B:** Latent 1786 acts primarily as a detector for explicit Dev temporal phrases ('Last year', 'Yesterday', 'Earlier', 'Back then') rather than general past framing. **Pred:** If Hypothesis A holds, Latent 1786 should generalize to Test Family B (historical dates/eras + irregular past verbs with zero Dev cues). If Hypothesis B holds, Test Family B activations and causal effects will collapse relative to Test Family A. |

### Development Examples (3 Strongly Active & 3 Weak/Zero Activation at `position = -1`)

| Feature | Bucket | Prompt ID | Family / Confound | Act | Full Prompt Text |
| :--- | :--- | :--- | :--- | :---: | :--- |
| Negation | Active | `neg_dev_01_pos` | `dev_explicit_not` | 2.876 | Statement: The museum is not open today. Question: Is the museum open today? Answer: |
| Negation | Active | `neg_dev_01_neg` | `dev_explicit_not` | 2.168 | Statement: The museum is open today. Question: Is the museum open today? Answer: |
| Negation | Active | `neg_dev_05_pos` | `dev_explicit_not` | 1.952 | Statement: The river water is not safe to drink. Question: Is the river water safe to drink? Answer: |
| Negation | Weak/0 | `neg_conf_cue_02` | `cue_without_meaning` | 0.000 | Report: It is not impossible to finish the puzzle today. Question: Is it possible to finish the puzzle today? Answer: |
| Negation | Weak/0 | `neg_dev_09_neg` | `dev_explicit_not` | 0.430 | Statement: The streetlamp is working properly. Question: Is the streetlamp working properly? Answer: |
| Negation | Weak/0 | `neg_conf_cue_03` | `cue_without_meaning` | 0.565 | Report: Not a single student missed the field trip; everyone attended. Question: Did every student attend the field trip? Answer: |
| Tense | Active | `tense_dev_01_pos` | `dev_tense_cues` | 4.722 | Last year, the downtown museum |
| Tense | Active | `tense_conf_sem_04` | `semantic_no_cue` | 4.484 | Once, the old wooden watchtower |
| Tense | Active | `tense_dev_01_neg` | `dev_tense_cues` | 4.434 | This year, the downtown museum |
| Tense | Weak/0 | `tense_dev_02_neg` | `dev_tense_cues` | 0.000 | Today, the traffic on Main Street |
| Tense | Weak/0 | `tense_dev_03_pos` | `dev_tense_cues` | 0.000 | Earlier, the water inside the fountain |
| Tense | Weak/0 | `tense_dev_03_neg` | `dev_tense_cues` | 0.000 | Right now, the water inside the fountain |

### Development Confound Screening

| Feature (Latent) | Dev Pos Mean | Dev Neg Mean | Semantic-No-Cue | Cue-No-Meaning | Selectivity | Zero-Act Pos Dev |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| `negation_polarity` (`15008`) | 1.631 (100%) | 1.225 (100%) | 1.064 (100%) | 0.603 (75%) | +0.461 | 0/14 |
| `past_vs_present` (`1786`) | 1.971 (80%) | 1.298 (50%) | 1.310 (50%) | 0.512 (50%) | +0.798 | 4/14 |

---
## 2. Dataset Protocol, Freeze Firewall & Causal Intervention Method (Page 2)

**Dataset & Disjointness:** Each feature uses **58 unique prompts** (max length 27 tokens for negation, 18 for tense; all <=64 tokens; zero cross-split duplicates): **10 Dev pairs** (20), **8 Dev Confound prompts** (4 semantic-no-cue, 4 cue-without-meaning; programmatically disjoint from Test B), **5 Test Family A pairs** (10), **5 Test Family B pairs** (10, zero reserved Dev cues), and **10 shared Unrelated prompts**. Single-token targets (`" No"` ID 1400 vs `" Yes"` ID 3363; `" was"` ID 373 vs `" is"` ID 318) follow an identical trailing token at `position = -1` across matched pairs.

**Freeze Firewall & Error-Preserving Hooks:** Discovery and steering selection ran strictly on `split == "dev"` and were locked in `config/frozen_config.json` (SHA-256 `dcb687395845060d...`) prior to test runs. At `blocks.8.hook_resid_pre` (`p = -1`), interventions modify original `h` to preserve reconstruction error $e = h - \hat{h}$: (1) `no_change`: $h'=h$ (observed max $|\Delta\text{logits}| = 0.0 < 10^{-5}$ across 60 runs); (2) `ablation`: $h'=h-f_j(h)d_j$; (3) `steering`: $h'=h+s d_j$ and $h'=h+2s d_j$; (4) **Matched Random Controls** (`seeds 0,1,2`): $h'=h+\rho r/\|r\|_2$ (max $|\rho_{\text{real}}-\rho_{\text{rand}}|=0.0$; skipped when $f_j(h)=0$). Effects use intact-pair percentile bootstrap ($B=5000$, seed `42`), and unrelated damage reports top-1 flips and forward $\text{KL}(P_{\text{base}}\|P_c)$ over all $n=10$ prompts.

![SAE Latent Activations Across Splits](../outputs/figures/fig1_activations.png)

---
## 3. Quantitative Held-Out & Unrelated Results (Page 3)

Full row-level measurements (**809 rows**) are auto-exported to `outputs/combined_results.csv` and `.json`.

### Held-Out Baseline Preferences & Pair Separations

| Feature | Family | Pos Base Diff (% OK) | Neg Base Diff (% OK) | Pair `pos>neg` (Act) | Pos Act (% Act) | Neg Act (% Act) |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: |
| `negation_polarity` | `test_A_explicit_not` | +0.056 (80%) | -0.096 (60%) | 4/5 | 0.615 (80%) | 0.351 (60%) |
| `negation_polarity` | `test_B_lexical_never` | +0.421 (80%) | +0.220 (40%) | 5/5 | 1.841 (100%) | 1.391 (100%) |
| `past_vs_present` | `test_A_tense_cues` | +3.568 (100%) | -1.440 (100%) | 2/5 | 0.955 (80%) | 0.908 (40%) |
| `past_vs_present` | `test_B_historical_irregular` | +4.401 (100%) | -4.128 (100%) | 5/5 | 2.560 (100%) | 0.638 (40%) |

### Intervention-Minus-Baseline Effects (Mean [95% Intact-Pair Bootstrap CI])

| Feature | Family | Cond | Pos `delta_score` (Real) | Pos `Real - Rand` | Neg `delta_score` (Real) | Neg `Real - Rand` |
| :--- | :--- | :--- | :---: | :---: | :---: | :---: |
| `negation_polarity` | `test_A_explicit_not` | `ablation` | -0.019 [-0.035, -0.005] | -0.018 [-0.033, -0.005] | -0.011 [-0.027, -0.000] | -0.011 [-0.026, -0.000] |
| `negation_polarity` | `test_A_explicit_not` | `steer_s` | +0.164 [+0.148, +0.177] | +0.171 [+0.154, +0.186] | +0.176 [+0.157, +0.196] | +0.178 [+0.158, +0.200] |
| `negation_polarity` | `test_A_explicit_not` | `steer_2s` | +0.328 [+0.299, +0.354] | +0.340 [+0.306, +0.370] | +0.352 [+0.315, +0.392] | +0.355 [+0.315, +0.396] |
| `negation_polarity` | `test_B_lexical_never` | `ablation` | -0.052 [-0.063, -0.044] | -0.050 [-0.059, -0.041] | -0.046 [-0.060, -0.032] | -0.044 [-0.058, -0.029] |
| `negation_polarity` | `test_B_lexical_never` | `steer_s` | +0.144 [+0.124, +0.164] | +0.151 [+0.129, +0.174] | +0.162 [+0.139, +0.184] | +0.170 [+0.147, +0.192] |
| `negation_polarity` | `test_B_lexical_never` | `steer_2s` | +0.291 [+0.252, +0.330] | +0.305 [+0.263, +0.349] | +0.323 [+0.279, +0.368] | +0.339 [+0.296, +0.384] |
| `past_vs_present` | `test_A_tense_cues` | `ablation` | -0.057 [-0.132, -0.005] | -0.057 [-0.128, -0.005] | -0.044 [-0.104, +0.000] | -0.043 [-0.101, +0.000] |
| `past_vs_present` | `test_A_tense_cues` | `steer_s` | +0.346 [+0.298, +0.374] | +0.352 [+0.295, +0.393] | +0.276 [+0.172, +0.380] | +0.300 [+0.202, +0.393] |
| `past_vs_present` | `test_A_tense_cues` | `steer_2s` | +0.610 [+0.524, +0.657] | +0.647 [+0.542, +0.718] | +0.607 [+0.420, +0.794] | +0.646 [+0.456, +0.822] |
| `past_vs_present` | `test_B_historical_irregular` | `ablation` | -0.081 [-0.126, -0.038] | -0.075 [-0.112, -0.039] | -0.009 [-0.025, +0.000] | -0.004 [-0.013, +0.000] |
| `past_vs_present` | `test_B_historical_irregular` | `steer_s` | +0.198 [+0.145, +0.275] | +0.200 [+0.158, +0.270] | +0.103 [+0.058, +0.152] | +0.138 [+0.083, +0.197] |
| `past_vs_present` | `test_B_historical_irregular` | `steer_2s` | +0.346 [+0.247, +0.480] | +0.369 [+0.298, +0.490] | +0.285 [+0.167, +0.411] | +0.341 [+0.205, +0.481] |

### Unrelated-Prompt Collateral Damage (`n = 10` Full Denominator)

| Feature (Latent) | Cond | Real KL Mean (Max) | Rand KL Mean (Max) | Real Top-1 Flip | Rand Top-1 Flip |
| :--- | :--- | :---: | :---: | :---: | :---: |
| `negation_polarity` (`15008`) | `ablation` | 0.000010 (0.00010) | 0.000001 (0.00001) | 0.0% (0/10) | 0.0% |
| `negation_polarity` (`15008`) | `steer_s` | 0.003742 (0.01354) | 0.001462 (0.00228) | 10.0% (1/10) | 3.3% |
| `negation_polarity` (`15008`) | `steer_2s` | 0.014794 (0.05225) | 0.005898 (0.00936) | 20.0% (2/10) | 6.7% |
| `past_vs_present` (`1786`) | `ablation` | 0.000000 (0.00000) | 0.000000 (0.00000) | 0.0% (0/10) | 0.0% |
| `past_vs_present` (`1786`) | `steer_s` | 0.003591 (0.00937) | 0.003349 (0.00527) | 0.0% (0/10) | 3.3% |
| `past_vs_present` (`1786`) | `steer_2s` | 0.014658 (0.03704) | 0.013595 (0.02194) | 10.0% (1/10) | 10.0% |

![Negation Interventions](../outputs/figures/fig2_interventions_negation.png)
![Tense Interventions](../outputs/figures/fig3_interventions_tense.png)
![Unrelated KL & Flips](../outputs/figures/fig4_unrelated_kl.png)

---
## 4. Counterexamples, Scientific Interpretation & Limitations (Page 4)

### `negation_polarity` (Latent `15008`)
- **Association:** Generalizes beyond Dev phrasing (Test B pos 1.841 vs Test A 0.615, 3.00x; 9/10 pairs pos>neg; Unrelated 0.042, 1/10 active), yet fires on negative prompts too (Test A 0.351, Test B 1.391), indicating context-modulated rather than pure binary detection.
- **Steerability:** Clear direction-specific steering: 2s shifts neg by +0.347 [+0.317, +0.379] (pos +0.322 [+0.292, +0.351]) beyond random controls, flipping 4/10 neg prompts; unrelated KL 0.0148 (20% flips vs rand 0.0059, 6.7%).
- **Normal Causal Use (Ablation):** Statistically nonzero but functionally small: ablation lowers pos by -0.034 [-0.047, -0.021] (neg -0.028; differential polarity -0.0076, 4.3% diff / 20.35% pos of +0.18-logit baseline separation), causing 0/20 top-1 flips.
- **Baseline Failures & Counterexamples:** 7/20 held-out baseline sign errors; 1/10 inactive positive. Inactive positive (`neg_testA_02_pos`, act=0.000, base_diff=+0.202): `Statement: The lease agreement is not valid next quarter. Question: Is the lease agreement valid next quarter? Answer:` | High-activation negative (`neg_testB_01_neg`, act=1.853, base_diff=+0.436): `Statement: The alpine tram always operates in fog. Question: Does the alpine tram operate in fog? Answer:`

### `past_vs_present` (Latent `1786`)
- **Association:** Generalizes beyond Dev phrasing (Test B pos 2.560 vs Test A 0.955, 2.68x; 7/10 pairs pos>neg; Unrelated 0.000, 0/10 active), yet fires on negative prompts too (Test A 0.908, Test B 0.638), indicating context-modulated rather than pure binary detection.
- **Steerability:** Clear direction-specific steering: 2s shifts neg by +0.493 [+0.341, +0.653] (pos +0.508 [+0.397, +0.619]) beyond random controls, flipping 2/10 neg prompts; unrelated KL 0.0147 (10% flips vs rand 0.0136, 10.0%).
- **Normal Causal Use (Ablation):** Statistically nonzero but functionally small: ablation lowers pos by -0.066 [-0.104, -0.031] (neg -0.026; differential polarity -0.0426, 0.6% diff / 1.02% pos of +6.77-logit baseline separation), causing 0/20 top-1 flips.
- **Baseline Failures & Counterexamples:** 0/20 held-out baseline sign errors; 1/10 inactive positive. Inactive positive (`tense_testA_05_pos`, act=0.000, base_diff=+4.638): `Back then, the copper foundry by the canal` | High-activation negative (`tense_testA_04_neg`, act=3.217, base_diff=-0.027): `This month, the botanical conservatory`

### Conclusions & Scientific Limitations
- **Separating association, steerability, and normal use:** Both latents show clear direction-specific steerability and Test B generalization, yet tiny marginal ablation effects (~1.0%–4.3% of baseline separation, 0/40 ablation top-1 flips), showing steerability does not imply single-latent necessity.
- **Inactive and small/null effects do not prove concept absence:** Zero activation (1/10 held-out positives each) or small ablation at one latent only characterizes `blocks.8.hook_resid_pre` (`-1`); computation may span other layers, sibling latents, attention heads, or preserved reconstruction error $h - \hat{h}$.
- **Sample size & model scope:** With $N=5$ pairs per held-out family, CIs remain wide and sensitive to specific lexical items; GPT-2 Small (124M) exhibits baseline errors on zero-shot Q&A negation (`7/20`).

---
## References (Page 5 — Additional)

1. Elhage, N., Hume, T., Olsson, C., et al. (2022). *Toy Models of Superposition*. Transformer Circuits Thread.
2. Cunningham, H., Ewart, A., Riggs, L., Huben, R., & Sharkey, L. (2023). *Sparse Autoencoders Find Highly Interpretable Features in Language Models*. arXiv:2309.08600.
3. Templeton, A., Conerly, T., Marcus, J., et al. (2024). *Scaling Monosemanticity: Extracting Interpretable Features from Claude 3 Sonnet*. Transformer Circuits Thread.
4. Gao, L., la Tour, T. D., Tillman, H., et al. (2024). *Scaling and Evaluating Sparse Autoencoders*. arXiv:2406.04093.
5. Nanda, N., & Bloom, J. (2022). *TransformerLens* (v3.9.0); Bloom, J. (2024). *SAELens* (v6.57.1, `gpt2-small-res-jb`).
