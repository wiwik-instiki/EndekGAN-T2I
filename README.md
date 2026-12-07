# Seam-Aware Text-to-Image GAN for Balinese Endek Motifs: Boundary Continuity and Fidelity Trade-Offs

EndekGAN-T2I investigates structured text-conditioned image synthesis for Balinese Endek textile motifs under limited training data. The study evaluates how a four-pixel opposing-border regularizer affects boundary continuity, distributional fidelity, and perceptual variability.

**Main finding:** learned seam regularization reduces measured edge discrepancy, but can worsen fidelity and diversity. A fixed edge-blending control achieves zero edge gap by construction and lower FID and full-feature KID than the corresponding learned seam variants. The contribution is a controlled empirical analysis of this trade-off and the limitations of pixel-based seam metrics, not a claim of universal generative superiority.

## Dataset and experimental design

The curated collection contains 370 unique RGB images after removing two exact MD5 duplicates from 372 source images. A fixed stratified split (seed 3407) is shared by all seven configurations.

| Motif class | Unique | Train | Val. | Test |
| --- | --- | --- | --- | --- |
| Flora | 147 | 118 | 14 | 15 |
| Fauna | 53 | 42 | 6 | 5 |
| Decorative | 112 | 90 | 11 | 11 |
| Geometric | 58 | 46 | 6 | 6 |
| Total | 370 | 296 | 37 | 37 |

Images are resized to 256 × 256. Training uses weighted sampling, random horizontal flipping, mild color jitter, and normalization to [-1, 1]; validation and test images receive no random augmentation. Text conditioning uses structured metadata-derived Indonesian descriptions, not independently validated arbitrary prompts.

A near-identical training/validation pair was identified by cross-split screening (SSIM 0.9266). Reassessment on a 36-image validation subset using 101 retained checkpoint files preserved all 21 selected epochs. This is a post hoc sensitivity analysis, not an independent new test.

## Research questions

- **RQ1:** How do category, lexical-hash, and frozen multilingual Transformer conditioning compare within the shared class-conditioned backbone?
- **RQ2:** How does four-pixel seam regularization affect boundary discrepancy, fidelity and variability, including comparison with fixed edge blending?
- **RQ3:** How do the seam-regularized variants compare with an independently adapted DF-GAN–MiniLM on the same held-out split?

## Model and training protocol

Six internal configurations share the conditional GAN backbone; the adapted DF-GAN–MiniLM is an independently trained external comparator. Each configuration is evaluated across seeds 42, 123, and 2025, for **21 completed model–seed runs**.

For Transformer conditioning, frozen multilingual MiniLM produces 384-dimensional text features. Separate generator and discriminator class embeddings are 64-dimensional, replaced by zero vectors in no-class ablations. Independent condition projectors map 448 → 256 → 256 dimensions. The generator transforms 128-dimensional Gaussian noise and its condition into 256 × 256 RGB output. The discriminator uses spectral normalization, projection conditioning, and feature matching. The matched seam-aware configuration changes the generator objective, not the backbone.

Generator loss: adversarial loss + 5 × feature-matching loss + λ × opposing-border L1 loss, where λ = 0 for the matched control and λ = 0.5 for the seam-regularized variant. The penalty compares four-pixel strips on opposing edges without reversal.

## Quantitative results

Three-seed means ± sample standard deviations. FID and KID are exploratory class-macro estimates because only 37 real test images are available.

| Method | FID ↓ | KID ↓ | Seam gap ↓ |
| --- | --- | --- | --- |
| Category GAN | 304.05 ± 18.07 | 0.2217 ± 0.0211 | 0.0861 ± 0.0072 |
| Hash-Text | 284.33 ± 14.06 | 0.1853 ± 0.0242 | 0.0812 ± 0.0136 |
| Transformer | 346.76 ± 13.64 | 0.2982 ± 0.0251 | 0.0791 ± 0.0120 |
| Transformer (no class) | 276.19 ± 20.06 | 0.1610 ± 0.0330 | 0.0817 ± 0.0102 |
| Seam-aware (with class) | 360.34 ± 17.03 | 0.3363 ± 0.0582 | 0.0477 ± 0.0058 |
| Seam-aware (no class) | 336.83 ± 16.30 | 0.2617 ± 0.0639 | 0.0445 ± 0.0059 |
| DF-GAN–MiniLM (adapted) | 278.77 ± 7.05 | 0.1699 ± 0.0056 | 0.1318 ± 0.0366 |

### Matched effect of seam regularization

| Class path | Seam gap ↓ | Reduction | ΔFID (↑ worse) |
| --- | --- | --- | --- |
| With class | 0.07910→0.04766 | 39.7% | +13.58 |
| No class | 0.08171→0.04447 | 45.6% | +60.64 |

The learned penalty lowers raw edge discrepancy by 39.7% with class embedding (from rounded means) and 45.6% without it. Mean distributional fidelity deteriorates in both matched comparisons.

### Normalized seam gap and image variation

| Configuration | Norm. gap | Contrast | Variance |
| --- | --- | --- | --- |
| Category | 2.543 | 0.09474 | 0.01047 |
| Hash-Text | 2.637 | 0.09359 | 0.00987 |
| Transformer | 2.317 | 0.08665 | 0.00839 |
| Transformer (NC) | 2.661 | 0.09048 | 0.00943 |
| Seam-aware | 1.341 | 0.08258 | 0.00769 |
| Seam-aware (NC) | 1.530 | 0.07911 | 0.00696 |
| DF-GAN–MiniLM | 4.687 | 0.11366 | 0.01383 |
| Real test | 3.655 | 0.13785 | 0.02138 |

### Reference-bootstrap KID and feature precision/recall

| Configuration | KID (95% interval) | Precision | Recall |
| --- | --- | --- | --- |
| Category | 0.2213 (0.1992–0.2540) | 0.2083 | 0.0000 |
| Hash-Text | 0.1849 (0.1637–0.2152) | 0.1478 | 0.0000 |
| Transformer | 0.2977 (0.2761–0.3286) | 0.0729 | 0.0000 |
| Transformer (NC) | 0.1602 (0.1399–0.1889) | 0.2129 | 0.0000 |
| Seam-aware | 0.3359 (0.3125–0.3694) | 0.0013 | 0.0000 |
| Seam-aware (NC) | 0.2617 (0.2401–0.2920) | 0.0065 | 0.0000 |
| DF-GAN–MiniLM | 0.1697 (0.1489–0.2013) | 0.2207 | 0.0000 |

The intervals describe reference-sampling uncertainty conditional on fixed generated outputs, not uncertainty across newly trained models. Pooled feature recall is zero for all configurations under this small-reference protocol.

### Fixed edge-blending control

| Configuration | FID ↓ | Full KID ↓ | Norm. gap ↓ |
| --- | --- | --- | --- |
| Control | 346.76 | 0.2977 | 2.317 |
| Learned seam | 360.34 | 0.3359 | 1.341 |
| Edge blend | 341.40 | 0.2917 | 0.000 |
| Control (NC) | 276.19 | 0.1602 | 2.661 |
| Learned seam (NC) | 336.83 | 0.2617 | 1.530 |
| Edge blend (NC) | 274.82 | 0.1573 | 0.000 |

The six post-processing evaluations use 3,072 existing outputs. Zero edge gap is guaranteed by construction; neither low seam gap nor improved FID/KID establishes perceptually seamless or culturally valid motifs.

## Figures

### Figure 1. Dataset samples

![Figure 1: Dataset samples](paper_figures/figure_01_endek_dataset_samples.png)

Representative RGB Balinese Endek motif samples from the four categories: (a) flora, (b) fauna, (c) decorative, and (d) geometric. All panels show real dataset images rather than generated outputs.

### Figure 2. Research framework

![Figure 2: Research framework](paper_figures/figure_02_research_framework.png)

Executed research framework, including the 21 trained model–seed runs, validation-only sensitivity analysis using 36 images and 101 retained checkpoint files, and six supplementary fixed edge-blend evaluations. Literature-only methods are not experimental baselines. Programmatic schematic prepared using code developed with OpenAI ChatGPT (GPT-6.2) assistance.

### Figure 3. Matched control and seam-regularized architecture

![Figure 3: Matched control and seam-regularized architecture](paper_figures/figure_03_proposed_seam_aware_architecture.png)

Matched Transformer-conditioned GAN control (a) and seam-regularized configuration (b). Both use independent generator and discriminator condition projectors and the same backbone. The amber branch identifies the tested four-pixel opposing-strip penalty added only to the generator objective (seam coefficient 0.5 versus 0). Class-disabled variants replace class embeddings with zero vectors. Programmatic schematic prepared using code developed with OpenAI ChatGPT (GPT-6.2) assistance.

### Figure 4. Exploratory class-macro FID

![Figure 4: Exploratory class-macro FID](paper_figures/figure_04_fid_comparison.png)

Exploratory class-macro FID across three seeds (mean ± sample SD; lower is better). Hatched bars denote the two seam-aware variants.

### Figure 5. Exploratory class-macro KID

![Figure 5: Exploratory class-macro KID](paper_figures/figure_05_kid_comparison.png)

Exploratory class-macro KID across three seeds (mean ± sample SD; lower is better).

### Figure 6. FID–seam-gap trade-off

![Figure 6: FID–seam-gap trade-off](paper_figures/figure_06_fid_seam_tradeoff.png)

Empirical FID–seam-gap trade-off. Each point represents one method averaged across three seeds; both axes favor smaller values.

### Figure 7. Within-prompt perceptual variability (LPIPS)

![Figure 7: Within-prompt perceptual variability (LPIPS)](paper_figures/figure_07_lpips_variability.png)

Within-prompt class-macro LPIPS for six internal configurations and the adapted DF-GAN–MiniLM comparator (three-seed mean ± sample SD; 120 pairs per seed). Higher values indicate greater perceptual variability, not necessarily fidelity or semantic accuracy. NC denotes no class embedding.

### Figure 8. Internal conditioning comparison

![Figure 8: Internal conditioning comparison](paper_figures/figure_08_conditioning_image_comparison.png)

Representative source-matched Endek images comparing real test patterns, category conditioning, Hash-Text, and Transformer; seed 42.

### Figure 9. Seam-aware and external comparison

![Figure 9: Seam-aware and external comparison](paper_figures/figure_09_proposed_vs_baselines_images.png)

Actual Endek test images and generated counterparts under standard Transformer, seam-regularized Transformer and adapted DF-GAN–MiniLM (seed 42). The DF-GAN latent noise is independent.

### Figure 10. Repeated-tile inspection

![Figure 10: Repeated-tile inspection](paper_figures/figure_10_repeated_tile_visualization.png)

Repeated-tile inspection of archived seam-regularized and control output configurations, seed 42; four repetitions reveal tile junctions.

## Reproducibility

[Master experiment notebook](research_reproducibility_2026/00_MASTER_ENDekGAN_EXPERIMENT_PIPELINE.ipynb) — default execution reanalyses archived evidence rather than retraining.

| Component | Entry point |
|---|---|
| Dataset and prompt audit | [Dataset notebook](research_reproducibility_2026/notebooks/01_dataset_and_prompt_audit.ipynb) |
| Internal conditioning and seam ablations | [Internal experiments](research_reproducibility_2026/notebooks/02_internal_conditioning_seam_ablation.ipynb) |
| Adapted external comparator | [DF-GAN–MiniLM notebook](research_reproducibility_2026/notebooks/03_external_dfgan_minilm.ipynb) |
| Image-level evaluation | [Evaluation script](research_reproducibility_2026/scripts/evaluate_existing_outputs.py) |
| Numerical analysis | [Reanalysis script](research_reproducibility_2026/scripts/reanalyze_evidence.py) |
| Quantitative plots | [Plotting script](research_reproducibility_2026/scripts/replot_paper_quant_figures.py) |
| Supplementary analyses | [Diagnostic results](research_reproducibility_2026/revision_diagnostics_20261206/README.md) |
| Numerical evidence | [Results directory](research_reproducibility_2026/results/) |

The completed evidence comprises 10,752 generated images (512 per run), 2,000 stratified reference bootstrap replicates, six fixed edge-blend evaluations, and a 360-pair external LPIPS evaluation. Within-prompt LPIPS for the adapted comparator is 0.45362 ± 0.04856 (mean ± sample SD across three seeds). All ten figure assets match the corresponding research manuscript figures byte-for-byte.

The full raw corpus and model checkpoints are access-controlled. Reproduction of training requires authorized source data and model assets. See [execution modes](research_reproducibility_2026/docs/EXECUTION_MODES.md) and [data rights](research_reproducibility_2026/docs/DATA_RIGHTS.md).

## Limitations and future work

The small and imbalanced real reference population, rank-deficient class-wise FID covariance estimates, and unvalidated metadata descriptions limit inference. Generated images frequently lack recognizable ornamentation. No claim is made of parameter optimality, arbitrary-prompt semantic control, cultural authenticity, physical weaving suitability, or superiority over established tileability methods. Future research should evaluate periodic architectures, latent tiling, stronger limited-data backbones, parameter sensitivity, prompt interventions, and blinded expert assessment.
