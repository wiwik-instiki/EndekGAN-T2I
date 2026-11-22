# JOIG V5 split audit and frozen-output verification — 22 November 2026

## Experimental provenance

The final JOIG manuscript reports the V5 dataset split, 296 train/37 validation/37 test, and 21 historical runs (six internal methods plus one independent adapted DF-GAN-MiniLM comparator, each with seeds 42, 123 and 2025). It does NOT use the different auxiliary data-preparation split.

## Cross-split near-duplicate check

A screening of 23,273 V5 cross-partition pairs using MD5, pHash/dHash and SSIM on flagged candidates found no exact MD5 duplicates and no high-similarity train/test candidate within its thresholds. A train/validation flora pair (F-018-flora_122.jpg training, F-015-flora_133.jpg validation) has SSIM 0.9266. Such a finding is relevant because KID-based checkpoint selection used the original validation set. Screening is not proof of complete source-grouped independence.

A prospective 36-image validation manifest excluding F-015 was prepared, but the historical checkpoints have not been reselected or retrained using this exclusion. No fully source-grouped validation rerun is claimed.

## Archived-output CPU verification

All 21 frozen generated-output sets were independently evaluated again using TorchFidelity InceptionV3 2048-dimensional features. The six internal mean FIDs agreed to within 0.0001 of archived results, whereas adapted DF-GAN-MiniLM differed by about 0.405 FID points. A deterministic 50-subset KID analysis differed from historical stochastic scores by at most about 0.0021. Leave-one-reference-out sensitivity tests highlighted finite-reference uncertainty. See the accompanying seven-row verification CSV.

The original archived Table V values remain the study's primary results. These additional checks involved no model training, no replacement of historical best checkpoints, and no alteration to existing 21-run CSV results.

## Scientific boundaries

Only 37 held-out real images (5-15 per class) were available. The empirical seam-gap improvement is a pixel-level finding and cannot independently verify motif semantics, visual ornament quality, cultural appropriateness, or weaving feasibility. No blinded expert evaluation is claimed.

## Image rights and disclosure

The research contact has confirmed author agreement and permission to publish selected Endek figure panels and author portraits for this manuscript. Signed permissions were not independently inspected. This does not convey permission to redistribute the full Endek image collection or private model checkpoints.
