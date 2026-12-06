# December 6, 2026 — R3 revision diagnostics

These evaluations concern 21 historical trained model–seed runs. The working manuscript is not submitted or accepted.

- Boundary diagnostics: 10,752 existing synthetic images and 37 real test images.
- Reference bootstrap: 2,000 stratified draws, conditional on fixed generated outputs; KID and pooled feature precision/recall.
- Fixed edge blending: 3,072 existing Transformer images across six post-processing evaluations.
- Clean validation: 36 retained validation images, 101 retained checkpoint files across 21 runs; all selected epochs agree with historical selection. Original checkpoints and test outputs retained. Post hoc sensitivity analysis, not a new independent test.
- External LPIPS: AlexNet v0.1, 30 within-prompt pairs per class, four classes, three seeds; mean ± sample SD = 0.45362 ± 0.04856. Prompt groups follow the original cyclic generation order.
- Feasibility pilot: three configurations, 50 steps each, seed 42, validation only. All KID values are identical (0.43897); no improved fidelity or full-budget benchmark is claimed.

For authorized reproduction, set environment variables ENDEKGAN_ROOT to the original experiment root and JOIG_OUTPUT to a writable directory. Original notebook, fixed data, checkpoint, cache layout and pretrained model are needed. Scripts are adapted to configurable paths for distribution; exact execution used the authorized original environment. Do not publish generated per-image path manifests or restricted data. Only aggregate/run-level results are distributed. No expert scores or full-budget periodic/limited-data comparisons are claimed. Figure gallery PNGs match the author-review Word artwork by SHA-256.
