# R4 supplementary protocol — prepared, not completed

Original title: **Seam-Aware Text-to-Image GAN for Balinese Endek Motifs: Boundary Continuity and Fidelity Trade-Offs**. Text-to-image refers to structured metadata-derived conditioning, not demonstrated arbitrary-prompt control.

R4 is a prospective matched-budget experiment, separate from the 21 historical trained runs and completed R3 diagnostics. No verified R4 results yet.

- Private Kaggle asset: 296 original training images and 36 curated validation images, verified by MD5, with frozen 384-D MiniLM embeddings; no test split included. No private images, prompts, embeddings, checkpoints or author documents are distributed here.
- Stage A: 12 runs; 4 configurations (matched no-class control, periodic generator, differentiable color augmentation, four-pixel strip penalty lambda=0.5) x 3 seeds.
- Stage B: 24 runs; four additional lambda values at b=4, three additional widths at lambda=0.5, and a wrapped-gradient comparison, each across seeds 42, 123 and 2025. Staged sweep on the no-class path, not a full factorial over both conditioning paths. Color augmentation is an adaptation, not full DiffAugment or StyleGAN2-ADA.
- 400-epoch maximum, 200-epoch minimum, batch 4, validation every 10 epochs, patience 80, KID min delta 0.002; pooled full-feature KID, raw and normalized gap, and variance on validation. No test selection. Held-out testing requires a separate locked protocol.
- Control seed42 version 2 reached a Tesla T4 but failed at Adam initialization before training: the newer PyTorch requires both beta values to be floats. The compatibility-only correction changes (0, .999) to (0.0, .999), preserving the numeric optimizer settings. Version 3 was cancelled after a prolonged queue; version 4 was submitted unchanged and was RUNNING at the 7 December 2026 09:01 WIB API check. No completed R4 run or new metric is available. The remaining arms are prepared, not trained; two earlier submissions were blocked by the GPU-session limit.
- train_control_seed42.py is the exact submitted version 3 code; train_template.py and model_core.py are the shared code. Substitute MODEL_CORE_INSERT and CONFIG_INSERT with the core and a config dictionary from the manifest. CUDA and authorized private asset required.

This prospective protocol is assigned to future research, separate from the current article. No results from it are claimed in the R6 submission candidate. Final author confirmation and editorial review remain necessary.
