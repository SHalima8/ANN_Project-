# CS320: ECG Arrhythmia Classification Using Deep Learning

**Course:** CS320 — Artificial Neural Networks & Deep Learning (BSAI-2k24, Fall 2026)  
**Instructor:** Dr. Sadia Shakil  
**Dataset:** VitalDB Arrhythmia Database (PhysioNet v1.0.0, ECG Lead II @ 500 Hz, 482 surgical cases)

## Group Members & Branches

| Member | Reg. No. | Branch | Primary Scope |
| :--- | :--- | :--- | :--- |
| Sadia Halima | 506955 | `sadia-halima` | Data pipeline, patient-disjoint & random splits (E2), handcrafted features, **MLP (B1)**, **Plain 3-Block 1D CNN (B2)**, SNR noise stress test (E8) |
| Sadia Ahmad | 524254 | `sadia-ahmad` | **1D VGG-Style CNN (M1)**, **1D Inception CNN (M2)**, shared evaluation/bootstrap CIs, class-imbalance ablation (E3), ECE calibration (E7) |
| Saliha Waqas | 514254 | `saliha-waqas` | **1D ResNet (M3)**, **Mixed Dilated 1D ResNet (M4)**, regularization & augmentation ablation (E4), error analysis & saliency (E5) |

## Repository Workflow

1. Pull the latest `main` before starting:
   ```bash
   git checkout main
   git pull origin main
   ```
2. Switch to your assigned branch:
   ```bash
   git checkout <your-branch-name>
   ```
3. Commit and push changes to your own branch, then merge into `main` via Pull Request after group review.
4. Keep random seeds, split manifests (`splits/`), and experiment configs (`configs/`) pinned for reproducibility.
