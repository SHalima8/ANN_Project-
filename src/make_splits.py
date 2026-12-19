"""Step 18: create the LOCKED splits that every team member must use.

Outputs (committed to git, never regenerate after teammates start training):
  splits/patient_p{k}.csv        case_id, split   -> patient-disjoint split (k = 0,1,2)
  splits/random_window_p{k}.csv  window_id, split -> random window-level split (H1 reference only)

Usage: python -m src.make_splits
"""
import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split

from src.config import PROC_DIR, SPLIT_DIR, META_PATH, MAIN_CLASSES, SEED

TAG = 'w10_s10'            # splits are by case_id, so they are reused for every window length
FRACS = (0.70, 0.15, 0.15)  # train / val / test
MIN_PATIENTS = 3            # every class needs >= this many patients in val AND in test
N_PARTITIONS = 3            # the proposal asks for several different case partitions
N_TRIES = 20000             # random candidate splits tried per partition


def patient_split(meta, all_cases, seed):
    """Randomly assign whole patients to train/val/test.
    Many random candidates are tried; we keep the valid one whose per-class WINDOW
    proportions are closest to 70/15/15. 'Valid' = every class has >= MIN_PATIENTS
    patients in val and in test (otherwise a class score would rest on 1-2 people)."""
    main = meta[meta.main_task]
    counts = (main.groupby(['case_id', 'label']).size().unstack(fill_value=0)
              .reindex(index=all_cases, columns=MAIN_CLASSES, fill_value=0))
    W = counts.to_numpy()             # windows per (case, class)
    P = (W > 0).astype(int)           # does the case contain this class at all
    totals = W.sum(0)
    n = len(all_cases)
    n_tr = int(round(FRACS[0] * n))
    n_va = int(round(FRACS[1] * n))
    rng = np.random.default_rng(seed)

    best = None
    for _ in range(N_TRIES):
        perm = rng.permutation(n)
        va, te = perm[n_tr:n_tr + n_va], perm[n_tr + n_va:]
        if (P[va].sum(0) < MIN_PATIENTS).any() or (P[te].sum(0) < MIN_PATIENTS).any():
            continue
        score = (np.abs(W[va].sum(0) / totals - FRACS[1]).sum()
                 + np.abs(W[te].sum(0) / totals - FRACS[2]).sum())
        if best is None or score < best[0]:
            best = (score, perm)
    if best is None:
        raise RuntimeError('no valid split found: lower MIN_PATIENTS or raise N_TRIES')

    perm = best[1]
    split = np.empty(n, dtype=object)
    split[perm[:n_tr]] = 'train'
    split[perm[n_tr:n_tr + n_va]] = 'val'
    split[perm[n_tr + n_va:]] = 'test'
    return pd.DataFrame({'case_id': all_cases, 'split': split})


def random_window_split(meta, seed):
    """Stratified random split over WINDOWS, ignoring patients (the leaky protocol for H1)."""
    main = meta[meta.main_task][['window_id', 'label']]
    tr, rest = train_test_split(main, test_size=1 - FRACS[0],
                                stratify=main.label, random_state=seed)
    va, te = train_test_split(rest, test_size=FRACS[2] / (FRACS[1] + FRACS[2]),
                              stratify=rest.label, random_state=seed)
    out = pd.concat([tr.assign(split='train'), va.assign(split='val'), te.assign(split='test')])
    return out[['window_id', 'split']].sort_values('window_id').reset_index(drop=True)


def main():
    SPLIT_DIR.mkdir(exist_ok=True)
    meta = pd.read_csv(PROC_DIR / f'{TAG}_meta.csv')
    all_cases = np.sort(pd.read_csv(META_PATH).case_id.unique())
    for k in range(N_PARTITIONS):
        sp = patient_split(meta, all_cases, SEED + k)
        sp.to_csv(SPLIT_DIR / f'patient_p{k}.csv', index=False)
        rw = random_window_split(meta, SEED + k)
        rw.to_csv(SPLIT_DIR / f'random_window_p{k}.csv', index=False)
        print(f'partition {k}: cases', sp.split.value_counts().to_dict(),
              '| random windows', rw.split.value_counts().to_dict())
    print('saved to', SPLIT_DIR)


if __name__ == '__main__':
    main()
