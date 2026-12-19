"""Step 19: sanity checks on the locked splits. Run after make_splits; also run by anyone who pulls.
Usage: python -m src.check_splits
"""
import itertools
import numpy as np
import pandas as pd

from src.config import PROC_DIR, SPLIT_DIR, META_PATH, MAIN_CLASSES
from src.make_splits import TAG, N_PARTITIONS, MIN_PATIENTS

SPLITS = ['train', 'val', 'test']


def main():
    meta = pd.read_csv(PROC_DIR / f'{TAG}_meta.csv')
    main_w = meta[meta.main_task]
    all_cases = set(pd.read_csv(META_PATH).case_id)
    test_sets = []

    for k in range(N_PARTITIONS):
        print(f'\n================ patient-disjoint partition {k} ================')
        sp = pd.read_csv(SPLIT_DIR / f'patient_p{k}.csv')
        assert sp.case_id.is_unique, 'a case appears twice'
        assert set(sp.case_id) == all_cases, 'cases missing or extra'
        sets = {s: set(sp[sp.split == s].case_id) for s in SPLITS}
        for a, b in itertools.combinations(SPLITS, 2):
            assert not (sets[a] & sets[b]), f'LEAK: {a} and {b} share patients'
        test_sets.append(sets['test'])

        m = main_w.merge(sp, on='case_id')
        pat = m.groupby(['label', 'split']).case_id.nunique().unstack(fill_value=0)[SPLITS]
        win = m.groupby(['label', 'split']).size().unstack(fill_value=0)[SPLITS]
        pat = pat.reindex(MAIN_CLASSES)
        win = win.reindex(MAIN_CLASSES)
        print('patients per class:\n', pat)
        print('windows per class:\n', win)
        print('window share per split:', (win.sum() / win.sum().sum()).round(3).to_dict())
        assert (pat['val'] >= MIN_PATIENTS).all() and (pat['test'] >= MIN_PATIENTS).all(), \
            f'a class has < {MIN_PATIENTS} patients in val/test'
        print('OK: no shared patients; every class has >=', MIN_PATIENTS, 'patients in val and test')

    print('\npartitions differ? test-set overlap between partitions:')
    for i, j in itertools.combinations(range(N_PARTITIONS), 2):
        print(f'  p{i} vs p{j}:', len(test_sets[i] & test_sets[j]), 'shared test cases of', len(test_sets[i]))

    for k in range(N_PARTITIONS):
        print(f'\n================ random window split {k} (H1 reference) ================')
        rs = pd.read_csv(SPLIT_DIR / f'random_window_p{k}.csv')
        assert rs.window_id.is_unique
        assert set(rs.window_id) == set(main_w.window_id), 'does not cover exactly the main-task windows'
        m = main_w.merge(rs, on='window_id')
        print('windows per split:', m.split.value_counts().to_dict())
        tr_cases = set(m[m.split == 'train'].case_id)
        te_cases = set(m[m.split == 'test'].case_id)
        share = len(te_cases & tr_cases) / len(te_cases)
        print(f'LEAKAGE in this split: {share:.1%} of test patients also appear in train '
              f'({len(te_cases & tr_cases)}/{len(te_cases)})  <- this is what H1 measures')
    print('\nALL CHECKS PASSED')


if __name__ == '__main__':
    main()
