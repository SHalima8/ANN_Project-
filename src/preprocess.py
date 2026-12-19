"""Cut annotated ECG into labelled windows. Usage: python -m src.preprocess --win 10 --stride 10"""
import argparse
from collections import Counter
import numpy as np
import pandas as pd
from tqdm import tqdm

from src.config import (ANN_DIR, CACHE_DIR, META_PATH, PROC_DIR, FS,
                        PURITY, MAX_GAP_SEC, MAIN_CLASSES)


def classify_window(t, lab, bad, w0, win_sec, min_beats):
    """Returns (status, label, n_beats). label is None for dropped windows."""
    i0 = np.searchsorted(t, w0, 'left')
    i1 = np.searchsorted(t, w0 + win_sec, 'left')
    n = i1 - i0
    if n < min_beats:
        return 'too_few_beats', None, n
    vals, cnts = np.unique(lab[i0:i1], return_counts=True)
    top = vals[cnts.argmax()]
    if cnts.max() / n < PURITY:
        return 'mixed_rhythm', None, n
    if top == 'Noise':
        return 'noise', top, n
    if top == 'Unclassifiable':
        return 'unclassifiable', top, n
    if bad[i0:i1].any():
        return 'bad_quality', top, n
    tt = t[i0:i1]
    gap = max(np.diff(tt).max() if n > 1 else 0.0, tt[0] - w0, (w0 + win_sec) - tt[-1])
    if gap > MAX_GAP_SEC:
        return 'gap_over_limit', None, n
    return 'clean', top, n


def main(win_sec, stride_sec):
    win = int(win_sec * FS)
    min_beats = max(2, round(0.4 * win_sec))
    meta = pd.read_csv(META_PATH)
    X, rows, drops, missing = [], [], Counter(), []

    for _, m in tqdm(meta.iterrows(), total=len(meta)):
        cid = int(m.case_id)
        cache = CACHE_DIR / f'{cid}.npy'
        if not cache.exists():
            missing.append(cid)
            continue
        x = np.load(cache)
        off = int(round(m.analysis_start_time_sec * FS))

        d = pd.read_csv(ANN_DIR / f'Annotation_file_{cid}.csv').sort_values('time_second')
        d = d[d.rhythm_label.notna() & ~d.beat_type.isin(['Start', 'End'])]
        t = d.time_second.to_numpy()
        lab = d.rhythm_label.to_numpy()
        bad = d.bad_signal_quality.to_numpy().astype(bool)

        starts = np.arange(m.analysis_start_time_sec,
                           m.analysis_end_time_sec - win_sec + 1e-9, stride_sec)
        for w0 in starts:
            status, label, n = classify_window(t, lab, bad, w0, win_sec, min_beats)
            if label is None:
                drops[status] += 1
                continue
            i = int(round(w0 * FS)) - off
            if i < 0 or i + win > len(x):
                drops['out_of_range'] += 1
                continue
            seg = x[i:i + win]
            if not np.isfinite(seg).all():
                drops['nan_signal'] += 1
                continue
            if seg.std() < 1e-6:
                drops['flat_signal'] += 1
                continue
            X.append(seg)
            rows.append(dict(case_id=cid, start_sec=round(float(w0), 3), n_beats=int(n),
                             label=label, quality=status,
                             main_task=(status == 'clean' and label in MAIN_CLASSES)))

    PROC_DIR.mkdir(parents=True, exist_ok=True)
    tag = f'w{win_sec:g}_s{stride_sec:g}'
    X = np.stack(X).astype(np.float32)
    df = pd.DataFrame(rows)
    df.insert(0, 'window_id', range(len(df)))
    np.save(PROC_DIR / f'{tag}_X.npy', X)
    df.to_csv(PROC_DIR / f'{tag}_meta.csv', index=False)

    print(f'\nsaved {X.shape} -> {tag}_X.npy / {tag}_meta.csv')
    print('cases with no cached waveform:', len(missing))
    print('dropped:', dict(drops))
    print('\nquality groups:\n', df.quality.value_counts())
    print('\nmain-task windows:')
    mt = df[df.main_task]
    print(mt.groupby('label').agg(windows=('case_id', 'size'), cases=('case_id', 'nunique'))
            .sort_values('windows', ascending=False))


if __name__ == '__main__':
    ap = argparse.ArgumentParser()
    ap.add_argument('--win', type=float, default=10)
    ap.add_argument('--stride', type=float, default=10)
    a = ap.parse_args()
    main(a.win, a.stride)
