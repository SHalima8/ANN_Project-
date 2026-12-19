import numpy as np
import pandas as pd
from collections import Counter, defaultdict

WIN = 10.0        # window length in seconds
MIN_BEATS = 4     # fewer beats than this: window is unusable
MAX_GAP = 4.0     # a gap with no beats longer than this: likely noise
PURITY = 0.9      # fraction of beats that must share one label

meta = pd.read_csv('data/raw/metadata.csv')


def run(stride):
    rows = []
    reasons = Counter()
    for _, m in meta.iterrows():
        cid = int(m.case_id)
        d = pd.read_csv(f'data/raw/Annotation_Files/Annotation_file_{cid}.csv')
        d = d.sort_values('time_second')
        d = d[d.rhythm_label.notna() & ~d.beat_type.isin(['Start', 'End'])]
        t = d.time_second.values
        lab = d.rhythm_label.values
        bad = d.bad_signal_quality.values.astype(bool)

        starts = np.arange(m.analysis_start_time_sec,
                           m.analysis_end_time_sec - WIN + 1e-9, stride)
        for w0 in starts:
            i0 = np.searchsorted(t, w0, 'left')
            i1 = np.searchsorted(t, w0 + WIN, 'left')
            n = i1 - i0
            if n < MIN_BEATS:
                reasons['too_few_beats'] += 1
                continue
            vals, cnts = np.unique(lab[i0:i1], return_counts=True)
            top = vals[cnts.argmax()]
            frac = cnts.max() / n
            if frac < PURITY:
                reasons['mixed_rhythm'] += 1
                continue
            if top == 'Noise':
                rows.append((cid, 'Noise'))
                continue
            if bad[i0:i1].any():
                reasons['bad_quality_flag'] += 1
                continue
            tt = t[i0:i1]
            biggest_gap = max(np.diff(tt).max() if n > 1 else 0,
                              tt[0] - w0, (w0 + WIN) - tt[-1])
            if biggest_gap > MAX_GAP:
                reasons['gap_over_limit'] += 1
                continue
            rows.append((cid, top))

    df = pd.DataFrame(rows, columns=['case_id', 'label'])
    out = (df.groupby('label')
             .agg(windows=('case_id', 'size'), cases=('case_id', 'nunique'))
             .sort_values('windows', ascending=False))
    print(f'\n===== stride = {stride} s =====')
    print(out)
    print('total kept windows:', len(df))
    print('dropped:', dict(reasons))


run(10.0)   # non-overlapping windows
run(5.0)    # 50% overlap