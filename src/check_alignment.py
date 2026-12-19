"""Step 14: visually confirm annotation timestamps line up with the cached waveform.
Usage: python -m src.check_alignment            (uses up to 4 cached cases)
       python -m src.check_alignment 1001 337   (specific case ids)
Output: results/alignment_case_<id>.png  (vertical lines = annotated beats; they should sit on R-peaks)
"""
import sys
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

from src.config import ANN_DIR, CACHE_DIR, META_PATH, FS, ROOT

COLORS = {'N': 'green', 'S': 'orange', 'V': 'red', 'U': 'gray'}


def plot_case(m, win_sec=10, n_windows=3):
    cid = int(m.case_id)
    x = np.load(CACHE_DIR / f'{cid}.npy')
    off = int(round(m.analysis_start_time_sec * FS))
    d = pd.read_csv(ANN_DIR / f'Annotation_file_{cid}.csv')
    d = d[d.rhythm_label.notna() & ~d.beat_type.isin(['Start', 'End'])]

    starts = np.linspace(m.analysis_start_time_sec,
                         m.analysis_end_time_sec - win_sec, n_windows)
    fig, axes = plt.subplots(n_windows, 1, figsize=(14, 3 * n_windows))
    for ax, w0 in zip(np.atleast_1d(axes), starts):
        i = int(round(w0 * FS)) - off
        seg = x[i:i + win_sec * FS]
        tt = np.arange(len(seg)) / FS + w0
        ax.plot(tt, seg, lw=0.7, color='black')
        b = d[(d.time_second >= w0) & (d.time_second < w0 + win_sec)]
        for _, r in b.iterrows():
            ax.axvline(r.time_second, color=COLORS.get(r.beat_type, 'blue'), alpha=0.6, lw=1)
        ax.set_title(f'case {cid} | window at {w0:.0f}s | rhythm beats: '
                     f'{b.rhythm_label.value_counts().to_dict()}', fontsize=9)
    fig.tight_layout()
    out_dir = ROOT / 'results'
    out_dir.mkdir(exist_ok=True)
    out = out_dir / f'alignment_case_{cid}.png'
    fig.savefig(out, dpi=110)
    plt.close(fig)
    print('saved', out)


if __name__ == '__main__':
    meta = pd.read_csv(META_PATH)
    if len(sys.argv) > 1:
        ids = [int(a) for a in sys.argv[1:]]
    else:
        ids = [int(c) for c in meta.case_id if (CACHE_DIR / f'{int(c)}.npy').exists()][:4]
    for cid in ids:
        plot_case(meta[meta.case_id == cid].iloc[0])
