"""Download ECG Lead II once per case and cache only the annotated stretch."""
import argparse
import numpy as np
import pandas as pd
import vitaldb
from tqdm import tqdm

from src.config import CACHE_DIR, META_PATH, FS, TRACK


def main(limit):
    CACHE_DIR.mkdir(parents=True, exist_ok=True)
    meta = pd.read_csv(META_PATH)
    if limit:
        meta = meta.head(limit)
    failed = []
    for _, m in tqdm(meta.iterrows(), total=len(meta)):
        cid = int(m.case_id)
        out = CACHE_DIR / f'{cid}.npy'
        if out.exists():                      # resumable: skip finished cases
            continue
        try:
            v = vitaldb.load_case(cid, [TRACK], 1 / FS)
            x = v[:, 0].astype(np.float32)
            i0 = int(round(m.analysis_start_time_sec * FS))
            i1 = int(round(m.analysis_end_time_sec * FS)) + 1
            if i0 >= len(x):
                raise ValueError(f'annotated range starts after signal ends ({len(x)} samples)')
            np.save(out, x[i0:i1])
        except Exception as e:
            failed.append(f'{cid}\t{e}')
    if failed:
        (CACHE_DIR / 'failed.txt').write_text('\n'.join(failed))
        print(f'{len(failed)} cases failed, see data/cache/failed.txt')
    print('done')


if __name__ == '__main__':
    ap = argparse.ArgumentParser()
    ap.add_argument('--limit', type=int, default=0, help='only the first N cases (for testing)')
    main(ap.parse_args().limit)
