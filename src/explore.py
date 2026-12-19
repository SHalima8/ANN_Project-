import glob
import pandas as pd

files = sorted(glob.glob('data/raw/Annotation_Files/Annotation_file_*.csv'))
frames = []
for f in files:
    d = pd.read_csv(f)
    d['case_id'] = int(f.split('_')[-1].split('.')[0])
    frames.append(d)
ann = pd.concat(frames, ignore_index=True)
meta = pd.read_csv('data/raw/metadata.csv')

print('cases:', ann.case_id.nunique(), '| total beats:', len(ann))

print('\n--- rhythm_label (beats) ---')
print(ann.rhythm_label.value_counts(dropna=False))

print('\n--- rhythm_label (number of cases containing it) ---')
print(ann.groupby('rhythm_label').case_id.nunique().sort_values(ascending=False))

print('\n--- beat_type ---')
print(ann.beat_type.value_counts(dropna=False))

print('\n--- bad_signal_quality ---')
print(ann.bad_signal_quality.value_counts(dropna=False))
print(ann.bad_signal_quality_label.value_counts(dropna=False))

print('\n--- rhythm classes per case ---')
print(ann.groupby('case_id').rhythm_label.nunique().value_counts().sort_index())

print('\n--- metadata: rhythm_classes column (sample) ---')
print(meta.rhythm_classes.value_counts().head(15))

print('\n--- analysed duration (sec) ---')
print(meta.analyzed_duration_sec.describe())
print('total analysed hours:', meta.analyzed_duration_sec.sum() / 3600)

print('\n--- gaps between consecutive beats (sec) ---')
ann = ann.sort_values(['case_id', 'time_second'])
gap = ann.groupby('case_id').time_second.diff()
print(gap.describe())
print('gaps > 5 s:', (gap > 5).sum(), '| gaps > 10 s:', (gap > 10).sum())

print('\n--- missing values ---')
print(ann.isna().sum())