# Project context (read first)
CS320 ECG rhythm classification on the VitalDB Arrhythmia Database (PhysioNet v1.0.0). Group of three; I am Sadia Halima (506955).
I own: data protocol (download, windowing, locked splits), baselines B1 (MLP on handcrafted HR/RR/HRV/QRS features) and B2 (plain 3-block 1D CNN, random init, Adam 1e-3, unweighted CE), leakage experiment H1 (random vs patient-disjoint), noise stress test E8.

## Environment
- Windows, Python 3.11 in .venv (activate it before anything). Run modules from the repo root: `python -m src.<name>`
- Annotation CSVs are in data/raw/Annotation_Files/Annotation_file_<case_id>.csv, metadata in data/raw/metadata.csv (482 cases). data/ is gitignored.
- Annotation columns: time_second, beat_type, rhythm_label, bad_signal_quality, bad_signal_quality_label. One row per beat. time_second is seconds from recording start; sample index = time_second * 500.
- metadata.csv has analysis_start_time_sec / analysis_end_time_sec: only that stretch is annotated and only that stretch is cached.
- Waveform via vitaldb.load_case(case_id, ['SNUADC/ECG_II'], 1/500). Verified working.

## Fixed decisions (do not change)
- 500 Hz, 10 s windows (5000 samples), stride 10 (no overlap, so the random-split H1 reference is not inflated by overlapping windows)
- A window gets a label if >=90% of its beats share one rhythm_label. Fewer than 4 beats, mixed rhythm, or a beat-free gap > 4 s: window dropped.
- Main task = 6 classes, set only in src/config.py MAIN_CLASSES: N, AFIB/AFL, SND, Patterned Ventricular Ectopy, Patterned Atrial Ectopy, WAP/MAT
- Excluded (too few patients, documented as a limitation): AVB (10 cases), SVTA (11), VT (8), Unclassifiable (1). Do NOT merge them into "other".
- Noise and bad_signal_quality windows are kept in the meta file (quality column) for E5/E8 and are never trained on.
- Splits are by case_id, about 70/15/15, at least 3 partitions, fixed seed 42, each of the 6 classes with >=3 patients in val and test. A random stratified window-level split is made only as the H1 reference. Test set is used once per final configuration.
- Expected main-task window counts at stride 10: N ~28680, AFIB/AFL ~10953, SND ~1998, PVE ~1380, PAE ~1180, WAP/MAT ~841 (small drops of 1-2% from NaN/flat signal are fine).

## State
Done: repo cloned (fork SHalima8/ANN_Project-, branch sadia-halima, upstream = sadia0900), venv, packages, folder layout, data exploration, window-count analysis.
Files present: src/config.py, src/download.py, src/preprocess.py, src/check_alignment.py, src/explore.py, src/count_windows.py.
Not yet run: download, preprocess, alignment check. Not yet written: make_splits.py, check_splits.py, features, models.

## Rules for the agent
- Never run git push, never commit anything under data/, never edit requirements.txt.
- Only edit files in src/, splits/, configs/, results/, notebooks/.
- Add comments explaining each non-obvious step: I must explain every file in an individual viva, and AI use is disclosed in the report.
- Stop and report exact output after each stage; do not continue on your own.
