from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
RAW_DIR = ROOT / 'data' / 'raw'
ANN_DIR = RAW_DIR / 'Annotation_Files'
META_PATH = RAW_DIR / 'metadata.csv'
CACHE_DIR = ROOT / 'data' / 'cache'
PROC_DIR = ROOT / 'data' / 'processed'
SPLIT_DIR = ROOT / 'splits'

FS = 500                       # Hz
TRACK = 'SNUADC/ECG_II'
PURITY = 0.9                   # share of beats in a window that must carry one rhythm
MAX_GAP_SEC = 4.0              # longer beat-free gap => window treated as unreliable
SEED = 42

# The one line to change if the class list changes
MAIN_CLASSES = ['N', 'AFIB/AFL', 'SND',
                'Patterned Ventricular Ectopy',
                'Patterned Atrial Ectopy', 'WAP/MAT']
