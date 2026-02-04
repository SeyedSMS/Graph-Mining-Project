import pandas as pd
import numpy as np
import ast
import sys
from pathlib import Path

# Add project root to path for imports
project_root = Path(__file__).parent.parent.parent.parent
if str(project_root) not in sys.path:
    sys.path.insert(0, str(project_root))
from config import RAW_INSTALLED_APPS, RAW_RELATED_APPS, PROCESSED_ALL_APPS

installed_path = RAW_INSTALLED_APPS
related_path = RAW_RELATED_APPS

def parse_apps_safe(s):
    try:
        lst = ast.literal_eval(s)
        return [int(x) for x in lst]
    except Exception:
        s = str(s).strip().strip("[]")
        parts = [p.strip().strip("'").strip('"') for p in s.split(",") if p.strip()]
        return [int(x) for x in parts]

apps_set = set()

chunk_size = 50_000  # می‌تونی 20k هم بذاری اگر RAM کم داری
for chunk in pd.read_csv(installed_path, chunksize=chunk_size):
    seqs = chunk["installed_apps"].astype(str).map(parse_apps_safe)
    for seq in seqs:
        for a in seq:
            apps_set.add(a)

all_apps = np.array(sorted(apps_set), dtype=np.int64)
app2idx = {int(a): i for i, a in enumerate(all_apps)}

print("unique apps:", len(all_apps))
print("min/max app_id:", int(all_apps.min()), int(all_apps.max()))

# ذخیره برای مرحله‌های بعد
np.save(str(PROCESSED_ALL_APPS), all_apps)
