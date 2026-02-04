import pandas as pd
import numpy as np
import ast
import sys
from pathlib import Path

# Add project root to path for imports
project_root = Path(__file__).parent.parent.parent.parent
if str(project_root) not in sys.path:
    sys.path.insert(0, str(project_root))
from config import RAW_INSTALLED_APPS, RAW_RELATED_APPS

# مسیر فایل‌ها را درست کن
installed_path = RAW_INSTALLED_APPS
related_path = RAW_RELATED_APPS

installed = pd.read_csv(installed_path)
related = pd.read_csv(related_path)

def parse_apps_safe(s):
    # s شبیه: "['0','1','2']" یا "['0', '1', '2']"
    try:
        lst = ast.literal_eval(s)
        # تبدیل به int (گاهی داخلش str هست)
        return [int(x) for x in lst]
    except Exception:
        # اگر به هر دلیلی فرمت خراب بود، fallback ساده:
        s = str(s).strip()
        s = s.strip("[]")
        parts = [p.strip().strip("'").strip('"') for p in s.split(",") if p.strip() != ""]
        return [int(x) for x in parts]

installed["apps_list"] = installed["installed_apps"].astype(str).map(parse_apps_safe)

lengths = installed["apps_list"].map(len)

print("installed shape:", installed.shape)
print("related shape:", related.shape)
print("users:", installed["user_id"].nunique())
print("avg seq len:", float(lengths.mean()))
print("median seq len:", float(lengths.median()))
print("min/max seq len:", int(lengths.min()), int(lengths.max()))

unique_apps_installed = pd.Series([a for seq in installed["apps_list"] for a in seq]).nunique()
print("unique apps in installed sequences:", int(unique_apps_installed))