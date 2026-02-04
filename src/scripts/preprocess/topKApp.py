import numpy as np
from collections import defaultdict, Counter
import sys
from pathlib import Path

# Add project root to path for imports
project_root = Path(__file__).parent.parent.parent.parent
if str(project_root) not in sys.path:
    sys.path.insert(0, str(project_root))
from config import PROCESSED_CACHE_IDX, PROCESSED_DATA_DIR

IN_NPZ = PROCESSED_CACHE_IDX
OUT_TOP = PROCESSED_DATA_DIR / "markov_top.npy"

TOPK = 200
MIN_LEN = 2

def load_cache(npz_path=IN_NPZ):
    data = np.load(npz_path, allow_pickle=False)
    return data["user_ids"], data["offsets"], data["apps_flat"]

def iter_sequences(offsets, apps_flat):
    for i in range(len(offsets) - 1):
        s, e = offsets[i], offsets[i + 1]
        yield apps_flat[s:e]

def build_counts(offsets, apps_flat):
    trans = defaultdict(Counter)
    for seq in iter_sequences(offsets, apps_flat):
        if len(seq) < MIN_LEN:
            continue
        for a, b in zip(seq[:-1], seq[1:]):
            trans[int(a)][int(b)] += 1
    return trans

def topk_markov(trans, k=TOPK):
    top = {}
    for src, counter in trans.items():
        top[src] = [dst for dst, _ in counter.most_common(k)]
    return top

def main():
    user_ids, offsets, apps_flat = load_cache()
    trans = build_counts(offsets, apps_flat)
    top = topk_markov(trans)
    np.save(str(OUT_TOP), top, allow_pickle=True)
    print("Saved:", OUT_TOP)
    print("Nodes:", len(top))

if __name__ == "__main__":
    main()
