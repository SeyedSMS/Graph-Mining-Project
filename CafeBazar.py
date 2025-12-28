# use_cache_build_transitions.py
import numpy as np
from collections import defaultdict, Counter

CACHE_NPZ = "installed_cache.npz"

def load_cache(npz_path=CACHE_NPZ):
    data = np.load(npz_path, allow_pickle=False)
    user_ids = data["user_ids"]
    offsets = data["offsets"]
    apps_flat = data["apps_flat"]
    return user_ids, offsets, apps_flat

def iter_sequences(offsets, apps_flat):
    """ژنراتور سکانس‌ها بدون ساخت لیست‌های بزرگ"""
    for i in range(len(offsets) - 1):
        s, e = offsets[i], offsets[i + 1]
        yield apps_flat[s:e]

def build_markov_counts(offsets, apps_flat, min_len=2):
    trans = defaultdict(Counter)
    for seq in iter_sequences(offsets, apps_flat):
        if len(seq) < min_len:
            continue
        for a, b in zip(seq[:-1], seq[1:]):
            trans[int(a)][int(b)] += 1
    return trans

def print_out_edges(trans, src_app, top_n=50):
    """
    برای یک اپ (src_app) یال‌های خروجی (dst) و وزن‌ها را چاپ می‌کند
    """
    counter = trans.get(src_app)
    if not counter:
        print(f"No outgoing edges found for src_app={src_app}")
        return

    items = counter.most_common(top_n)

    print(f"\nOutgoing edges for src_app = {src_app} (showing top {len(items)}):")
    print("-" * 45)
    print(f"{'rank':>4} | {'dst_app':>10} | {'weight':>10}")
    print("-" * 45)
    for i, (dst, w) in enumerate(items, start=1):
        print(f"{i:>4} | {dst:>10} | {w:>10}")
    print("-" * 45)

def print_many_sources(trans, n_sources=50, top_n_each=10):
    """
    برای n_sources تا نود/اپ اول، top_n_each خروجی را چاپ می‌کند
    (اگر زیاد شود خروجی خیلی بلند می‌شود؛ بیشتر برای دیباگ)
    """
    sources = list(trans.keys())[:n_sources]
    for src in sources:
        print_out_edges(trans, src_app=src, top_n=top_n_each)

def main():
    print("Loading cache...")
    user_ids, offsets, apps_flat = load_cache()
    print(f"Users: {len(user_ids)} | Total items: {len(apps_flat)}")

    print("Building Markov transition counts...")
    trans = build_markov_counts(offsets, apps_flat)

    # مثال 1: چاپ 50 یال خروجی برای آخرین اپ کاربر اول
    s0, e0 = offsets[0], offsets[1]
    seq0 = apps_flat[s0:e0]
    if len(seq0) > 0:
        last = int(seq0[-1])
        print("Example user_id:", int(user_ids[0]))
        print("Last app:", last)
        print_out_edges(trans, src_app=last, top_n=50)

    # مثال 2 (اختیاری): برای 50 اپ اول، top-10 خروجی چاپ کن
    # print_many_sources(trans, n_sources=50, top_n_each=10)

if __name__ == "__main__":
    main()
