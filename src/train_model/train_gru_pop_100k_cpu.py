import time
import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import Dataset, DataLoader

# ----------------------------
# Paths
# ----------------------------
CACHE = "installed_cache_idx.npz"
VOCAB = "app_vocab.npz"
OUT_CKPT = "gru4rec_100k_best.pt"

# ----------------------------
# CPU-friendly settings
# ----------------------------
DEVICE = "cpu"

SEED = 42
TRAIN_USERS_N = 100_000   # ✅ این همان 100k است
VAL_USERS_N = 5_000       # می‌تونی 2000 هم بذاری سریع‌تر

MAX_LEN = 80              # روی CPU مناسب است (می‌تونی 100 هم امتحان کنی)
BATCH_SIZE = 8            # روی 8GB امن (اگر سریع بود 16)
EMB_DIM = 64
HIDDEN_DIM = 128
EPOCHS = 2                # اول 2؛ بعداً 3 یا 5

LR = 1e-3
WEIGHT_DECAY = 1e-4
GRAD_CLIP = 1.0

# chunk برای Full Softmax دقیق (برای کنترل RAM)
LOGIT_CHUNK = 256         # اگر RAM کم آورد: 128

# Eval settings
CANDIDATE_TOPK = 200      # برای اینکه بعد از فیلتر installed هنوز 10 تا داشته باشیم
RECS_K = 10
LAMBDAS = [0.0, 0.5, 0.7, 0.8, 0.9, 1.0]  # 0=pop only, 1=model only


# ----------------------------
# Model
# ----------------------------
class GRU4Rec(nn.Module):
    def __init__(self, n_items, emb_dim=64, hidden_dim=128):
        super().__init__()
        self.emb = nn.Embedding(n_items, emb_dim, padding_idx=0)
        self.gru = nn.GRU(emb_dim, hidden_dim, batch_first=True)
        self.out = nn.Linear(hidden_dim, n_items)

    def forward_hidden(self, x):
        e = self.emb(x)      # [B,L,D]
        h, _ = self.gru(e)   # [B,L,H]
        return h

    def logits_from_hidden(self, h):
        return self.out(h)   # [N,V] or [B,V]


# ----------------------------
# Dataset (teacher forcing)
# ----------------------------
class UserSeqDataset(Dataset):
    """
    از هر user:
      padded len = MAX_LEN+1
      x = padded[:-1], y = padded[1:]
    (Right-aligned padding)
    """
    def __init__(self, offsets, apps_flat, user_indices, max_len):
        self.offsets = offsets
        self.apps_flat = apps_flat
        self.user_indices = user_indices
        self.max_len = max_len

    def __len__(self):
        return len(self.user_indices)

    def __getitem__(self, k):
        u = int(self.user_indices[k])
        s, e = self.offsets[u], self.offsets[u + 1]
        seq = self.apps_flat[s:e].astype(np.int64)

        # اگر خیلی کوتاه بود:
        if len(seq) < 2:
            x = np.zeros(self.max_len, dtype=np.int64)
            y = np.zeros(self.max_len, dtype=np.int64)
            return x, y

        seq = seq[-(self.max_len + 1):]
        padded = np.zeros(self.max_len + 1, dtype=np.int64)
        padded[-len(seq):] = seq  # right-aligned

        x = padded[:-1]  # [L]
        y = padded[1:]   # [L]
        return x, y


def collate_fn(batch):
    # سریع و بدون warning:
    x = np.stack([b[0] for b in batch])
    y = np.stack([b[1] for b in batch])
    return torch.from_numpy(x).long(), torch.from_numpy(y).long()


# ----------------------------
# Split / Popularity / Eval helpers
# ----------------------------
def build_train_val_users(n_users, seed, train_n, val_n):
    rng = np.random.default_rng(seed)
    all_users = np.arange(n_users)
    rng.shuffle(all_users)

    train_n = min(train_n, n_users)
    val_n = min(val_n, n_users - train_n)

    train_users = all_users[:train_n]
    val_users = all_users[train_n:train_n + val_n]
    return train_users, val_users


def compute_popularity_from_users(offsets, apps_flat, user_idx, n_items):
    counts = np.zeros(n_items, dtype=np.int64)
    for u in user_idx:
        s, e = offsets[u], offsets[u + 1]
        seq = apps_flat[s:e]
        if len(seq) == 0:
            continue
        counts += np.bincount(seq, minlength=n_items).astype(np.int64)
    counts[0] = 0
    return counts


def zscore_popularity(pop_counts):
    pop_score = np.log1p(pop_counts.astype(np.float64))
    mu = pop_score[1:].mean()
    sigma = pop_score[1:].std() + 1e-12
    z = (pop_score - mu) / sigma
    z[0] = -1e9
    return z.astype(np.float32)


def make_val_examples(offsets, apps_flat, user_idx, max_len):
    """
    input = seq[:-1]
    target = seq[-1]
    installed_set = set(seq[:-1])  (target داخلش نیست)
    """
    X, T, installed_sets = [], [], []
    for u in user_idx:
        s, e = offsets[u], offsets[u + 1]
        seq = apps_flat[s:e]
        if len(seq) < 2:
            continue

        inp = seq[:-1]
        tgt = int(seq[-1])

        inp = inp[-max_len:]
        x = np.zeros(max_len, dtype=np.int64)
        x[-len(inp):] = inp

        X.append(x)
        T.append(tgt)
        installed_sets.append(set(inp.tolist()))

    return np.stack(X), np.array(T, dtype=np.int64), installed_sets


@torch.no_grad()
def eval_hit10_grid(model, X_val, T_val, installed_sets, pop_z):
    model.eval()
    pop_t = torch.tensor(pop_z, dtype=torch.float32, device=DEVICE).unsqueeze(0)  # [1,V]

    results = {}
    for lam in LAMBDAS:
        hits = 0
        total = 0

        for i in range(0, len(X_val), 64):
            xb_np = X_val[i:i+64]
            tb_np = T_val[i:i+64]
            inst_batch = installed_sets[i:i+64]

            xb = torch.from_numpy(xb_np).long().to(DEVICE)  # [B,L]
            B, L = xb.shape

            h_all = model.forward_hidden(xb)      # [B,L,H]
            h_last = h_all[:, L-1, :]             # ✅ چون right-aligned padding داریم

            logits = model.logits_from_hidden(h_last)  # [B,V]
            logits[:, 0] = -1e9

            scores = lam * logits + (1.0 - lam) * pop_t
            scores[:, 0] = -1e9

            topk = torch.topk(scores, k=CANDIDATE_TOPK, dim=1).indices.cpu().numpy()

            for r in range(B):
                target = int(tb_np[r])
                installed = inst_batch[r]

                recs = []
                for item in topk[r]:
                    it = int(item)
                    if it in installed:
                        continue
                    recs.append(it)
                    if len(recs) == RECS_K:
                        break

                if target in recs:
                    hits += 1
                total += 1

        results[lam] = hits / max(total, 1)

    # پیدا کردن بهترین
    best_lam = max(results, key=lambda k: results[k])
    return results, best_lam, results[best_lam]


# ----------------------------
# Train
# ----------------------------
def train_one_epoch(model, dl, opt, ce):
    model.train()
    total_loss = 0.0
    steps = 0
    t0 = time.time()

    for x, y in dl:
        x = x.to(DEVICE)
        y = y.to(DEVICE)

        h_all = model.forward_hidden(x)  # [B,L,H]
        mask = (y != 0)
        if mask.sum() == 0:
            continue

        h2 = h_all[mask]  # [N,H]
        y2 = y[mask]      # [N]

        # Full softmax دقیق ولی chunked برای RAM
        loss_sum = 0.0
        cnt = 0
        for s in range(0, h2.size(0), LOGIT_CHUNK):
            e = s + LOGIT_CHUNK
            logits_c = model.logits_from_hidden(h2[s:e])  # [c,V]
            loss_sum = loss_sum + ce(logits_c, y2[s:e])
            cnt += 1
        loss = loss_sum / cnt

        opt.zero_grad()
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), GRAD_CLIP)
        opt.step()

        steps += 1
        total_loss += float(loss.item())

        if steps % 200 == 0:
            print(f"  step {steps:>5} | avg_loss {total_loss/steps:.4f} | elapsed {int(time.time()-t0)}s")

    return total_loss / max(steps, 1)


def main():
    # Load cache
    data = np.load(CACHE, allow_pickle=False)
    offsets = data["offsets"]
    apps_flat = data["apps_flat"]
    n_users = len(offsets) - 1

    vocab = np.load(VOCAB, allow_pickle=False)
    n_items = int(vocab["app_idx"].max()) + 1

    # Split
    train_users, val_users = build_train_val_users(n_users, SEED, TRAIN_USERS_N, VAL_USERS_N)

    print("n_users:", n_users)
    print("n_items:", n_items)
    print("Train users:", len(train_users), "| Val users:", len(val_users))
    print("Params:",
          f"max_len={MAX_LEN}, batch={BATCH_SIZE}, emb={EMB_DIM}, hidden={HIDDEN_DIM}, epochs={EPOCHS}, chunk={LOGIT_CHUNK}")

    # Popularity from train subset
    pop_counts = compute_popularity_from_users(offsets, apps_flat, train_users, n_items)
    pop_z = zscore_popularity(pop_counts)

    # Val examples for next-item eval
    X_val, T_val, installed_sets = make_val_examples(offsets, apps_flat, val_users, max_len=MAX_LEN)
    print("Val examples (filtered short):", len(X_val))

    # DataLoader train
    ds_train = UserSeqDataset(offsets, apps_flat, train_users, max_len=MAX_LEN)
    dl_train = DataLoader(ds_train, batch_size=BATCH_SIZE, shuffle=True, num_workers=0, collate_fn=collate_fn)

    # Model
    model = GRU4Rec(n_items=n_items, emb_dim=EMB_DIM, hidden_dim=HIDDEN_DIM).to(DEVICE)
    opt = torch.optim.AdamW(model.parameters(), lr=LR, weight_decay=WEIGHT_DECAY)
    ce = nn.CrossEntropyLoss()

    best_hit = -1.0
    best_info = None

    for ep in range(1, EPOCHS + 1):
        print(f"\n=== Epoch {ep}/{EPOCHS} ===")
        t0 = time.time()
        avg_loss = train_one_epoch(model, dl_train, opt, ce)
        print(f"Epoch {ep} done | avg_loss={avg_loss:.4f} | time={int(time.time()-t0)}s")

        results, best_lam, best_val_hit = eval_hit10_grid(model, X_val, T_val, installed_sets, pop_z)

        print("Val Hit@10 by lambda:")
        for lam in sorted(results.keys()):
            print(f"  lambda={lam:.1f} -> {results[lam]:.4f}")
        print(f"BEST lambda={best_lam} | BEST val_hit@10={best_val_hit:.4f}")

        # Save best checkpoint
        if best_val_hit > best_hit:
            best_hit = best_val_hit
            best_info = (ep, best_lam, best_val_hit)
            torch.save({
                "state_dict": model.state_dict(),
                "n_items": n_items,
                "max_len": MAX_LEN,
                "emb_dim": EMB_DIM,
                "hidden_dim": HIDDEN_DIM,
                "best_lambda": float(best_lam),
                "best_val_hit10": float(best_val_hit),
                "seed": SEED,
                "train_users_n": len(train_users),
                "val_users_n": len(val_users),
            }, OUT_CKPT)
            print("Saved BEST checkpoint ->", OUT_CKPT)

    print("\nDONE.")
    if best_info:
        print(f"Best was: epoch={best_info[0]} | lambda={best_info[1]} | hit@10={best_info[2]:.4f}")


if __name__ == "__main__":
    main()
