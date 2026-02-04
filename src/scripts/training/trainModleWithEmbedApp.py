import time
import argparse
import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import Dataset, DataLoader

class GRUHybrid(nn.Module):
    def __init__(self, n_items, emb_dim=64, hidden_dim=128, pad_idx=0):
        super().__init__()
        self.item_emb = nn.Embedding(n_items, emb_dim, padding_idx=pad_idx)
        self.gru = nn.GRU(emb_dim, hidden_dim, batch_first=True)
        self.proj = nn.Linear(hidden_dim, emb_dim)
        self.bias = nn.Parameter(torch.zeros(n_items))

    def forward_hidden(self, x):
        e = self.item_emb(x)        # [B,L,D]
        h, _ = self.gru(e)          # [B,L,H]
        return h

    def logits_from_hidden(self, h):
        z = self.proj(h)            # [N,D] or [B,D]
        return z @ self.item_emb.weight.t() + self.bias  # [N,V] or [B,V]

class UserSeqDataset(Dataset):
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

        if len(seq) < 2:
            x = np.zeros(self.max_len, dtype=np.int64)
            y = np.zeros(self.max_len, dtype=np.int64)
            return x, y

        seq = seq[-(self.max_len + 1):]
        padded = np.zeros(self.max_len + 1, dtype=np.int64)
        padded[-len(seq):] = seq

        x = padded[:-1]
        y = padded[1:]
        return x, y

def collate_fn(batch):
    x = np.stack([b[0] for b in batch])
    y = np.stack([b[1] for b in batch])
    return torch.from_numpy(x).long(), torch.from_numpy(y).long()

def build_train_val_users(n_users, seed, train_n, val_n):
    rng = np.random.default_rng(seed)
    all_users = np.arange(n_users)
    rng.shuffle(all_users)
    train_n = min(train_n, n_users)
    val_n = min(val_n, n_users - train_n)
    return all_users[:train_n], all_users[train_n:train_n + val_n]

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
def eval_hit10_grid(model, X_val, T_val, installed_sets, pop_z, device, lambdas, candidate_topk=200, recs_k=20):
    model.eval()
    pop_t = torch.tensor(pop_z, dtype=torch.float32, device=device).unsqueeze(0)  # [1,V]
    results = {}

    for lam in lambdas:
        hits = 0
        total = 0

        for i in range(0, len(X_val), 64):
            xb_np = X_val[i:i+64]
            tb_np = T_val[i:i+64]
            inst_batch = installed_sets[i:i+64]

            xb = torch.from_numpy(xb_np).long().to(device)
            B, L = xb.shape

            h_all = model.forward_hidden(xb)
            h_last = h_all[:, L-1, :]
            logits = model.logits_from_hidden(h_last)  # [B,V]
            logits[:, 0] = -1e9

            scores = lam * logits + (1.0 - lam) * pop_t
            scores[:, 0] = -1e9

            topk = torch.topk(scores, k=candidate_topk, dim=1).indices.cpu().numpy()

            for r in range(B):
                target = int(tb_np[r])
                installed = inst_batch[r]

                recs = []
                for item in topk[r]:
                    it = int(item)
                    if it in installed:
                        continue
                    recs.append(it)
                    if len(recs) == recs_k:
                        break

                if target in recs:
                    hits += 1
                total += 1

        results[lam] = hits / max(total, 1)

    best_lam = max(results, key=lambda k: results[k])
    return results, best_lam, results[best_lam]

def train_one_epoch(model, dl, opt, ce, device, logit_chunk=256, grad_clip=1.0,
                    reg_lambda=0.0, glove_ref=None):
    model.train()
    total_loss = 0.0
    steps = 0
    t0 = time.time()

    for x, y in dl:
        x = x.to(device)
        y = y.to(device)

        h_all = model.forward_hidden(x)  # [B,L,H]
        mask = (y != 0)
        if mask.sum() == 0:
            continue

        h2 = h_all[mask]  # [N,H]
        y2 = y[mask]      # [N]

        loss_sum = 0.0
        cnt = 0
        for s in range(0, h2.size(0), logit_chunk):
            e = s + logit_chunk
            logits_c = model.logits_from_hidden(h2[s:e])  # [c,V]
            loss_sum = loss_sum + ce(logits_c, y2[s:e])
            cnt += 1
        loss = loss_sum / cnt

        if reg_lambda > 0.0 and glove_ref is not None:
            w = model.item_emb.weight
            loss_reg = (w[1:] - glove_ref[1:]).pow(2).mean()
            loss = loss + reg_lambda * loss_reg

        opt.zero_grad()
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), grad_clip)
        opt.step()

        steps += 1
        total_loss += float(loss.item())

        if steps % 200 == 0:
            print(f"  step {steps:>5} | avg_loss {total_loss/steps:.4f} | elapsed {int(time.time()-t0)}s")

    return total_loss / max(steps, 1)

def main():
    import sys
    from pathlib import Path
    project_root = Path(__file__).parent.parent.parent.parent
    if str(project_root) not in sys.path:
        sys.path.insert(0, str(project_root))
    from config import PROCESSED_CACHE_IDX, PROCESSED_VOCAB, EMB_GLOVE, MODEL_GRU_GLOVE_HYBRID
    
    ap = argparse.ArgumentParser()
    ap.add_argument("--cache", default=str(PROCESSED_CACHE_IDX))
    ap.add_argument("--vocab", default=str(PROCESSED_VOCAB))
    ap.add_argument("--glove_emb", default=str(EMB_GLOVE))
    ap.add_argument("--out_ckpt", default=str(MODEL_GRU_GLOVE_HYBRID))

    ap.add_argument("--device", default="cpu")
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--train_users", type=int, default=100_000)
    ap.add_argument("--val_users", type=int, default=5_000)
    ap.add_argument("--max_len", type=int, default=80)

    ap.add_argument("--emb_dim", type=int, default=64)
    ap.add_argument("--hidden_dim", type=int, default=128)
    ap.add_argument("--batch_size", type=int, default=8)
    ap.add_argument("--epochs", type=int, default=3)

    ap.add_argument("--lr", type=float, default=1e-3)
    ap.add_argument("--weight_decay", type=float, default=1e-4)
    ap.add_argument("--grad_clip", type=float, default=1.0)
    ap.add_argument("--logit_chunk", type=int, default=256)

    ap.add_argument("--reg_lambda", type=float, default=0.05)      # ✅ نگه داشتن ساختار GloVe
    ap.add_argument("--freeze_emb_epochs", type=int, default=1)    # ✅ اول کمی GRU یاد بگیره

    ap.add_argument("--candidate_topk", type=int, default=200)
    ap.add_argument("--recs_k", type=int, default=10)
    ap.add_argument("--lambdas", default="0.0,0.5,0.7,0.8,0.9,1.0")
    args = ap.parse_args()

    torch.manual_seed(args.seed)
    np.random.seed(args.seed)
    device = args.device

    data = np.load(args.cache, allow_pickle=False)
    offsets = data["offsets"]
    apps_flat = data["apps_flat"]
    n_users = len(offsets) - 1

    vocab = np.load(args.vocab, allow_pickle=False)
    n_items = int(vocab["app_idx"].max()) + 1

    glove = np.load(args.glove_emb, allow_pickle=False)["emb"].astype(np.float32)
    if glove.shape[0] != n_items:
        raise ValueError(f"glove n_items mismatch: glove={glove.shape[0]} vs vocab={n_items}")
    if glove.shape[1] != args.emb_dim:
        raise ValueError(f"glove dim mismatch: glove_dim={glove.shape[1]} vs emb_dim={args.emb_dim}")

    train_users, val_users = build_train_val_users(n_users, args.seed, args.train_users, args.val_users)

    print("n_users:", n_users)
    print("n_items:", n_items)
    print("Train users:", len(train_users), "| Val users:", len(val_users))
    print("Params:",
          f"max_len={args.max_len}, batch={args.batch_size}, emb={args.emb_dim}, hidden={args.hidden_dim}, "
          f"epochs={args.epochs}, chunk={args.logit_chunk}, reg={args.reg_lambda}, freeze_emb_epochs={args.freeze_emb_epochs}")

    pop_counts = compute_popularity_from_users(offsets, apps_flat, train_users, n_items)
    pop_z = zscore_popularity(pop_counts)

    X_val, T_val, installed_sets = make_val_examples(offsets, apps_flat, val_users, max_len=args.max_len)
    print("Val examples (filtered short):", len(X_val))

    ds_train = UserSeqDataset(offsets, apps_flat, train_users, max_len=args.max_len)
    dl_train = DataLoader(ds_train, batch_size=args.batch_size, shuffle=True, num_workers=0, collate_fn=collate_fn)

    model = GRUHybrid(n_items=n_items, emb_dim=args.emb_dim, hidden_dim=args.hidden_dim).to(device)

    with torch.no_grad():
        model.item_emb.weight.copy_(torch.from_numpy(glove))
        model.item_emb.weight[0].zero_()

    glove_ref = torch.from_numpy(glove).to(torch.float32).to(device)

    opt = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=args.weight_decay)
    ce = nn.CrossEntropyLoss()

    lambdas = [float(x) for x in args.lambdas.split(",")]

    best_hit = -1.0
    best_info = None

    for ep in range(1, args.epochs + 1):
        if ep <= args.freeze_emb_epochs:
            model.item_emb.weight.requires_grad_(False)
        else:
            model.item_emb.weight.requires_grad_(True)

        print(f"\n=== Epoch {ep}/{args.epochs} ===")
        t0 = time.time()
        avg_loss = train_one_epoch(
            model, dl_train, opt, ce, device,
            logit_chunk=args.logit_chunk,
            grad_clip=args.grad_clip,
            reg_lambda=args.reg_lambda,
            glove_ref=glove_ref
        )
        print(f"Epoch {ep} done | avg_loss={avg_loss:.4f} | time={int(time.time()-t0)}s")

        results, best_lam, best_val_hit = eval_hit10_grid(
            model, X_val, T_val, installed_sets, pop_z,
            device=device,
            lambdas=lambdas,
            candidate_topk=args.candidate_topk,
            recs_k=args.recs_k
        )

        print("Val Hit@10 by lambda:")
        for lam in sorted(results.keys()):
            print(f"  lambda={lam:.1f} -> {results[lam]:.4f}")
        print(f"BEST lambda={best_lam} | BEST val_hit@10={best_val_hit:.4f}")

        if best_val_hit > best_hit:
            best_hit = best_val_hit
            best_info = (ep, best_lam, best_val_hit)
            os.makedirs(os.path.dirname(args.out_ckpt), exist_ok=True)
            torch.save({
                "state_dict": model.state_dict(),
                "n_items": n_items,
                "max_len": args.max_len,
                "emb_dim": args.emb_dim,
                "hidden_dim": args.hidden_dim,
                "best_lambda": float(best_lam),
                "best_val_hit10": float(best_val_hit),
                "seed": args.seed,
                "train_users_n": len(train_users),
                "val_users_n": len(val_users),
                "glove_path": args.glove_emb,
            }, args.out_ckpt)
            print("Saved BEST checkpoint ->", args.out_ckpt)

    print("\nDONE.")
    if best_info:
        print(f"Best was: epoch={best_info[0]} | lambda={best_info[1]} | hit@10={best_info[2]:.4f}")

if __name__ == "__main__":
    main()
