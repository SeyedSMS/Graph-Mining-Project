import os
import argparse
import numpy as np
import torch
import torch.nn as nn

class GloVe(nn.Module):
    def __init__(self, n_items, dim):
        super().__init__()
        self.w = nn.Embedding(n_items, dim)
        self.wc = nn.Embedding(n_items, dim)
        self.b = nn.Embedding(n_items, 1)
        self.bc = nn.Embedding(n_items, 1)

        nn.init.uniform_(self.w.weight, -0.5/dim, 0.5/dim)
        nn.init.uniform_(self.wc.weight, -0.5/dim, 0.5/dim)
        nn.init.zeros_(self.b.weight)
        nn.init.zeros_(self.bc.weight)

    def forward(self, i, j):
        wi = self.w(i)
        wj = self.wc(j)
        bi = self.b(i).squeeze(-1)
        bj = self.bc(j).squeeze(-1)
        return (wi * wj).sum(dim=1) + bi + bj

def glove_weight(x, x_max, alpha):
    w = (x / x_max) ** alpha
    return torch.clamp(w, max=1.0)

@torch.no_grad()
def save_embeddings(model, out_npz, dim):
    emb = (model.w.weight + model.wc.weight).cpu().numpy().astype(np.float32)
    norm = np.linalg.norm(emb, axis=1, keepdims=True) + 1e-12
    emb = emb / norm
    os.makedirs(os.path.dirname(out_npz), exist_ok=True)
    np.savez_compressed(out_npz, emb=emb, dim=np.int32(dim))

def main():
    import sys
    from pathlib import Path
    project_root = Path(__file__).parent.parent.parent.parent
    if str(project_root) not in sys.path:
        sys.path.insert(0, str(project_root))
    from config import PROCESSED_COOC_PAIRS, EMB_GLOVE
    
    ap = argparse.ArgumentParser()
    ap.add_argument("--pairs_npz", default=str(PROCESSED_COOC_PAIRS))
    ap.add_argument("--out_npz", default=str(EMB_GLOVE))
    ap.add_argument("--dim", type=int, default=64)
    ap.add_argument("--epochs", type=int, default=10)
    ap.add_argument("--lr", type=float, default=2e-3)          # ✅ lower + stable
    ap.add_argument("--batch_size", type=int, default=131072)  # ✅ smaller batch often helps on CPU
    ap.add_argument("--min_count", type=int, default=3)
    ap.add_argument("--max_pairs", type=int, default=2_000_000)
    ap.add_argument("--x_max", type=float, default=100.0)
    ap.add_argument("--alpha", type=float, default=0.75)
    ap.add_argument("--weight_decay", type=float, default=1e-6)
    ap.add_argument("--grad_clip", type=float, default=5.0)
    ap.add_argument("--device", default="cpu")
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--val_frac", type=float, default=0.01)    # ✅ small validation split
    ap.add_argument("--patience", type=int, default=2)         # ✅ early stop
    args = ap.parse_args()

    np.random.seed(args.seed)
    torch.manual_seed(args.seed)

    data = np.load(args.pairs_npz, allow_pickle=False)
    src = data["src"].astype(np.int64)
    dst = data["dst"].astype(np.int64)
    cnt = data["count"].astype(np.float32)
    n_items = int(data["n_items"])

    m = cnt >= args.min_count
    src, dst, cnt = src[m], dst[m], cnt[m]

    if args.max_pairs is not None and len(cnt) > args.max_pairs:
        idx = np.argpartition(cnt, -args.max_pairs)[-args.max_pairs:]
        src, dst, cnt = src[idx], dst[idx], cnt[idx]

    n = len(cnt)
    print("n_items:", n_items)
    print("pairs used:", n)
    print("dim:", args.dim, "epochs:", args.epochs, "batch:", args.batch_size, "device:", args.device)

    # split train/val for monitoring
    perm = np.random.permutation(n)
    src, dst, cnt = src[perm], dst[perm], cnt[perm]

    val_n = int(n * args.val_frac)
    val_n = max(10_000, val_n) if n >= 200_000 else max(1000, val_n)
    val_n = min(val_n, n // 5)

    v_src, v_dst, v_cnt = src[:val_n], dst[:val_n], cnt[:val_n]
    t_src, t_dst, t_cnt = src[val_n:], dst[val_n:], cnt[val_n:]

    v_i = torch.from_numpy(v_src).long().to(args.device)
    v_j = torch.from_numpy(v_dst).long().to(args.device)
    v_x = torch.from_numpy(v_cnt).float().to(args.device)
    v_lx = torch.log(v_x + 1e-8)

    model = GloVe(n_items=n_items, dim=args.dim).to(args.device)

    opt = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=args.weight_decay)
    sched = torch.optim.lr_scheduler.ReduceLROnPlateau(opt, mode="min", factor=0.5, patience=1)

    best_val = float("inf")
    bad = 0

    for ep in range(1, args.epochs + 1):
        # shuffle each epoch
        p = np.random.permutation(len(t_cnt))
        src_e = t_src[p]
        dst_e = t_dst[p]
        cnt_e = t_cnt[p]

        i_t = torch.from_numpy(src_e).long().to(args.device)
        j_t = torch.from_numpy(dst_e).long().to(args.device)
        x_t = torch.from_numpy(cnt_e).float().to(args.device)
        lx_t = torch.log(x_t + 1e-8)

        model.train()
        total = 0.0
        seen = 0

        for s in range(0, len(cnt_e), args.batch_size):
            e = min(s + args.batch_size, len(cnt_e))
            ii = i_t[s:e]
            jj = j_t[s:e]
            xx = x_t[s:e]
            lx = lx_t[s:e]

            pred = model(ii, jj)
            w = glove_weight(xx, args.x_max, args.alpha)
            loss = (w * (pred - lx) ** 2).mean()

            opt.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), args.grad_clip)
            opt.step()

            total += float(loss.item()) * (e - s)
            seen += (e - s)

        train_loss = total / max(seen, 1)

        # ---- validation loss ----
        model.eval()
        with torch.no_grad():
            pred_v = model(v_i, v_j)
            w_v = glove_weight(v_x, args.x_max, args.alpha)
            val_loss = float((w_v * (pred_v - v_lx) ** 2).mean().item())

        lr_now = opt.param_groups[0]["lr"]
        print(f"epoch {ep}/{args.epochs} | train_loss {train_loss:.6f} | val_loss {val_loss:.6f} | lr {lr_now:.2e}")

        sched.step(val_loss)

        if val_loss < best_val - 1e-5:
            best_val = val_loss
            bad = 0
            save_embeddings(model, args.out_npz, args.dim)
            print("  saved best ->", args.out_npz)
        else:
            bad += 1
            if bad >= args.patience:
                print("Early stopping.")
                break

    print("Best val_loss:", best_val)

if __name__ == "__main__":
    main()
