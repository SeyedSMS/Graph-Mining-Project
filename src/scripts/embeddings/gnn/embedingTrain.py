import os
import time
from glob import glob
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F

# Add project root to path for imports
project_root = Path(__file__).parent.parent.parent.parent
if str(project_root) not in sys.path:
    sys.path.insert(0, str(project_root))

from config import (
    PROCESSED_TRAIN_POS_PARTS, PROCESSED_NEG_PROBS, PROCESSED_ALL_APPS,
    MODEL_A_NORM_UA_AA, MODEL_LIGHTGCN, EMB_GNN_USER, EMB_GNN_APP,
    SPLIT_VAL_USERS, PROCESSED_CACHE_IDX, GNN_CONFIG
)


# ------------------ Enhanced Validation Metrics with Ensembling ------------------
@torch.no_grad()
def compute_metrics(model, A_norm, val_data, device, topk_list=[10, 20, 50], ensemble_models=None):
    """Enhanced computation of multiple metrics for validation set with optional ensembling"""
    model.eval()

    if ensemble_models is not None:
        # Ensemble prediction: average embeddings from multiple models
        all_user_embs = []
        all_item_embs = []

        for ens_model in ensemble_models:
            ens_model.eval()
            E_final = ens_model.propagate(A_norm)
            E_user, E_item = ens_model.split_user_item(E_final)
            all_user_embs.append(E_user)
            all_item_embs.append(E_item)

        # Average embeddings across ensemble
        E_user = torch.stack(all_user_embs, dim=0).mean(dim=0)
        E_item = torch.stack(all_item_embs, dim=0).mean(dim=0)
    else:
        # Single model prediction
        E_final = model.propagate(A_norm)
        E_user, E_item = model.split_user_item(E_final)

    hits = {k: 0 for k in topk_list}
    ndcgs = {k: 0 for k in topk_list}
    precisions = {k: 0 for k in topk_list}
    recalls = {k: 0 for k in topk_list}
    mrrs = {k: 0 for k in topk_list}  # Mean Reciprocal Rank
    maps = {k: 0 for k in topk_list}  # Mean Average Precision

    total = 0
    total_pos_items = 0

    for u_idx, pos_items, neg_items in val_data:
        u_emb = E_user[u_idx:u_idx+1]  # [1, emb_dim]

        # همه candidate items (positive + negatives)
        all_items = torch.cat([pos_items, neg_items], dim=0).to(device)  # [1+num_neg]
        item_embs = E_item[all_items]  # [1+num_neg, emb_dim]

        # محاسبه scores
        scores = (u_emb * item_embs).sum(dim=1)  # [1+num_neg]

        # رتبه‌بندی
        _, indices = torch.sort(scores, descending=True)
        ranked_list = all_items[indices].cpu().numpy()

        # پیدا کردن position of positive item
        pos_item = pos_items[0].item()
        try:
            pos_rank = np.where(ranked_list == pos_item)[0][0] + 1  # 1-indexed
        except IndexError:
            pos_rank = len(ranked_list) + 1  # Not found

        # محاسبه metrics برای هر k
        for k in topk_list:
            topk_items = ranked_list[:k]

            # Hit@K
            if pos_item in topk_items:
                hits[k] += 1

                # NDCG@K
                ndcg = 1.0 / np.log2(pos_rank + 1)
                ndcgs[k] += ndcg

                # Precision@K (binary relevance)
                precisions[k] += 1.0 / k

                # Recall@K (since we have 1 positive, recall = precision for binary case)
                recalls[k] += 1.0

                # AP@K (Average Precision)
                relevant_positions = [i+1 for i, item in enumerate(topk_items) if item == pos_item]
                if relevant_positions:
                    ap = sum([1.0 / pos for pos in relevant_positions]) / len(relevant_positions)
                    maps[k] += ap

            # MRR@K (Mean Reciprocal Rank)
            if pos_rank <= k:
                mrrs[k] += 1.0 / pos_rank

        total += 1
        total_pos_items += 1  # Assuming 1 positive per user

    # Normalize by total number of users
    results = {}
    for k in topk_list:
        results[f"hit{k}"] = hits[k] / max(total, 1)
        results[f"ndcg{k}"] = ndcgs[k] / max(total, 1)
        results[f"precision{k}"] = precisions[k] / max(total, 1)
        results[f"recall{k}"] = recalls[k] / max(total, 1)
        results[f"mrr{k}"] = mrrs[k] / max(total, 1)
        results[f"map{k}"] = maps[k] / max(total, 1)

    return results


def prepare_val_data(val_users, cache_path, num_neg=100, neg_sampling_temp=1.0):
    """Enhanced validation data preparation with better negative sampling"""
    data = np.load(cache_path, allow_pickle=False)
    offsets = data["offsets"]
    apps_flat = data["apps_flat"]

    # Compute item popularity for popularity-based negative sampling
    unique_items, item_counts = np.unique(apps_flat, return_counts=True)
    item_popularity = np.zeros(np.max(unique_items) + 1, dtype=np.float32)
    item_popularity[unique_items] = item_counts

    # Create popularity-based sampling probabilities (softer than uniform)
    if neg_sampling_temp > 0:
        pop_probs = item_popularity ** (1.0 / neg_sampling_temp)
        pop_probs = pop_probs / pop_probs.sum()
    else:
        pop_probs = None

    val_list = []
    max_users = min(len(val_users), 2000)  # Allow more validation users

    for u in val_users[:max_users]:
        s, e = offsets[u], offsets[u + 1]
        seq = apps_flat[s:e]
        if len(seq) < 2:
            continue

        # آخرین item به عنوان positive
        pos_item = int(seq[-1])

        # Enhanced negative sampling: exclude items from user's history
        user_history = set(seq[:-1])  # All items except the positive one
        all_candidates = np.arange(1, len(item_popularity))

        # Remove items from user's history
        neg_candidates = np.setdiff1d(all_candidates, list(user_history), assume_unique=False)

        if len(neg_candidates) < num_neg:
            continue

        # Popularity-based negative sampling (sample from less popular items)
        if pop_probs is not None and len(neg_candidates) >= num_neg:
            candidate_probs = pop_probs[neg_candidates]
            candidate_probs = candidate_probs / candidate_probs.sum()

            # Use temperature-scaled sampling to prefer less popular items
            neg_items = np.random.choice(
                neg_candidates, size=num_neg, replace=False, p=candidate_probs
            )
        else:
            neg_items = np.random.choice(neg_candidates, size=num_neg, replace=False)

        val_list.append((
            int(u),
            torch.tensor([pos_item], dtype=torch.long),
            torch.tensor(neg_items, dtype=torch.long)
        ))

    print(f"Prepared validation data: {len(val_list)} samples, {num_neg} negatives each", flush=True)
    return val_list


# ------------------ DataLoader ------------------
class BPRDataLoader:
    def __init__(self, parts_dir, neg_probs_path, batch_size=8192, device="cpu", shuffle=True):
        self.parts = sorted(glob(os.path.join(parts_dir, "*.parquet")))
        self.batch_size = batch_size
        self.device = device
        self.shuffle = shuffle
        self.neg_probs = np.load(neg_probs_path)
        self.num_apps = len(self.neg_probs)

    def __iter__(self):
        for part in self.parts:
            df = pd.read_parquet(part, columns=["u", "pos", "w"])
            if self.shuffle:
                df = df.sample(frac=1.0)

            u = df["u"].values
            pos = df["pos"].values
            w = df["w"].values

            n = len(df)
            for i in range(0, n, self.batch_size):
                u_b = u[i : i + self.batch_size]
                pos_b = pos[i : i + self.batch_size]
                w_b = w[i : i + self.batch_size]

                neg_b = np.random.choice(self.num_apps, size=len(u_b), p=self.neg_probs)

                yield (
                    torch.tensor(u_b, dtype=torch.long, device=self.device),
                    torch.tensor(pos_b, dtype=torch.long, device=self.device),
                    torch.tensor(neg_b, dtype=torch.long, device=self.device),
                    torch.tensor(w_b, dtype=torch.float32, device=self.device),
                )


# ------------------ Advanced LightGCN with Attention ------------------
class LightGCN(nn.Module):
    def __init__(self, num_users, num_items, emb_dim=64, num_layers=2, dropout=0.0,
                 init_method="xavier_uniform", use_residual=True, use_layer_weights=True,
                 use_attention=False, attention_dim=32):
        super().__init__()
        self.num_users = num_users
        self.num_items = num_items
        self.N = num_users + num_items
        self.num_layers = num_layers
        self.dropout = dropout
        self.use_residual = use_residual and num_layers > 1
        self.use_layer_weights = use_layer_weights and num_layers > 1
        self.use_attention = use_attention

        self.emb = nn.Embedding(self.N, emb_dim)

        # Layer weights for combining different propagation layers
        if self.use_layer_weights:
            self.layer_weights = nn.Parameter(torch.ones(num_layers + 1) / (num_layers + 1))
        else:
            self.layer_weights = None

        # Attention mechanism for layer combination
        if self.use_attention:
            self.attention_dim = attention_dim
            self.attention_query = nn.Linear(emb_dim, attention_dim)
            self.attention_key = nn.Linear(emb_dim, attention_dim)
            self.layer_norm = nn.LayerNorm(emb_dim)

        # Initialization
        if init_method == "xavier_uniform":
            nn.init.xavier_uniform_(self.emb.weight)
        elif init_method == "xavier_normal":
            nn.init.xavier_normal_(self.emb.weight)
        elif init_method == "he_normal":
            nn.init.kaiming_normal_(self.emb.weight, mode='fan_out', nonlinearity='relu')
        elif init_method == "normal":
            nn.init.normal_(self.emb.weight, std=0.1)
        else:
            nn.init.normal_(self.emb.weight, std=0.1)

    def propagate(self, A_norm):
        E = self.emb.weight
        outs = [E]

        for layer in range(self.num_layers):
            # Graph convolution
            E_next = torch.sparse.mm(A_norm, E)

            # Residual connection
            if self.use_residual and layer > 0:
                E_next = E_next + E  # Residual: E_next = A@E + E

            # Layer normalization
            if hasattr(self, 'layer_norm'):
                E_next = self.layer_norm(E_next)

            # Dropout
            if self.dropout > 0:
                E_next = F.dropout(E_next, p=self.dropout, training=self.training)

            outs.append(E_next)
            E = E_next

        # Combine layers with attention or weighted combination
        if self.use_attention:
            E_final = self._attention_combine(outs)
        elif self.use_layer_weights:
            # Weighted combination of all layers
            E_final = torch.stack(outs, dim=0)  # [num_layers+1, N, emb_dim]
            weights = F.softmax(self.layer_weights, dim=0)  # [num_layers+1]
            E_final = (E_final * weights.view(-1, 1, 1)).sum(dim=0)
        else:
            # Simple mean aggregation (original LightGCN)
            E_final = torch.stack(outs, dim=0).mean(dim=0)

        return E_final

    def _attention_combine(self, layer_outputs):
        """Combine layer outputs using attention mechanism"""
        # layer_outputs: List of [N, emb_dim] tensors, length = num_layers + 1

        # Stack for attention computation: [num_layers+1, N, emb_dim]
        stacked = torch.stack(layer_outputs, dim=0)

        # Compute attention scores
        queries = self.attention_query(stacked)  # [num_layers+1, N, attention_dim]
        keys = self.attention_key(stacked)    # [num_layers+1, N, attention_dim]

        # Attention weights: [num_layers+1, N, num_layers+1]
        attention_weights = torch.matmul(queries, keys.transpose(-2, -1)) / (self.attention_dim ** 0.5)

        # Apply softmax along the layer dimension
        attention_weights = F.softmax(attention_weights, dim=-1)  # [num_layers+1, N, num_layers+1]

        # Apply attention: [num_layers+1, N, emb_dim] -> [N, emb_dim]
        E_final = torch.matmul(attention_weights.mean(dim=0).transpose(0, 1), stacked.transpose(0, 1)).squeeze(1)

        return E_final

    def split_user_item(self, E_final):
        E_user = E_final[: self.num_users]
        E_item = E_final[self.num_users :]
        return E_user, E_item


def bpr_loss(u_emb, pos_emb, neg_emb, w=None, temperature=1.0, margin=0.0, use_weighted=True):
    pos_scores = (u_emb * pos_emb).sum(dim=1) / temperature
    neg_scores = (u_emb * neg_emb).sum(dim=1) / temperature
    loss = -F.logsigmoid(pos_scores - neg_scores - margin)
    if use_weighted and w is not None:
        loss = loss * w
    return loss.mean()


# ------------------ Improved Training with Curriculum Learning ------------------
def train_one_epoch(model, A_norm, loader, opt, reg=1e-4, max_steps=None, log_every=200,
                   grad_clip=1.0, loss_temperature=1.0, loss_margin=0.0, use_weighted_bpr=True,
                   curriculum_layer=None, curriculum_alpha=1.0):
    model.train()

    # ✅ Improved propagation with curriculum learning
    t0 = time.time()
    with torch.no_grad():
        if curriculum_layer is not None:
            # Curriculum learning: use only first k layers
            E = model.emb.weight
            outs = [E]
            for layer in range(min(curriculum_layer, model.num_layers)):
                E_next = torch.sparse.mm(A_norm, E)
                if model.use_residual and layer > 0:
                    E_next = E_next + E
                if model.dropout > 0:
                    E_next = F.dropout(E_next, p=model.dropout, training=False)
                outs.append(E_next)
                E = E_next

            # Curriculum combination with alpha blending
            if model.use_layer_weights and len(outs) > 1:
                weights = F.softmax(model.layer_weights[:len(outs)], dim=0)
                E_final = torch.stack(outs, dim=0)
                E_curriculum = (E_final * weights.view(-1, 1, 1)).sum(dim=0)
            else:
                E_curriculum = torch.stack(outs, dim=0).mean(dim=0)

            # Blend with full model output
            E_full = model.propagate(A_norm)
            E_final = curriculum_alpha * E_curriculum + (1 - curriculum_alpha) * E_full
        else:
            E_final = model.propagate(A_norm)
    t_prop = time.time() - t0

    E_user, E_item = model.split_user_item(E_final)

    total_loss = 0.0
    steps = 0

    for u, pos, neg, w in loader:
        # embeddings از خروجی propagate (ثابت)
        u_emb = E_user[u]
        pos_emb = E_item[pos]
        neg_emb = E_item[neg]

        loss = bpr_loss(u_emb, pos_emb, neg_emb, w=w if use_weighted_bpr else None,
                       temperature=loss_temperature, margin=loss_margin, use_weighted=use_weighted_bpr)

        # Improved regularization: L2 on propagated embeddings + L2 on raw embeddings
        # This prevents overfitting on both learned and propagated representations
        propagated_l2 = (
            u_emb.pow(2).sum() + pos_emb.pow(2).sum() + neg_emb.pow(2).sum()
        ) / u.shape[0]

        raw_l2 = (
            model.emb(u).pow(2).sum()
            + model.emb(pos + model.num_users).pow(2).sum()
            + model.emb(neg + model.num_users).pow(2).sum()
        ) / u.shape[0]

        total_l2 = 0.7 * propagated_l2 + 0.3 * raw_l2  # Weighted combination
        loss = loss + reg * total_l2

        opt.zero_grad()
        loss.backward()

        # Gradient clipping
        if grad_clip > 0:
            torch.nn.utils.clip_grad_norm_(model.parameters(), grad_clip)

        opt.step()

        steps += 1
        total_loss += float(loss.item())

        if log_every and steps % log_every == 0:
            print(f"  step {steps} avg_loss {total_loss/steps:.4f} (prop_time={t_prop:.2f}s)", flush=True)

        if max_steps is not None and steps >= max_steps:
            break

    return total_loss / steps, t_prop


# ------------------ Extract embeddings (after training) ------------------
@torch.no_grad()
def extract_embeddings(model, A_norm, device="cpu"):
    model.eval()
    E_final = model.propagate(A_norm)
    E_user, E_item = model.split_user_item(E_final)
    return E_user.detach().cpu().numpy(), E_item.detach().cpu().numpy()


if __name__ == "__main__":
    # ---------- enhanced config از GNN_CONFIG ----------
    cfg = GNN_CONFIG
    device = "cuda" if torch.cuda.is_available() else "cpu"
    num_users = 1_000_000
    num_items = len(np.load(str(PROCESSED_ALL_APPS)))

    # Advanced architecture parameters
    emb_dim = cfg["emb_dim"]
    num_layers = cfg["num_layers"]
    dropout = cfg["dropout"]
    init_method = cfg["init_method"]
    use_residual = cfg["use_residual"]
    use_layer_weights = cfg["use_layer_weights"]
    use_attention = cfg["use_attention"]
    attention_dim = cfg["attention_dim"]

    # Enhanced training parameters
    epochs = cfg["epochs"]
    batch_size = cfg["batch_size"]
    lr = cfg["learning_rate"]
    weight_decay = cfg["weight_decay"]
    reg = cfg["reg"]
    grad_clip = cfg["grad_clip"]
    loss_temperature = cfg["loss_temperature"]
    loss_margin = cfg["loss_margin"]
    use_weighted_bpr = cfg["use_weighted_bpr"]

    # Curriculum learning parameters
    use_curriculum = cfg["use_curriculum"]
    curriculum_epochs = cfg["curriculum_epochs"]
    curriculum_layers = cfg["curriculum_layers"]
    curriculum_alpha_start = cfg["curriculum_alpha_start"]
    curriculum_alpha_end = cfg["curriculum_alpha_end"]

    # Enhanced early stopping and scheduling
    use_early_stopping = cfg["use_early_stopping"]
    early_stop_patience = cfg["early_stop_patience"]
    early_stop_metric = cfg["early_stop_metric"]
    use_lr_scheduler = cfg["use_lr_scheduler"]
    lr_scheduler_type = cfg["lr_scheduler"]
    lr_patience = cfg["lr_patience"]
    lr_factor = cfg["lr_factor"]
    lr_min = cfg["lr_min"]
    warmup_epochs = cfg["warmup_epochs"]

    val_topk = cfg["val_topk"]
    val_users_n = cfg["val_users_n"]
    val_negatives = cfg["val_negatives"]

    print("device:", device, "cuda_available:", torch.cuda.is_available(), flush=True)
    print("Config: emb_dim={}, num_layers={}, dropout={}, init={}".format(
        emb_dim, num_layers, dropout, init_method), flush=True)
    print("Training: lr={}, weight_decay={}, batch_size={}, epochs={}".format(
        lr, weight_decay, batch_size, epochs), flush=True)

    # ---------- load graph ----------
    print("loading", MODEL_A_NORM_UA_AA, "...", flush=True)
    A_norm = torch.load(str(MODEL_A_NORM_UA_AA), map_location=device).coalesce()
    print("A_norm loaded. nnz:", int(A_norm._nnz()), flush=True)

    # ---------- prepare validation data ----------
    val_data = None
    if use_early_stopping:
        print("Preparing validation data...", flush=True)
        val_users = np.load(str(SPLIT_VAL_USERS))[:val_users_n]
        val_data = prepare_val_data(val_users, str(PROCESSED_CACHE_IDX), num_neg=val_negatives)
        print("Validation samples:", len(val_data), flush=True)

    # ---------- loader/model ----------
    loader = BPRDataLoader(
        parts_dir=str(PROCESSED_TRAIN_POS_PARTS),
        neg_probs_path=str(PROCESSED_NEG_PROBS),
        batch_size=batch_size,
        device=device,
        shuffle=True,
    )

    model = LightGCN(
        num_users, num_items,
        emb_dim=emb_dim,
        num_layers=num_layers,
        dropout=dropout,
        init_method=init_method,
        use_residual=use_residual,
        use_layer_weights=use_layer_weights,
        use_attention=use_attention,
        attention_dim=attention_dim
    ).to(device)
    
    opt = torch.optim.Adam(model.parameters(), lr=lr, weight_decay=weight_decay)
    
    # Learning rate scheduler
    scheduler = None
    if use_lr_scheduler:
        if lr_scheduler_type == "reduce_on_plateau":
            scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
                opt, mode='max', factor=lr_factor, patience=lr_patience, min_lr=lr_min, verbose=True
            )
        elif lr_scheduler_type == "cosine":
            scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
                opt, T_max=epochs, eta_min=lr_min
            )
        elif lr_scheduler_type == "step":
            scheduler = torch.optim.lr_scheduler.StepLR(
                opt, step_size=lr_patience, gamma=lr_factor
            )

    # Early stopping
    best_metric = -1.0
    best_epoch = 0
    patience_counter = 0
    best_state = None

    # ---------- enhanced training with curriculum learning ----------
    for ep in range(1, epochs + 1):
        print(f"\nEpoch {ep}/{epochs}", flush=True)

        # Curriculum learning: determine current layer depth and alpha
        if use_curriculum and ep <= max(curriculum_epochs):
            # Find current curriculum stage
            current_stage = 0
            for i, epoch_threshold in enumerate(curriculum_epochs):
                if ep <= epoch_threshold:
                    current_stage = i
                    break

            curriculum_layer = curriculum_layers[current_stage]
            # Linear interpolation for alpha
            if len(curriculum_epochs) > 1:
                progress = (ep - 1) / (curriculum_epochs[-1] - 1)
                curriculum_alpha = curriculum_alpha_start + progress * (curriculum_alpha_end - curriculum_alpha_start)
            else:
                curriculum_alpha = curriculum_alpha_start

            print(f"  Curriculum: layer_depth={curriculum_layer}, alpha={curriculum_alpha:.2f}", flush=True)
        else:
            curriculum_layer = None
            curriculum_alpha = 1.0

        # Warmup learning rate
        if ep <= warmup_epochs:
            warmup_factor = ep / warmup_epochs
            for param_group in opt.param_groups:
                param_group['lr'] = lr * warmup_factor
            print(f"  Warmup: lr={opt.param_groups[0]['lr']:.2e}", flush=True)

        avg_loss, t_prop = train_one_epoch(
            model, A_norm, loader, opt,
            reg=reg,
            max_steps=None,  # train on all data
            log_every=200,
            grad_clip=grad_clip,
            loss_temperature=loss_temperature,
            loss_margin=loss_margin,
            use_weighted_bpr=use_weighted_bpr,
            curriculum_layer=curriculum_layer,
            curriculum_alpha=curriculum_alpha
        )
        print(f"Epoch {ep} done. avg_loss={avg_loss:.4f}  propagate_time={t_prop:.2f}s", flush=True)

        # Enhanced Validation
        if val_data is not None and len(val_data) > 0:
            metrics = compute_metrics(model, A_norm, val_data, device, topk_list=val_topk)
            print("Enhanced Validation metrics:", flush=True)
            for k in val_topk:
                print(f"  Hit@{k}: {metrics[f'hit{k}']:.4f}, NDCG@{k}: {metrics[f'ndcg{k}']:.4f}, "
                      f"Prec@{k}: {metrics[f'precision{k}']:.4f}, Rec@{k}: {metrics[f'recall{k}']:.4f}, "
                      f"MRR@{k}: {metrics[f'mrr{k}']:.4f}, MAP@{k}: {metrics[f'map{k}']:.4f}", flush=True)
            
            # Early stopping
            if use_early_stopping:
                current_metric = metrics[f"{early_stop_metric}{val_topk[0]}"]
                
                if current_metric > best_metric:
                    best_metric = current_metric
                    best_epoch = ep
                    patience_counter = 0
                    best_state = model.state_dict().copy()
                    print(f"  New best! Saving model...", flush=True)
                else:
                    patience_counter += 1
                    print(f"  No improvement. Patience: {patience_counter}/{early_stop_patience}", flush=True)
                
                if patience_counter >= early_stop_patience:
                    print(f"Early stopping at epoch {ep}. Best was epoch {best_epoch} with {early_stop_metric}={best_metric:.4f}", flush=True)
                    if best_state is not None:
                        model.load_state_dict(best_state)
                    break
            
            # Learning rate scheduling
            if scheduler is not None:
                if lr_scheduler_type == "reduce_on_plateau":
                    scheduler.step(metrics[f"hit{val_topk[0]}"])
                else:
                    scheduler.step()
                print(f"  Current LR: {opt.param_groups[0]['lr']:.2e}", flush=True)

    # ---------- save model ----------
    torch.save(model.state_dict(), str(MODEL_LIGHTGCN))
    print("saved", MODEL_LIGHTGCN, flush=True)

    # ---------- extract embeddings ----------
    print("extracting embeddings ...", flush=True)
    U_emb, I_emb = extract_embeddings(model, A_norm, device=device)

    np.save(str(EMB_GNN_USER), U_emb)
    np.save(str(EMB_GNN_APP), I_emb)

    print("saved", EMB_GNN_USER, "and", EMB_GNN_APP, flush=True)
    print("user_emb shape:", U_emb.shape, "app_emb shape:", I_emb.shape, flush=True)
