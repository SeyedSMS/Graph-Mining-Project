"""
Configuration file for managing all paths and settings
"""
import os
from pathlib import Path

# Root directory of the project
PROJECT_ROOT = Path(__file__).parent.parent
SRC_ROOT = Path(__file__).parent

# Data directories
DATA_DIR = SRC_ROOT / "data"
RAW_DATA_DIR = DATA_DIR / "raw"
PROCESSED_DATA_DIR = DATA_DIR / "processed"
EMBEDDINGS_DIR = DATA_DIR / "embeddings"
SPLITS_DIR = DATA_DIR / "splits"

# Models directory
MODELS_DIR = SRC_ROOT / "models"

# Raw data files
RAW_INSTALLED_APPS = RAW_DATA_DIR / "installed_apps.csv"
RAW_RELATED_APPS = RAW_DATA_DIR / "related_apps.csv"

# Processed data files
PROCESSED_CACHE = PROCESSED_DATA_DIR / "installed_cache.npz"
PROCESSED_CACHE_IDX = PROCESSED_DATA_DIR / "installed_cache_idx.npz"
PROCESSED_VOCAB = PROCESSED_DATA_DIR / "app_vocab.npz"
PROCESSED_COOC_PAIRS = PROCESSED_DATA_DIR / "cooc_window_pairs.npz"
PROCESSED_ALL_APPS = PROCESSED_DATA_DIR / "all_apps.npy"
PROCESSED_NEG_PROBS = PROCESSED_DATA_DIR / "neg_probs.npy"
PROCESSED_TRAIN_POS_PARTS = PROCESSED_DATA_DIR / "train_pos_parts"

# Embedding files
EMB_GLOVE = EMBEDDINGS_DIR / "app_emb_glove_best.npz"
EMB_GNN_APP = EMBEDDINGS_DIR / "app_emb_gnn.npy"
EMB_GNN_USER = EMBEDDINGS_DIR / "user_emb_gnn.npy"

# Split files
SPLIT_TRAIN_USERS = SPLITS_DIR / "train_users.npy"
SPLIT_VAL_USERS = SPLITS_DIR / "val_users.npy"

# Model files
MODEL_GRU4REC_TINY = MODELS_DIR / "gru4rec_tiny_test.pt"
MODEL_GRU4REC_100K = MODELS_DIR / "gru4rec_100k_best.pt"
MODEL_GRU4REC_GNN = MODELS_DIR / "gru4rec_gnn_items_best.pt"
MODEL_GRU_GLOVE_HYBRID = MODELS_DIR / "gru_glove_hybrid_best.pt"
MODEL_LIGHTGCN = MODELS_DIR / "lightgcn_ua_aa_nograd.pt"
MODEL_A_NORM = MODELS_DIR / "A_norm.pt"
MODEL_A_NORM_UA_AA = MODELS_DIR / "A_norm_ua_aa.pt"

# GNN Hyperparameters - Improved Configuration
GNN_CONFIG = {
    # Model architecture - Advanced
    "emb_dim": 64,
    "num_layers": 3,  # Increased from 2 for better representation learning
    "dropout": 0.1,  # Small dropout for regularization
    "init_method": "xavier_uniform",  # 'xavier_uniform', 'he_normal', 'normal'
    "use_residual": True,  # Enable residual connections
    "use_layer_weights": True,  # Learn layer combination weights
    "use_attention": False,  # Enable attention mechanism for layer combination (experimental)
    "attention_dim": 32,  # Dimension for attention mechanism

    # Training - Improved
    "learning_rate": 1e-3,
    "weight_decay": 1e-4,
    "batch_size": 4096,
    "epochs": 15,  # Increased for curriculum learning
    "grad_clip": 1.0,
    "reg": 1e-4,

    # Curriculum Learning
    "use_curriculum": True,
    "curriculum_epochs": [5, 8, 15],  # Epochs to increase layer depth
    "curriculum_layers": [1, 2, 3],   # Corresponding layer depths
    "curriculum_alpha_start": 0.8,    # Start with shallow layers
    "curriculum_alpha_end": 0.2,      # End with full model

    # Learning rate scheduling - Enhanced
    "use_lr_scheduler": True,
    "lr_scheduler": "cosine",  # Better for curriculum learning
    "lr_patience": 2,
    "lr_factor": 0.5,
    "lr_min": 1e-5,
    "warmup_epochs": 2,  # Warmup period

    # Early stopping - Improved
    "use_early_stopping": True,
    "early_stop_patience": 4,
    "early_stop_metric": "ndcg10",  # Better metric than hit@10

    # Negative sampling - Enhanced
    "negative_sampling_power": 0.75,
    "negative_sampling_temperature": 1.0,
    "min_count_threshold": 1,
    "num_negatives": 1,  # Single negative per positive (simpler but effective)

    # Recency weighting - Improved
    "recency_gamma": 0.8,  # Adjusted for better temporal weighting
    "recency_decay": "exponential",

    # Graph construction - Enhanced
    "alpha_aa": 0.5,  # Reduced AA weight for better UA focus
    "beta_index": 0.5,  # Reduced index weighting
    "use_log_installs": True,
    "normalization_method": "symmetric_clipped",  # 'symmetric', 'symmetric_clipped', 'rw_symmetric', 'row', 'column'
    "normalization_epsilon": 1e-8,

    # Loss function - Improved
    "loss_temperature": 0.1,  # Sharper loss for better ranking
    "loss_margin": 0.0,
    "use_weighted_bpr": True,

    # Validation - Enhanced
    "val_batch_size": 64,
    "val_topk": [10, 20, 50],
    "val_users_n": 10000,  # More validation users
    "val_negatives": 100,  # More negative samples for accurate evaluation

    # Model Ensembling (for improved stability and performance)
    "use_ensembling": False,  # Enable model ensembling during validation
    "ensemble_size": 3,  # Number of models in ensemble
    "ensemble_seeds": [42, 123, 456],  # Random seeds for ensemble models
}

# Create directories if they don't exist
for dir_path in [RAW_DATA_DIR, PROCESSED_DATA_DIR, EMBEDDINGS_DIR, SPLITS_DIR, MODELS_DIR]:
    dir_path.mkdir(parents=True, exist_ok=True)

