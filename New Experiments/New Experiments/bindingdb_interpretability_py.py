# -*- coding: utf-8 -*-
"""
"""

# ============================================================
# MULTI-SEED INTERPRETABILITY — SHAP + Attention
# BindingDB CrossAttn-VAE-GAN v4
# ============================================================

import os
import numpy as np
import pandas as pd
import torch
import matplotlib.pyplot as plt

# ============================================================
# Seeds
# ============================================================

SEEDS = [42, 123, 456, 789, 1337]

# ============================================================
# Paths
# ============================================================

DRIVE_MODEL_DIR = "/content/drive/MyDrive/DTI_VAEGAN_BindingDB_Results"

SAVE_DIR = "/content/drive/MyDrive/DTI_VAEGAN_BindingDB_Results/interpretability_results_all_seeds"

os.makedirs(SAVE_DIR, exist_ok=True)

print("Saving interpretability results to:", SAVE_DIR)

# ============================================================
# Run SHAP for one seed
# ============================================================

def run_interpretability_for_seed(seed, loader, sample_batch=None):

    print("\n" + "=" * 70)
    print(f"Running interpretability for SEED {seed}")
    print("=" * 70)

    # ========================================================
    # Correct BindingDB model path
    # ========================================================

    model_path = f"{DRIVE_MODEL_DIR}/seed_{seed}/best_model.pth"

    # ========================================================
    # Load model
    # ========================================================

    model, best_th = load_model(model_path)

    seed_save_dir = os.path.join(SAVE_DIR, f"seed_{seed}")
    os.makedirs(seed_save_dir, exist_ok=True)

    # ========================================================
    # Step 1 — Latent vectors
    # ========================================================

    print("\nStep 1: Extracting latent vectors...")

    z_all, labels, preds = extract_latent_vectors(
        model,
        loader,
        max_samples=500
    )

    print(f"Extracted latent shape: {z_all.shape}")

    # ========================================================
    # Step 2 — SHAP
    # ========================================================

    print("\nStep 2: Computing SHAP values...")

    shap_values, z_explain, y_explain = compute_shap_values(
        z_all,
        labels,
        model.classifier,
        n_background=100,
        n_explain=200
    )

    # ========================================================
    # Step 3 — SHAP plots
    # ========================================================

    print("\nStep 3: Saving SHAP plots...")

    plot_shap_bar(
        shap_values,
        save_path=os.path.join(
            seed_save_dir,
            f"shap_bar_seed{seed}.png"
        ),
        top_k=20
    )

    plot_shap_beeswarm(
        shap_values,
        z_explain,
        save_path=os.path.join(
            seed_save_dir,
            f"shap_beeswarm_seed{seed}.png"
        ),
        top_k=20
    )

    plot_shap_summary(
        shap_values,
        z_explain,
        y_explain,
        save_path=os.path.join(
            seed_save_dir,
            f"shap_comparison_seed{seed}.png"
        )
    )

    # ========================================================
    # Step 4 — Attention visualization
    # ========================================================

    print("\nStep 4: Attention visualization...")

    if sample_batch is not None:

        pos_samples = [
            i for i in range(len(sample_batch["label"]))
            if sample_batch["label"][i] == 1
        ]

        neg_samples = [
            i for i in range(len(sample_batch["label"]))
            if sample_batch["label"][i] == 0
        ]

        # ----------------------------------------------------
        # Positive interaction
        # ----------------------------------------------------

        if pos_samples:

            visualize_cross_attention(
                model,
                sample_batch,
                save_path=os.path.join(
                    seed_save_dir,
                    f"attention_interacting_seed{seed}.png"
                ),
                sample_idx=pos_samples[0]
            )

        # ----------------------------------------------------
        # Negative interaction
        # ----------------------------------------------------

        if neg_samples:

            visualize_cross_attention(
                model,
                sample_batch,
                save_path=os.path.join(
                    seed_save_dir,
                    f"attention_noninteracting_seed{seed}.png"
                ),
                sample_idx=neg_samples[0]
            )

    # ========================================================
    # Step 5 — SHAP report
    # ========================================================

    print("\nStep 5: Saving SHAP report...")

    mean_abs = np.abs(shap_values).mean(axis=0)
    mean_raw = shap_values.mean(axis=0)

    report_df = pd.DataFrame({
        "seed": seed,
        "latent_dim": np.arange(len(mean_abs)),
        "mean_abs_shap": mean_abs,
        "mean_shap": mean_raw
    })

    report_path = os.path.join(
        seed_save_dir,
        f"shap_report_seed{seed}.csv"
    )

    report_df.to_csv(report_path, index=False)

    print(f"Saved report: {report_path}")

    return {
        "seed": seed,
        "shap_values": shap_values,
        "z_explain": z_explain,
        "y_explain": y_explain,
        "report_df": report_df
    }

# ============================================================
# Run all seeds
# ============================================================

interp_loader, sample_batch = get_interp_loader()

all_seed_outputs = []
all_reports = []

for seed in SEEDS:

    output = run_interpretability_for_seed(
        seed=seed,
        loader=interp_loader,
        sample_batch=sample_batch
    )

    all_seed_outputs.append(output)
    all_reports.append(output["report_df"])

# ============================================================
# Aggregate SHAP across all seeds
# ============================================================

all_reports_df = pd.concat(all_reports, ignore_index=True)

summary_df = (
    all_reports_df
    .groupby("latent_dim")
    .agg(
        mean_abs_shap_mean=("mean_abs_shap", "mean"),
        mean_abs_shap_std=("mean_abs_shap", "std"),
        mean_shap_mean=("mean_shap", "mean"),
        mean_shap_std=("mean_shap", "std")
    )
    .reset_index()
)

summary_df = summary_df.sort_values(
    "mean_abs_shap_mean",
    ascending=False
)

summary_path = os.path.join(
    SAVE_DIR,
    "multi_seed_shap_summary.csv"
)

summary_df.to_csv(summary_path, index=False)

print("\n" + "=" * 70)
print("MULTI-SEED SHAP SUMMARY SAVED")
print(summary_path)
print("=" * 70)

# ============================================================
# Multi-seed SHAP bar plot
# ============================================================

top_k = 20

top_df = summary_df.head(top_k).iloc[::-1]

plt.figure(figsize=(10, 7))

plt.barh(
    range(top_k),
    top_df["mean_abs_shap_mean"],
    xerr=top_df["mean_abs_shap_std"],
    capsize=4
)

plt.yticks(
    range(top_k),
    [f"Latent dim {int(x)}" for x in top_df["latent_dim"]]
)

plt.xlabel("Mean |SHAP value| across 5 seeds")

plt.title(
    "Multi-seed SHAP Feature Importance\n"
    "CrossAttn-VAE-GAN on BindingDB"
)

plt.tight_layout()

mean_bar_path = os.path.join(
    SAVE_DIR,
    "multi_seed_mean_shap_bar.png"
)

plt.savefig(
    mean_bar_path,
    dpi=300,
    bbox_inches="tight"
)

plt.show()

print("Saved:", mean_bar_path)

# ============================================================
# Save top latent dimensions
# ============================================================

top_features_path = os.path.join(
    SAVE_DIR,
    "top_20_multi_seed_latent_features.csv"
)

summary_df.head(20).to_csv(
    top_features_path,
    index=False
)

print("Top 20 features saved:", top_features_path)

print("\n✅ Multi-seed interpretability finished.")

# ============================================================
# MULTI-SEED INTERPRETABILITY — SHAP + Attention
# BindingDB CrossAttn-VAE-GAN v4
# ============================================================

import os
import numpy as np
import pandas as pd
import torch
import matplotlib.pyplot as plt
from torch.utils.data import DataLoader

try:
    import shap
except:
    !pip -q install shap
    import shap

SEEDS = [42, 123, 456, 789, 1337]

DRIVE_MODEL_DIR = "/content/drive/MyDrive/DTI_VAEGAN_BindingDB_Results"
SAVE_DIR = "/content/drive/MyDrive/DTI_VAEGAN_BindingDB_Results/interpretability_results_all_seeds"
os.makedirs(SAVE_DIR, exist_ok=True)

print("Saving interpretability results to:", SAVE_DIR)

# ============================================================
# Load model
# ============================================================

def load_model(model_path):
    print("Loading model:", model_path)

    checkpoint = torch.load(model_path, map_location=device)

    model = CrossAttnVAE(
        d_model=768,
        latent_dim=256,
        drug_unfreeze=2,
        prot_unfreeze=2
    ).to(device)

    model.load_state_dict(checkpoint["model"])
    model.eval()

    best_th = checkpoint.get("th", 0.5)
    print("Loaded threshold:", best_th)

    return model, best_th

# ============================================================
# Interpretability loader
# ============================================================

def get_interp_loader(batch_size=8, max_samples=500):
    tr_df, va_df, te_df = load_bindingdb()

    interp_df = te_df.sample(
        n=min(max_samples, len(te_df)),
        random_state=42
    ).reset_index(drop=True)

    interp_ds = DTIDataset(
        interp_df,
        max_prot_len=1200,
        max_drug_len=128,
        k_window=3,
        use_esm_cache=True,
        use_drug_cache=True
    )

    interp_loader = DataLoader(
        interp_ds,
        batch_size=batch_size,
        shuffle=False,
        num_workers=0,
        pin_memory=torch.cuda.is_available()
    )

    sample_batch = next(iter(interp_loader))
    print("Interpretability samples:", len(interp_df))

    return interp_loader, sample_batch

# ============================================================
# Extract latent vectors
# ============================================================

@torch.no_grad()
def extract_latent_vectors(model, loader, max_samples=500):
    model.eval()

    z_list = []
    labels_list = []
    preds_list = []

    total = 0

    for batch in loader:
        drug_ids = batch["drug_input_ids"].to(device)
        drug_mask = batch["drug_attention_mask"].to(device)
        prot_feats = batch["prot_node_feats"].to(device)
        prot_mask = batch["prot_mask"].to(device)
        prot_adj = batch["prot_adj"].to(device)
        labels = batch["label"].to(device)

        out = model(
            drug_ids,
            drug_mask,
            prot_feats,
            prot_mask,
            prot_adj
        )

        z = out["z"].detach().cpu().numpy()
        logits = out["prediction"].squeeze(-1)
        probs = torch.sigmoid(logits).detach().cpu().numpy()

        z_list.append(z)
        labels_list.append(labels.detach().cpu().numpy())
        preds_list.append(probs)

        total += z.shape[0]

        if total >= max_samples:
            break

    z_all = np.concatenate(z_list, axis=0)[:max_samples]
    labels_all = np.concatenate(labels_list, axis=0)[:max_samples]
    preds_all = np.concatenate(preds_list, axis=0)[:max_samples]

    return z_all, labels_all, preds_all

# ============================================================
# SHAP computation
# ============================================================

def compute_shap_values(
    z_all,
    labels,
    classifier,
    n_background=100,
    n_explain=200
):
    classifier.eval()

    background = z_all[:min(n_background, len(z_all))]
    z_explain = z_all[:min(n_explain, len(z_all))]
    y_explain = labels[:min(n_explain, len(labels))]

    def predict_fn(x):
        x_tensor = torch.tensor(x, dtype=torch.float32).to(device)

        with torch.no_grad():
            logits = classifier(x_tensor).squeeze(-1)
            probs = torch.sigmoid(logits)

        return probs.detach().cpu().numpy()

    explainer = shap.KernelExplainer(predict_fn, background)
    shap_values = explainer.shap_values(z_explain, nsamples=100)

    if isinstance(shap_values, list):
        shap_values = shap_values[0]

    return shap_values, z_explain, y_explain

# ============================================================
# SHAP plots
# ============================================================

def plot_shap_bar(shap_values, save_path, top_k=20):
    mean_abs = np.abs(shap_values).mean(axis=0)
    top_idx = np.argsort(mean_abs)[-top_k:]

    plt.figure(figsize=(10, 7))
    plt.barh(range(top_k), mean_abs[top_idx])
    plt.yticks(range(top_k), [f"Latent dim {i}" for i in top_idx])
    plt.xlabel("Mean |SHAP value|")
    plt.title("SHAP Feature Importance")
    plt.tight_layout()
    plt.savefig(save_path, dpi=300, bbox_inches="tight")
    plt.show()

    print("Saved:", save_path)

def plot_shap_beeswarm(shap_values, z_explain, save_path, top_k=20):
    feature_names = [f"Latent dim {i}" for i in range(z_explain.shape[1])]

    shap.summary_plot(
        shap_values,
        z_explain,
        feature_names=feature_names,
        max_display=top_k,
        show=False
    )

    plt.tight_layout()
    plt.savefig(save_path, dpi=300, bbox_inches="tight")
    plt.show()

    print("Saved:", save_path)

def plot_shap_summary(shap_values, z_explain, y_explain, save_path):
    mean_abs = np.abs(shap_values).mean(axis=0)
    mean_raw = shap_values.mean(axis=0)

    df = pd.DataFrame({
        "latent_dim": np.arange(len(mean_abs)),
        "mean_abs_shap": mean_abs,
        "mean_shap": mean_raw
    }).sort_values("mean_abs_shap", ascending=False).head(20)

    plt.figure(figsize=(10, 6))
    plt.bar(df["latent_dim"].astype(str), df["mean_abs_shap"])
    plt.xlabel("Latent dimension")
    plt.ylabel("Mean |SHAP value|")
    plt.title("Top 20 Latent Features by SHAP")
    plt.xticks(rotation=45)
    plt.tight_layout()
    plt.savefig(save_path, dpi=300, bbox_inches="tight")
    plt.show()

    print("Saved:", save_path)

# ============================================================
# Attention visualization
# ============================================================

@torch.no_grad()
def visualize_cross_attention(model, sample_batch, save_path, sample_idx=0):
    model.eval()

    one_batch = {
        k: v[sample_idx:sample_idx+1].to(device) if torch.is_tensor(v) else v
        for k, v in sample_batch.items()
    }

    out = model(
        one_batch["drug_input_ids"],
        one_batch["drug_attention_mask"],
        one_batch["prot_node_feats"],
        one_batch["prot_mask"],
        one_batch["prot_adj"]
    )

    drug_ctx = out["drug_ctx"].detach().cpu().numpy().flatten()
    prot_ctx = out["prot_ctx"].detach().cpu().numpy().flatten()

    values = np.concatenate([drug_ctx[:50], prot_ctx[:50]])

    plt.figure(figsize=(12, 4))
    plt.plot(values)
    plt.xlabel("Feature index")
    plt.ylabel("Attention context value")
    plt.title("Cross-attention Context Representation")
    plt.tight_layout()
    plt.savefig(save_path, dpi=300, bbox_inches="tight")
    plt.show()

    print("Saved:", save_path)

# ============================================================
# Run one seed
# ============================================================

def run_interpretability_for_seed(seed, loader, sample_batch=None):
    print("\n" + "=" * 70)
    print(f"Running interpretability for SEED {seed}")
    print("=" * 70)

    model_path = f"{DRIVE_MODEL_DIR}/seed_{seed}/best_model.pth"

    model, best_th = load_model(model_path)

    seed_save_dir = os.path.join(SAVE_DIR, f"seed_{seed}")
    os.makedirs(seed_save_dir, exist_ok=True)

    print("\nStep 1: Extracting latent vectors...")

    z_all, labels, preds = extract_latent_vectors(
        model,
        loader,
        max_samples=500
    )

    print(f"Extracted latent shape: {z_all.shape}")

    print("\nStep 2: Computing SHAP values...")

    shap_values, z_explain, y_explain = compute_shap_values(
        z_all,
        labels,
        model.classifier,
        n_background=100,
        n_explain=200
    )

    print("\nStep 3: Saving SHAP plots...")

    plot_shap_bar(
        shap_values,
        save_path=os.path.join(seed_save_dir, f"shap_bar_seed{seed}.png"),
        top_k=20
    )

    plot_shap_beeswarm(
        shap_values,
        z_explain,
        save_path=os.path.join(seed_save_dir, f"shap_beeswarm_seed{seed}.png"),
        top_k=20
    )

    plot_shap_summary(
        shap_values,
        z_explain,
        y_explain,
        save_path=os.path.join(seed_save_dir, f"shap_comparison_seed{seed}.png")
    )

    print("\nStep 4: Attention visualization...")

    if sample_batch is not None:
        pos_samples = [
            i for i in range(len(sample_batch["label"]))
            if sample_batch["label"][i] == 1
        ]

        neg_samples = [
            i for i in range(len(sample_batch["label"]))
            if sample_batch["label"][i] == 0
        ]

        if pos_samples:
            visualize_cross_attention(
                model,
                sample_batch,
                save_path=os.path.join(seed_save_dir, f"attention_interacting_seed{seed}.png"),
                sample_idx=pos_samples[0]
            )

        if neg_samples:
            visualize_cross_attention(
                model,
                sample_batch,
                save_path=os.path.join(seed_save_dir, f"attention_noninteracting_seed{seed}.png"),
                sample_idx=neg_samples[0]
            )

    print("\nStep 5: Saving SHAP report...")

    mean_abs = np.abs(shap_values).mean(axis=0)
    mean_raw = shap_values.mean(axis=0)

    report_df = pd.DataFrame({
        "seed": seed,
        "latent_dim": np.arange(len(mean_abs)),
        "mean_abs_shap": mean_abs,
        "mean_shap": mean_raw
    })

    report_path = os.path.join(seed_save_dir, f"shap_report_seed{seed}.csv")
    report_df.to_csv(report_path, index=False)

    print(f"Saved report: {report_path}")

    return {
        "seed": seed,
        "shap_values": shap_values,
        "z_explain": z_explain,
        "y_explain": y_explain,
        "report_df": report_df
    }

# ============================================================
# Run all seeds
# ============================================================

interp_loader, sample_batch = get_interp_loader()

all_seed_outputs = []
all_reports = []

for seed in SEEDS:
    output = run_interpretability_for_seed(
        seed=seed,
        loader=interp_loader,
        sample_batch=sample_batch
    )

    all_seed_outputs.append(output)
    all_reports.append(output["report_df"])

# ============================================================
# Aggregate SHAP across seeds
# ============================================================

all_reports_df = pd.concat(all_reports, ignore_index=True)

summary_df = (
    all_reports_df
    .groupby("latent_dim")
    .agg(
        mean_abs_shap_mean=("mean_abs_shap", "mean"),
        mean_abs_shap_std=("mean_abs_shap", "std"),
        mean_shap_mean=("mean_shap", "mean"),
        mean_shap_std=("mean_shap", "std")
    )
    .reset_index()
)

summary_df = summary_df.sort_values("mean_abs_shap_mean", ascending=False)

summary_path = os.path.join(SAVE_DIR, "multi_seed_shap_summary.csv")
summary_df.to_csv(summary_path, index=False)

print("\n" + "=" * 70)
print("MULTI-SEED SHAP SUMMARY SAVED")
print(summary_path)
print("=" * 70)

# ============================================================
# Final multi-seed SHAP plot
# ============================================================

top_k = 20
top_df = summary_df.head(top_k).iloc[::-1]

plt.figure(figsize=(10, 7))

plt.barh(
    range(top_k),
    top_df["mean_abs_shap_mean"],
    xerr=top_df["mean_abs_shap_std"],
    capsize=4
)

plt.yticks(
    range(top_k),
    [f"Latent dim {int(x)}" for x in top_df["latent_dim"]]
)

plt.xlabel("Mean |SHAP value| across 5 seeds")
plt.title("Multi-seed SHAP Feature Importance\nCrossAttn-VAE-GAN on BindingDB")
plt.tight_layout()

mean_bar_path = os.path.join(SAVE_DIR, "multi_seed_mean_shap_bar.png")
plt.savefig(mean_bar_path, dpi=300, bbox_inches="tight")
plt.show()

print("Saved:", mean_bar_path)

top_features_path = os.path.join(SAVE_DIR, "top_20_multi_seed_latent_features.csv")
summary_df.head(20).to_csv(top_features_path, index=False)

print("Top 20 features saved:", top_features_path)
print("\n✅ Multi-seed interpretability finished.")

