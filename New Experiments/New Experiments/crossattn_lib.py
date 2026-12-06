# -*- coding: utf-8 -*-
"""
crossattn_lib.py
Experiment library for the CrossAttn-VAE-GAN revision.

This module reproduces the released DAVIS pipeline (davis_py.py) and adds the
controlled variants 
"""

import os
import json
import time
import math
import random
import hashlib
import contextlib
from dataclasses import dataclass, field, asdict
from typing import Optional, List, Dict, Any, Tuple

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import Dataset, DataLoader
from sklearn.metrics import (
    roc_auc_score, average_precision_score, f1_score, accuracy_score,
    precision_score, recall_score, matthews_corrcoef, confusion_matrix,
    precision_recall_curve, brier_score_loss,
)
from sklearn.linear_model import LogisticRegression

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")

MAX_PROT_LEN = 1200
MAX_DRUG_LEN = 128
K_WINDOW = 3
ESM_NAME = "esm2_t12_35M_UR50D"
CHEMBERTA_NAME = "seyonec/ChemBERTa-zinc-base-v1"


# --------------------------------------------------------------------------
# configuration
# --------------------------------------------------------------------------

@dataclass
class RunConfig:
    """One experimental arm."""
    arm: str = "full"
    seed: int = 42

    # --- component switches (ablations) ---
    use_cross_attention: bool = True   # False -> concatenation fusion
    fusion: str = "bicross"            # bicross | concat | gated | selfattn
    use_graphbert: bool = True         # False -> linear projection of ESM-2 only
    use_vae: bool = True               # False -> deterministic bottleneck, no KL
    use_gan: bool = True               # False -> reconstruction without adversary
    use_latent_module: bool = True     # False -> drop VAE-GAN entirely
    use_cosine_classifier: bool = True # False -> linear head
    use_contrastive: bool = True
    use_mixup: bool = True
    use_focal: bool = True             # False -> plain BCEWithLogits

    # --- architecture (released defaults) ---
    d_model: int = 768
    latent_dim: int = 256
    drug_unfreeze: int = 2
    prot_unfreeze: int = 2
    cosine_scale: float = 10.0

    # --- loss weights (released defaults) ---
    w_kl: float = 0.02
    w_rec: float = 0.3
    w_con: float = 0.2
    w_adv: float = 0.5

    # --- optimisation (released defaults) ---
    lr: float = 3e-5
    lr_disc: float = 1e-4
    weight_decay: float = 1e-3
    batch_size: int = 8
    eval_batch_size: int = 32   # inference only; does not change results
    grad_accum: int = 4
    mixup_alpha: float = 0.4
    p_mixup: float = 0.5
    gamma_r1: float = 1.0

    # --- budget (reduced, identical across arms) ---
    epochs: int = 25
    patience: int = 8
    warmup_epochs: int = 5
    use_swa: bool = False
    swa_start: int = 10_000
    swa_lr: float = 5e-6

    # --- speed (does not change which model is trained) ---
    amp: bool = False          # mixed precision. See the note in train_one_epoch.
    fast_eval: bool = True     # encode each unique entity once per evaluation pass

    # --- data ---
    dataset: str = "DAVIS"
    split: str = "default"   # default | unseen_drug | unseen_protein | unseen_both | scaffold
    neg_mode: str = "benchmark"   # benchmark | hard
    max_prot_len: int = MAX_PROT_LEN
    max_drug_len: int = MAX_DRUG_LEN

    # keep the selected weights so the interpretability step can reuse them
    save_state: bool = False

    def tag(self) -> str:
        return f"{self.dataset}_{self.split}_{self.arm}_seed{self.seed}"


def seed_everything(seed: int = 42):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False


# --------------------------------------------------------------------------
# encoders for the raw inputs (ESM-2 node features, ChemBERTa tokens)
# --------------------------------------------------------------------------

class FeatureStore:
    """Caches ESM-2 residue embeddings and ChemBERTa token ids per unique entity.

    DAVIS has only 68 unique drugs and 379 unique proteins, so caching by
    entity (rather than by pair) removes nearly all redundant encoder work.
    """

    def __init__(self, cache_dir: str, max_prot_len: int = MAX_PROT_LEN,
                 max_drug_len: int = MAX_DRUG_LEN):
        self.cache_dir = cache_dir
        os.makedirs(cache_dir, exist_ok=True)
        self.max_prot_len = max_prot_len
        self.max_drug_len = max_drug_len
        self.prot: Dict[str, torch.Tensor] = {}
        self.prot_len: Dict[str, int] = {}
        self.drug: Dict[str, Any] = {}
        self._esm = None
        self._esm_bc = None
        self.esm_dim = None
        self._tok = None

    # -- lazy model loading so that analysis-only runs stay light --
    def _load_esm(self):
        if self._esm is None:
            import esm
            model, alphabet = getattr(esm.pretrained, ESM_NAME)()
            self._esm = model.to(DEVICE).eval()
            self._esm_bc = alphabet.get_batch_converter()
            self.esm_dim = model.embed_dim
        return self._esm

    def _load_tok(self):
        if self._tok is None:
            from transformers import AutoTokenizer
            self._tok = AutoTokenizer.from_pretrained(CHEMBERTA_NAME)
        return self._tok

    @torch.no_grad()
    def build_proteins(self, sequences: List[str], verbose: bool = True):
        self._load_esm()
        uniq = sorted({(s or "").replace(" ", "").upper() for s in sequences if s})
        todo = [s for s in uniq if s not in self.prot]
        for i, seq in enumerate(todo):
            key = hashlib.md5(f"{seq}|{self.max_prot_len}|{ESM_NAME}".encode()).hexdigest()
            fp = os.path.join(self.cache_dir, f"p_{key}.pt")
            if os.path.exists(fp):
                pack = torch.load(fp, map_location="cpu")
            else:
                _, _, toks = self._esm_bc([("p", seq)])
                out = self._esm(toks.to(DEVICE), repr_layers=[self._esm.num_layers])
                rep = out["representations"][self._esm.num_layers][0, 1:-1, :].detach().cpu()
                L = min(rep.shape[0], self.max_prot_len)
                pack = {"feats": rep[:L].clone().to(torch.float16), "len": L}
                torch.save(pack, fp)
            self.prot[seq] = pack["feats"]
            self.prot_len[seq] = int(pack["len"])
            if verbose and (i + 1) % 50 == 0:
                print(f"    ESM-2 cached {i + 1}/{len(todo)}")
        if self.esm_dim is None and self.prot:
            self.esm_dim = next(iter(self.prot.values())).shape[-1]
        if verbose:
            print(f"  proteins cached: {len(self.prot)} unique (newly encoded: {len(todo)})")

    def build_drugs(self, smiles: List[str], verbose: bool = True):
        tok = self._load_tok()
        uniq = sorted({str(s or "").strip().replace(" ", "") for s in smiles if str(s).strip()})
        todo = [s for s in uniq if s not in self.drug]
        for s in todo:
            t = tok(s, max_length=self.max_drug_len, padding="max_length",
                    truncation=True, return_tensors="pt")
            self.drug[s] = (t["input_ids"].squeeze(0), t["attention_mask"].squeeze(0))
        if verbose:
            print(f"  drugs tokenised: {len(self.drug)} unique (newly tokenised: {len(todo)})")

    def token_length_stats(self, smiles: List[str]) -> Dict[str, Any]:
        """Exact ChemBERTa token counts -- answers 'how are SMILES truncated'."""
        tok = self._load_tok()
        uniq = sorted({str(s or "").strip().replace(" ", "") for s in smiles if str(s).strip()})
        lens = [len(tok(s, truncation=False)["input_ids"]) for s in uniq]
        lens_np = np.array(lens)
        return {
            "n_unique_smiles": len(uniq),
            "tokens_mean": float(lens_np.mean()),
            "tokens_median": float(np.median(lens_np)),
            "tokens_p90": float(np.percentile(lens_np, 90)),
            "tokens_p95": float(np.percentile(lens_np, 95)),
            "tokens_p99": float(np.percentile(lens_np, 99)),
            "tokens_max": int(lens_np.max()),
            "n_truncated_at_128": int((lens_np > MAX_DRUG_LEN).sum()),
            "pct_truncated_at_128": float(100.0 * (lens_np > MAX_DRUG_LEN).mean()),
        }

    def protein_length_stats(self) -> Dict[str, Any]:
        lens = np.array([len(s) for s in self.prot.keys()])
        kept = np.array(list(self.prot_len.values()))
        return {
            "n_unique_proteins": int(len(lens)),
            "residues_mean": float(lens.mean()),
            "residues_median": float(np.median(lens)),
            "residues_p95": float(np.percentile(lens, 95)),
            "residues_max": int(lens.max()),
            "n_truncated_at_1200": int((lens > MAX_PROT_LEN).sum()),
            "pct_truncated_at_1200": float(100.0 * (lens > MAX_PROT_LEN).mean()),
            "mean_residues_kept": float(kept.mean()),
        }


class PairDataset(Dataset):
    def __init__(self, df: pd.DataFrame, store: FeatureStore):
        self.df = df.reset_index(drop=True)
        self.store = store
        # stable ids so the evaluation path can group pairs by unique entity
        self.prot_ids = {s: i for i, s in enumerate(sorted(set(self.df["target_seq"])))}
        self.drug_ids = {s: i for i, s in enumerate(sorted(set(self.df["smiles"])))}

    def __len__(self):
        return len(self.df)

    def __getitem__(self, i):
        r = self.df.iloc[i]
        seq = r["target_seq"]
        smi = r["smiles"]
        ids, mask = self.store.drug[smi]
        return {
            "prot": self.store.prot[seq],
            "plen": self.store.prot_len[seq],
            "drug_ids": ids,
            "drug_mask": mask,
            "label": torch.tensor(float(r["label"]), dtype=torch.float32),
            "prot_uid": self.prot_ids[seq],
            "drug_uid": self.drug_ids[smi],
        }


def collate(batch, k_window: int = K_WINDOW):
    """
    """
    B = len(batch)
    lens = [b["plen"] for b in batch]
    L = max(lens)
    D = batch[0]["prot"].shape[-1]

    feats = torch.zeros((B, L, D), dtype=torch.float32)
    mask = torch.zeros((B, L), dtype=torch.float32)

    for i, b in enumerate(batch):
        n = b["plen"]
        feats[i, :n] = b["prot"][:n].float()
        mask[i, :n] = 1.0

    return {
        "prot_feats": feats,
        "prot_mask": mask,
        "drug_ids": torch.stack([b["drug_ids"] for b in batch]),
        "drug_mask": torch.stack([b["drug_mask"] for b in batch]),
        "label": torch.stack([b["label"] for b in batch]),
        "prot_uid": torch.tensor([b["prot_uid"] for b in batch], dtype=torch.long),
        "drug_uid": torch.tensor([b["drug_uid"] for b in batch], dtype=torch.long),
    }


def dense_window_adjacency(mask: torch.Tensor, k: int = K_WINDOW) -> torch.Tensor:
    """The released (B, L, L) adjacency, kept only so the fast path can be
    checked against it.  Not used in training."""
    B, L = mask.shape
    idx = torch.arange(L, device=mask.device)
    dist = (idx.unsqueeze(0) - idx.unsqueeze(1)).abs()
    band = ((dist <= k) & (dist > 0)).float()                  # (L, L)
    valid = mask.unsqueeze(1) * mask.unsqueeze(2)              # (B, L, L)
    return band.unsqueeze(0) * valid


def banded_neighbour_mean(x: torch.Tensor, mask: torch.Tensor,
                          k: int = K_WINDOW) -> torch.Tensor:
    """
    """
    B, L, D = x.shape
    m = mask.unsqueeze(-1)
    xm = x * m
    xp = F.pad(xm, (0, 0, k, k))
    mp = F.pad(mask, (k, k))
    nb = torch.zeros_like(x)
    dg = torch.zeros_like(mask)
    for d in range(1, k + 1):
        nb = nb + xp[:, k - d:k - d + L, :] + xp[:, k + d:k + d + L, :]
        dg = dg + mp[:, k - d:k - d + L] + mp[:, k + d:k + d + L]
    return (nb / dg.clamp(min=1.0).unsqueeze(-1)) * m


# --------------------------------------------------------------------------
# model components
# --------------------------------------------------------------------------

class ChemBERTEncoder(nn.Module):
    def __init__(self, output_dim=768, unfreeze_last_n=2):
        super().__init__()
        from transformers import AutoModel
        self.bert = AutoModel.from_pretrained(CHEMBERTA_NAME)
        for p in self.bert.parameters():
            p.requires_grad = False
        if unfreeze_last_n > 0:
            for layer in self.bert.encoder.layer[-unfreeze_last_n:]:
                for p in layer.parameters():
                    p.requires_grad = True
        self.proj = nn.Sequential(
            nn.LayerNorm(self.bert.config.hidden_size),
            nn.Linear(self.bert.config.hidden_size, output_dim),
            nn.GELU(),
            nn.Dropout(0.1),
        )

    def forward(self, ids, mask):
        cls = self.bert(input_ids=ids, attention_mask=mask).last_hidden_state[:, 0, :]
        return self.proj(cls)


class GraphBERTNodeEncoder(nn.Module):
    """Residue-graph transformer over ESM-2 features.
    """

    def __init__(self, node_dim, hidden_dim=768, nhead=8, num_layers=3,
                 unfreeze_last_n=2, enabled=True, k_window=K_WINDOW):
        super().__init__()
        self.enabled = enabled
        self.k_window = k_window
        self.node_embed = nn.Sequential(
            nn.Linear(node_dim, hidden_dim),
            nn.LayerNorm(hidden_dim),
        )
        if enabled:
            enc_layer = nn.TransformerEncoderLayer(
                d_model=hidden_dim, nhead=nhead, batch_first=True, norm_first=True,
                dim_feedforward=hidden_dim * 4, dropout=0.1, activation="gelu",
            )
            self.encoder = nn.TransformerEncoder(enc_layer, num_layers=num_layers)
            for p in self.encoder.parameters():
                p.requires_grad = False
            if unfreeze_last_n > 0:
                for layer in self.encoder.layers[-unfreeze_last_n:]:
                    for p in layer.parameters():
                        p.requires_grad = True
        else:
            self.encoder = None

    def forward(self, nodes, mask, adj=None):
        """`adj` is accepted for backward compatibility and ignored; the window
        graph is reconstructed from `mask`, which is equivalent."""
        x = self.node_embed(nodes)
        if not self.enabled:
            return x
        x = x + 0.1 * banded_neighbour_mean(x, mask, self.k_window)
        x = self.encoder(x, src_key_padding_mask=(mask == 0))
        return x

    def forward_dense_reference(self, nodes, mask, adj):
        """"""
        x = self.node_embed(nodes)
        if not self.enabled:
            return x
        adj_f = adj.float()
        deg = adj_f.sum(dim=-1, keepdim=True).clamp(min=1.0)
        x = x + 0.1 * (torch.bmm(adj_f, x) / deg)
        x = self.encoder(x, src_key_padding_mask=(mask == 0))
        return x


def masked_mean(x, mask):
    m = mask.unsqueeze(-1)
    return (x * m).sum(1) / m.sum(1).clamp(min=1.0)


class BiCrossAttentionFusion(nn.Module):
    """The proposed bidirectional cross-attention fusion."""

    def __init__(self, d_model=768, num_heads=8, dropout=0.1):
        super().__init__()
        self.d2p = nn.MultiheadAttention(d_model, num_heads, dropout=dropout, batch_first=True)
        self.p2d = nn.MultiheadAttention(d_model, num_heads, dropout=dropout, batch_first=True)
        self.out = nn.Sequential(
            nn.Linear(d_model * 2, d_model), nn.ReLU(), nn.Dropout(dropout),
            nn.Linear(d_model, d_model),
        )
        self.norm = nn.LayerNorm(d_model)

    def forward(self, drug_vec, prot_nodes, prot_mask, need_weights=False):
        q = drug_vec.unsqueeze(1)
        key_pad = (prot_mask == 0)
        dctx, attn_w = self.d2p(q, prot_nodes, prot_nodes, key_padding_mask=key_pad,
                                need_weights=need_weights, average_attn_weights=True)
        dctx = dctx.squeeze(1)
        pctx, _ = self.p2d(prot_nodes, drug_vec.unsqueeze(1), drug_vec.unsqueeze(1),
                           need_weights=False)
        pooled = masked_mean(pctx, prot_mask)
        fused = self.norm(self.out(torch.cat([dctx, pooled], dim=-1)) + drug_vec)
        return fused, dctx, pooled, attn_w


class ConcatFusion(nn.Module):
    """"""

    def __init__(self, d_model=768, dropout=0.1):
        super().__init__()
        self.out = nn.Sequential(
            nn.Linear(d_model * 2, d_model), nn.ReLU(), nn.Dropout(dropout),
            nn.Linear(d_model, d_model),
        )
        self.norm = nn.LayerNorm(d_model)

    def forward(self, drug_vec, prot_nodes, prot_mask, need_weights=False):
        pooled = masked_mean(prot_nodes, prot_mask)
        fused = self.norm(self.out(torch.cat([drug_vec, pooled], dim=-1)) + drug_vec)
        return fused, drug_vec, pooled, None


class GatedFusion(nn.Module):
    """ learned gate between modalities."""

    def __init__(self, d_model=768, dropout=0.1):
        super().__init__()
        self.gate = nn.Sequential(nn.Linear(d_model * 2, d_model), nn.Sigmoid())
        self.out = nn.Sequential(nn.Linear(d_model, d_model), nn.ReLU(), nn.Dropout(dropout))
        self.norm = nn.LayerNorm(d_model)

    def forward(self, drug_vec, prot_nodes, prot_mask, need_weights=False):
        pooled = masked_mean(prot_nodes, prot_mask)
        g = self.gate(torch.cat([drug_vec, pooled], dim=-1))
        mixed = g * drug_vec + (1.0 - g) * pooled
        fused = self.norm(self.out(mixed) + drug_vec)
        return fused, drug_vec, pooled, None


class SelfAttnFusion(nn.Module):
    """ conventional self-attention over the
    concatenated [drug; protein] token sequence, drug token read out."""

    def __init__(self, d_model=768, num_heads=8, dropout=0.1):
        super().__init__()
        layer = nn.TransformerEncoderLayer(
            d_model=d_model, nhead=num_heads, batch_first=True, norm_first=True,
            dim_feedforward=d_model * 4, dropout=dropout, activation="gelu",
        )
        self.encoder = nn.TransformerEncoder(layer, num_layers=1)
        self.norm = nn.LayerNorm(d_model)

    def forward(self, drug_vec, prot_nodes, prot_mask, need_weights=False):
        seq = torch.cat([drug_vec.unsqueeze(1), prot_nodes], dim=1)
        pad = torch.cat([torch.zeros_like(prot_mask[:, :1]),
                         (prot_mask == 0).float()], dim=1).bool()
        h = self.encoder(seq, src_key_padding_mask=pad)
        fused = self.norm(h[:, 0] + drug_vec)
        return fused, h[:, 0], masked_mean(h[:, 1:], prot_mask), None


def make_fusion(cfg: RunConfig):
    if not cfg.use_cross_attention or cfg.fusion == "concat":
        return ConcatFusion(cfg.d_model)
    if cfg.fusion == "gated":
        return GatedFusion(cfg.d_model)
    if cfg.fusion == "selfattn":
        return SelfAttnFusion(cfg.d_model)
    return BiCrossAttentionFusion(cfg.d_model, num_heads=8, dropout=0.1)


class VAE(nn.Module):
    """Released VAE. `stochastic=False` gives a deterministic autoencoder of
    identical shape, which isolates the variational part from the capacity."""

    def __init__(self, input_dim=768, latent_dim=256, stochastic=True):
        super().__init__()
        self.stochastic = stochastic
        self.encoder = nn.Sequential(
            nn.Linear(input_dim, 512), nn.LayerNorm(512), nn.ReLU(), nn.Dropout(0.2),
            nn.Linear(512, 256), nn.LayerNorm(256), nn.ReLU(), nn.Dropout(0.2),
        )
        self.fc_mu = nn.Linear(256, latent_dim)
        self.fc_logvar = nn.Linear(256, latent_dim)
        self.decoder = nn.Sequential(
            nn.Linear(latent_dim, 256), nn.LayerNorm(256), nn.ReLU(), nn.Dropout(0.2),
            nn.Linear(256, 512), nn.LayerNorm(512), nn.ReLU(), nn.Dropout(0.2),
            nn.Linear(512, input_dim),
        )

    def encode(self, x):
        h = self.encoder(x)
        return self.fc_mu(h), self.fc_logvar(h).clamp(-10, 10)

    def reparameterize(self, mu, logvar):
        return mu + torch.randn_like(mu) * torch.exp(0.5 * logvar)

    def forward(self, x):
        mu, logvar = self.encode(x)
        z = self.reparameterize(mu, logvar) if (self.stochastic and self.training) else mu
        recon = self.decoder(z)
        return recon, mu, logvar, z


class Discriminator(nn.Module):
    def __init__(self, input_dim=768, hidden_dim=512):
        super().__init__()
        SN = nn.utils.spectral_norm
        self.net = nn.Sequential(
            SN(nn.Linear(input_dim, hidden_dim)), nn.LeakyReLU(0.2, True), nn.Dropout(0.3),
            SN(nn.Linear(hidden_dim, hidden_dim // 2)), nn.LeakyReLU(0.2, True), nn.Dropout(0.3),
            SN(nn.Linear(hidden_dim // 2, 1)),
        )

    def forward(self, x):
        return self.net(x)


class CosineClassifier(nn.Module):
    """Cosine similarity between the refined latent vector and TWO LEARNED
    CLASS PROTOTYPES (not between a drug embedding and a protein embedding).
    The returned score is the difference of the two scaled cosine logits."""

    def __init__(self, input_dim=256, scale=10.0):
        super().__init__()
        self.weight = nn.Parameter(torch.randn(2, input_dim))
        # Released initialisation. xavier_uniform_ on the unsqueezed view
        # computes its fan from a 3-D shape, so the scale differs from a plain
        # (2, D) call; this is harmless because the prototypes are L2
        # normalised in forward(), so only their direction affects the output.
        nn.init.xavier_uniform_(self.weight.unsqueeze(0))
        self.scale = scale
        self.refine = nn.Sequential(
            nn.Linear(input_dim, input_dim), nn.LayerNorm(input_dim),
            nn.ReLU(), nn.Dropout(0.3),
        )

    def forward(self, z):
        z_r = self.refine(z)
        z_n = F.normalize(z_r, dim=-1)
        w_n = F.normalize(self.weight, dim=-1)
        logit = self.scale * torch.matmul(z_n, w_n.T)
        return logit[:, 1:2] - logit[:, 0:1]


class LinearClassifier(nn.Module):
    """Ablation head: same refinement MLP, ordinary linear output."""

    def __init__(self, input_dim=256):
        super().__init__()
        self.refine = nn.Sequential(
            nn.Linear(input_dim, input_dim), nn.LayerNorm(input_dim),
            nn.ReLU(), nn.Dropout(0.3),
        )
        self.fc = nn.Linear(input_dim, 1)

    def forward(self, z):
        return self.fc(self.refine(z))


class CrossAttnVAEGAN(nn.Module):
    def __init__(self, cfg: RunConfig, esm_dim: int):
        super().__init__()
        self.cfg = cfg
        self.drug_encoder = ChemBERTEncoder(cfg.d_model, cfg.drug_unfreeze)
        self.protein_node_encoder = GraphBERTNodeEncoder(
            node_dim=esm_dim, hidden_dim=cfg.d_model,
            unfreeze_last_n=cfg.prot_unfreeze, enabled=cfg.use_graphbert,
        )
        self.cross_fusion = make_fusion(cfg)

        if cfg.use_latent_module:
            self.vae = VAE(cfg.d_model, cfg.latent_dim, stochastic=cfg.use_vae)
            self.bypass = None
        else:
            self.vae = None
            self.bypass = nn.Sequential(
                nn.Linear(cfg.d_model, cfg.latent_dim),
                nn.LayerNorm(cfg.latent_dim), nn.ReLU(),
            )

        self.classifier = (CosineClassifier(cfg.latent_dim, cfg.cosine_scale)
                           if cfg.use_cosine_classifier else LinearClassifier(cfg.latent_dim))

    def latent_from_fused(self, fused):
        """Shared by the normal and the bypass path, so the two differ only in
        whether the VAE is present."""
        if self.vae is not None:
            recon, mu, logvar, z = self.vae(fused)
        else:
            z = self.bypass(fused)
            recon, mu, logvar = None, None, None
        return recon, mu, logvar, z

    def forward(self, drug_ids, drug_mask, prot_feats, prot_mask, prot_adj=None,
                need_attn=False):
        drug_vec = self.drug_encoder(drug_ids, drug_mask)
        prot_nodes = self.protein_node_encoder(prot_feats, prot_mask)
        fused, dctx, pctx, attn_w = self.cross_fusion(
            drug_vec, prot_nodes, prot_mask, need_weights=need_attn)
        recon, mu, logvar, z = self.latent_from_fused(fused)
        return {
            "prediction": self.classifier(z), "reconstruction": recon,
            "mu": mu, "logvar": logvar, "z": z, "fused": fused,
            "drug_ctx": dctx, "prot_ctx": pctx, "attn": attn_w,
        }


# --------------------------------------------------------------------------
# losses (released definitions)
# --------------------------------------------------------------------------

def kl_div(mu, logvar):
    return 0.5 * torch.mean(torch.exp(logvar) + mu ** 2 - 1.0 - logvar)


class AsymmetricFocalLoss(nn.Module):
    def __init__(self, pos_weight=None, gamma_pos=0.0, gamma_neg=4.0,
                 label_smoothing=0.01, clip=0.05):
        super().__init__()
        self.gamma_pos, self.gamma_neg = gamma_pos, gamma_neg
        self.ls, self.clip, self.pos_weight = label_smoothing, clip, pos_weight

    def forward(self, logit, target):
        target_s = target * (1 - self.ls) + 0.5 * self.ls
        bce = F.binary_cross_entropy_with_logits(
            logit, target_s, pos_weight=self.pos_weight, reduction="none")
        prob = torch.sigmoid(logit)
        prob_neg = (prob + self.clip).clamp(max=1.0)
        fw = target * (1 - prob) ** self.gamma_pos + (1 - target) * prob_neg ** self.gamma_neg
        return (fw * bce).mean()


def prototypical_contrastive_loss(z, labels, temp=0.07):
    z_norm = F.normalize(z, dim=-1)
    uniq = labels.unique()
    if len(uniq) < 2:
        return torch.zeros((), device=z.device)
    protos = torch.stack([z_norm[labels == l].mean(0) for l in uniq])
    protos = F.normalize(protos, dim=-1)
    sim = torch.matmul(z_norm, protos.T) / temp
    label_idx = torch.stack([(labels == l).float() for l in uniq], dim=1)
    target = label_idx / label_idx.sum(1, keepdim=True).clamp(min=1)
    return F.cross_entropy(sim, target.argmax(1))


def latent_mixup(fused, labels, alpha=0.4, p_mixup=0.5):
    if random.random() > p_mixup:
        return fused, labels
    lam = np.random.beta(alpha, alpha)
    idx = torch.randperm(fused.size(0), device=fused.device)
    return lam * fused + (1 - lam) * fused[idx], lam * labels + (1 - lam) * labels[idx]


_adv_bce = nn.BCEWithLogitsLoss()


def r1_gradient_penalty(disc, real, gamma=1.0):
    real_in = real.detach().float().requires_grad_(True)
    logit = disc(real_in)
    grads = torch.autograd.grad(logit.sum(), real_in, create_graph=True, retain_graph=True)[0]
    return gamma * 0.5 * grads.pow(2).sum(dim=1).mean()


def discriminator_loss(disc, real, fake, gamma_r1=1.0):
    rl, fl = disc(real.detach().float()), disc(fake.detach().float())
    d = 0.5 * (_adv_bce(rl, torch.ones_like(rl)) + _adv_bce(fl, torch.zeros_like(fl)))
    return d + r1_gradient_penalty(disc, real, gamma=gamma_r1)


def generator_adversarial_loss(disc, fake):
    out = disc(fake)
    return _adv_bce(out, torch.ones_like(out))


# --------------------------------------------------------------------------
# metrics and threshold rules
# --------------------------------------------------------------------------

def sigmoid_np(x):
    return 1.0 / (1.0 + np.exp(-np.clip(np.asarray(x, dtype=float), -88, 88)))


def best_f1_threshold(y_true, y_prob):
    """Threshold maximising F1 on the supplied set.

    Guarded against the degenerate cases (single class present, flat curve)
    that otherwise return an out-of-range threshold and silently produce an
    all-negative or all-positive prediction.
    """
    y_true = np.asarray(y_true).astype(int)
    y_prob = np.asarray(y_prob, dtype=float)
    if len(np.unique(y_true)) < 2:
        return 0.5
    prec, rec, th = precision_recall_curve(y_true, y_prob)
    if len(th) == 0:
        return 0.5
    f1 = 2 * prec[:-1] * rec[:-1] / (prec[:-1] + rec[:-1] + 1e-8)
    if not np.isfinite(f1).any():
        return 0.5
    return float(th[int(np.nanargmax(f1))])


def compute_metrics(y_true, y_prob, th=0.5):
    y_true = np.asarray(y_true).astype(int)
    y_prob = np.asarray(y_prob, dtype=float)
    y_pred = (y_prob >= th).astype(int)
    out = {}
    try:
        out["AUROC"] = float(roc_auc_score(y_true, y_prob))
    except Exception:
        out["AUROC"] = float("nan")
    try:
        out["AUPRC"] = float(average_precision_score(y_true, y_prob))
    except Exception:
        out["AUPRC"] = float("nan")
    out["F1"] = float(f1_score(y_true, y_pred, zero_division=0))
    out["ACC"] = float(accuracy_score(y_true, y_pred))
    out["PREC"] = float(precision_score(y_true, y_pred, zero_division=0))
    out["REC"] = float(recall_score(y_true, y_pred, zero_division=0))
    out["MCC"] = float(matthews_corrcoef(y_true, y_pred)) if len(np.unique(y_true)) > 1 else 0.0
    tn, fp, fn, tp = confusion_matrix(y_true, y_pred, labels=[0, 1]).ravel()
    out["SENS"] = float(tp / (tp + fn)) if (tp + fn) else 0.0
    out["SPEC"] = float(tn / (tn + fp)) if (tn + fp) else 0.0
    out["TH"] = float(th)
    out["PREVALENCE"] = float(y_true.mean())
    # PR-AUC relative to the prevalence baseline: the comparison that is
    # meaningful across partitions with different class balance.
    out["AUPRC_over_baseline"] = (float(out["AUPRC"] / y_true.mean())
                                  if y_true.mean() > 0 else float("nan"))
    out["TP"], out["FP"], out["TN"], out["FN"] = int(tp), int(fp), int(tn), int(fn)
    return out


def platt_calibrate(val_logits, val_labels, target_logits):
    cal = LogisticRegression(C=1.0, max_iter=2000, solver="lbfgs")
    cal.fit(np.asarray(val_logits).reshape(-1, 1), np.asarray(val_labels).astype(int))
    p = cal.predict_proba(np.asarray(target_logits).reshape(-1, 1))[:, 1]
    return np.clip(p, 1e-7, 1 - 1e-7)


def expected_calibration_error(y_true, y_prob, n_bins=15):
    y_true = np.asarray(y_true).astype(int)
    y_prob = np.asarray(y_prob, dtype=float)
    edges = np.linspace(0.0, 1.0, n_bins + 1)
    ece, mce, rows = 0.0, 0.0, []
    for i in range(n_bins):
        m = (y_prob > edges[i]) & (y_prob <= edges[i + 1])
        if m.sum() == 0:
            continue
        conf, acc = y_prob[m].mean(), y_true[m].mean()
        gap = abs(conf - acc)
        ece += (m.sum() / len(y_prob)) * gap
        mce = max(mce, gap)
        rows.append({"bin_lo": float(edges[i]), "bin_hi": float(edges[i + 1]),
                     "n": int(m.sum()), "confidence": float(conf), "accuracy": float(acc)})
    return {"ECE": float(ece), "MCE": float(mce),
            "Brier": float(brier_score_loss(y_true, y_prob)), "bins": rows}


def risk_coverage(y_true, y_prob, th, n_points=21):
    """Selective prediction: abstain on the least confident pairs."""
    y_true = np.asarray(y_true).astype(int)
    y_prob = np.asarray(y_prob, dtype=float)
    conf = np.abs(y_prob - th)
    order = np.argsort(-conf)
    rows = []
    for cov in np.linspace(1.0, 0.1, n_points):
        k = max(1, int(round(cov * len(order))))
        idx = order[:k]
        yt, yp = y_true[idx], (y_prob[idx] >= th).astype(int)
        rows.append({
            "coverage": float(k / len(order)),
            "error_rate": float((yt != yp).mean()),
            "F1": float(f1_score(yt, yp, zero_division=0)),
            "MCC": float(matthews_corrcoef(yt, yp)) if len(np.unique(yt)) > 1 else 0.0,
        })
    return rows


def bootstrap_ci(y_true, y_prob, metric="AUROC", n_boot=1000, seed=0):
    rng = np.random.default_rng(seed)
    y_true = np.asarray(y_true).astype(int)
    y_prob = np.asarray(y_prob, dtype=float)
    fn = roc_auc_score if metric == "AUROC" else average_precision_score
    vals = []
    for _ in range(n_boot):
        idx = rng.integers(0, len(y_true), len(y_true))
        if len(np.unique(y_true[idx])) < 2:
            continue
        vals.append(fn(y_true[idx], y_prob[idx]))
    if not vals:
        return (float("nan"), float("nan"), float("nan"))
    v = np.array(vals)
    return (float(v.mean()), float(np.percentile(v, 2.5)), float(np.percentile(v, 97.5)))


def paired_bootstrap_pvalue(y_true, prob_a, prob_b, metric="AUROC", n_boot=2000, seed=0):
    """Two-sided paired bootstrap test that arm A differs from arm B."""
    rng = np.random.default_rng(seed)
    y_true = np.asarray(y_true).astype(int)
    a, b = np.asarray(prob_a, dtype=float), np.asarray(prob_b, dtype=float)
    fn = roc_auc_score if metric == "AUROC" else average_precision_score
    obs = fn(y_true, a) - fn(y_true, b)
    diffs = []
    for _ in range(n_boot):
        idx = rng.integers(0, len(y_true), len(y_true))
        if len(np.unique(y_true[idx])) < 2:
            continue
        diffs.append(fn(y_true[idx], a[idx]) - fn(y_true[idx], b[idx]))
    d = np.array(diffs)
    if len(d) == 0:
        return {"delta": float(obs), "p_value": float("nan"), "ci_low": float("nan"),
                "ci_high": float("nan")}
    centred = d - d.mean()
    p = float((np.abs(centred) >= abs(obs)).mean())
    return {"delta": float(obs), "p_value": p,
            "ci_low": float(np.percentile(d, 2.5)), "ci_high": float(np.percentile(d, 97.5))}


# --------------------------------------------------------------------------
# evaluation
#
# Two paths that must agree.  The naive path runs the whole model on every
# pair, exactly as training does.  The cached path encodes each unique protein
# and each unique drug once and then runs only the fusion block, the latent
# module and the classifier for each pair.  In evaluation the encoders are
# deterministic and no gradient is needed, so the two are equivalent.
# `verify_eval_cache_equivalence` checks that on real batches.
# --------------------------------------------------------------------------

def _autocast(enabled: bool):
    if enabled and DEVICE.type == "cuda":
        return torch.autocast(device_type="cuda", dtype=torch.float16)
    return contextlib.nullcontext()


@torch.no_grad()
def _collect_logits_naive(model, loader, amp=False):
    model.eval()
    ys, ls = [], []
    for b in loader:
        with _autocast(amp):
            out = model(b["drug_ids"].to(DEVICE), b["drug_mask"].to(DEVICE),
                        b["prot_feats"].to(DEVICE), b["prot_mask"].to(DEVICE))
        ys.extend(b["label"].numpy().tolist())
        ls.extend(out["prediction"].float().squeeze(-1).detach().cpu().numpy().tolist())
    return np.array(ys), np.array(ls)


@torch.no_grad()
def _encode_unique_entities(model, ds, enc_batch=8, amp=False, verbose=False):
    """One forward of each encoder per unique entity in the dataset."""
    store = ds.store
    inv_prot = {v: k for k, v in ds.prot_ids.items()}
    inv_drug = {v: k for k, v in ds.drug_ids.items()}

    # drugs: tiny, keep on the device
    duids = sorted(inv_drug)
    dvecs = torch.zeros((len(duids), model.cfg.d_model), device=DEVICE)
    for i in range(0, len(duids), 64):
        chunk = duids[i:i + 64]
        ids = torch.stack([store.drug[inv_drug[u]][0] for u in chunk]).to(DEVICE)
        msk = torch.stack([store.drug[inv_drug[u]][1] for u in chunk]).to(DEVICE)
        with _autocast(amp):
            dvecs[i:i + len(chunk)] = model.drug_encoder(ids, msk).float()

    # proteins: encode in length-sorted groups so padding stays small
    puids = sorted(inv_prot, key=lambda u: store.prot_len[inv_prot[u]])
    pnodes: Dict[int, torch.Tensor] = {}
    for i in range(0, len(puids), enc_batch):
        chunk = puids[i:i + enc_batch]
        lens = [store.prot_len[inv_prot[u]] for u in chunk]
        L = max(lens)
        D = store.prot[inv_prot[chunk[0]]].shape[-1]
        feats = torch.zeros((len(chunk), L, D))
        mask = torch.zeros((len(chunk), L))
        for j, u in enumerate(chunk):
            n = lens[j]
            feats[j, :n] = store.prot[inv_prot[u]][:n].float()
            mask[j, :n] = 1.0
        with _autocast(amp):
            nodes = model.protein_node_encoder(feats.to(DEVICE), mask.to(DEVICE))
        nodes = nodes.float().cpu()
        for j, u in enumerate(chunk):
            pnodes[u] = nodes[j, :lens[j]].clone()
        if verbose and (i + enc_batch) % 100 < enc_batch:
            print(f"    encoded {min(i + enc_batch, len(puids))}/{len(puids)} proteins")
    return dvecs, pnodes


@torch.no_grad()
def _collect_logits_cached(model, loader, amp=False):
    """Evaluation that reuses one encoding per unique entity."""
    model.eval()
    ds = loader.dataset
    bs = loader.batch_size or 32
    dvecs, pnodes = _encode_unique_entities(model, ds, amp=amp)

    df = ds.df
    pu = df["target_seq"].map(ds.prot_ids).to_numpy()
    du = df["smiles"].map(ds.drug_ids).to_numpy()
    y = df["label"].to_numpy().astype(float)

    d_model = model.cfg.d_model
    ls = np.empty(len(df), dtype=float)
    for i in range(0, len(df), bs):
        sl = slice(i, min(i + bs, len(df)))
        p_ids = pu[sl]
        lens = [pnodes[int(u)].shape[0] for u in p_ids]
        L = max(lens)
        feats = torch.zeros((len(p_ids), L, d_model))
        mask = torch.zeros((len(p_ids), L))
        for j, u in enumerate(p_ids):
            n = lens[j]
            feats[j, :n] = pnodes[int(u)]
            mask[j, :n] = 1.0
        feats, mask = feats.to(DEVICE), mask.to(DEVICE)
        dv = dvecs[torch.as_tensor(du[sl], dtype=torch.long, device=DEVICE)]
        with _autocast(amp):
            fused, _, _, _ = model.cross_fusion(dv, feats, mask, need_weights=False)
            _, _, _, z = model.latent_from_fused(fused)
            logit = model.classifier(z)
        ls[sl] = logit.float().squeeze(-1).cpu().numpy()
    return y, ls


@torch.no_grad()
def collect_logits(model, loader, fast=True, amp=False, verbose=False):
    """Labels and logits for every pair in `loader`, in loader order."""
    if not fast:
        return _collect_logits_naive(model, loader, amp=amp)
    try:
        return _collect_logits_cached(model, loader, amp=amp)
    except (RuntimeError, MemoryError, KeyError, AttributeError) as exc:
        if verbose:
            print(f"    cached evaluation unavailable ({type(exc).__name__}: "
                  f"{str(exc)[:90]}) -> using the per-pair path")
        if DEVICE.type == "cuda":
            torch.cuda.empty_cache()
        return _collect_logits_naive(model, loader, amp=amp)


# --------------------------------------------------------------------------
# equivalence checks for the two optimisations (run by STEP 2b)
# --------------------------------------------------------------------------

@torch.no_grad()
def verify_graph_equivalence(model, loader, n_batches=3) -> Dict[str, Any]:
    """Residue-graph aggregation: shift-and-add vs the released dense product."""
    model.eval()
    enc = model.protein_node_encoder
    if not enc.enabled:
        return {"applicable": False, "reason": "residue graph encoder disabled in this arm"}
    worst = 0.0
    scale = 0.0
    for i, b in enumerate(loader):
        if i >= n_batches:
            break
        feats = b["prot_feats"].to(DEVICE)
        mask = b["prot_mask"].to(DEVICE)
        adj = dense_window_adjacency(mask, enc.k_window)
        fast = enc(feats, mask)
        ref = enc.forward_dense_reference(feats, mask, adj)
        m = mask.unsqueeze(-1)
        worst = max(worst, float(((fast - ref).abs() * m).max()))
        scale = max(scale, float((ref.abs() * m).max()))
    return {"applicable": True, "n_batches": int(min(n_batches, len(loader))),
            "max_abs_difference": worst, "max_abs_value": scale,
            "max_relative_difference": worst / scale if scale > 0 else 0.0}


@torch.no_grad()
def verify_eval_cache_equivalence(model, loader, max_pairs=512) -> Dict[str, Any]:
    """Cached evaluation vs the per-pair path, on the same pairs."""
    model.eval()
    ds = loader.dataset
    sub = PairDataset(ds.df.head(max_pairs).copy(), ds.store)
    small = DataLoader(sub, batch_size=loader.batch_size or 32, shuffle=False,
                       num_workers=0, collate_fn=collate)
    y1, l1 = _collect_logits_naive(model, small)
    y2, l2 = _collect_logits_cached(model, small)
    d = float(np.abs(l1 - l2).max())
    return {"n_pairs": int(len(l1)),
            "labels_aligned": bool(np.array_equal(y1.astype(int), y2.astype(int))),
            "max_abs_logit_difference": d,
            "max_abs_logit": float(np.abs(l1).max()),
            "mean_abs_logit_difference": float(np.abs(l1 - l2).mean())}


# --------------------------------------------------------------------------
# training
# --------------------------------------------------------------------------

def train_one_epoch(model, disc, loader, opt_main, opt_disc, loss_fn,
                    cfg: RunConfig, scaler=None):
    """
    """
    model.train()
    if disc is not None:
        disc.train()
    total, nb = 0.0, 0
    opt_main.zero_grad(set_to_none=True)
    if opt_disc is not None:
        opt_disc.zero_grad(set_to_none=True)

    for step, b in enumerate(loader):
        drug_ids = b["drug_ids"].to(DEVICE, non_blocking=True)
        drug_mask = b["drug_mask"].to(DEVICE, non_blocking=True)
        pf = b["prot_feats"].to(DEVICE, non_blocking=True)
        pm = b["prot_mask"].to(DEVICE, non_blocking=True)
        labels = b["label"].to(DEVICE, non_blocking=True)

        with _autocast(cfg.amp):
            out = model(drug_ids, drug_mask, pf, pm)
        pred = out["prediction"].float().squeeze(-1)
        fused = out["fused"].float()

        use_latent = model.vae is not None
        # Mixup is applied on the fused vector in BOTH paths.  In the released
        # loop it was reachable only when the VAE was present, which made the
        # "without latent module" arm differ from the reference arm in two
        # factors at once; the ablation needs it to differ in exactly one.
        if cfg.use_mixup:
            fused_m, labels_m = latent_mixup(fused, labels, cfg.mixup_alpha, cfg.p_mixup)
        else:
            fused_m, labels_m = fused, labels

        if use_latent:
            recon_m, mu_m, logvar_m, z_m = model.vae(fused_m)

            if disc is not None and cfg.use_gan:
                d_loss = discriminator_loss(disc, fused, recon_m, cfg.gamma_r1) / cfg.grad_accum
                d_loss.backward(retain_graph=True)
                if (step + 1) % cfg.grad_accum == 0:
                    torch.nn.utils.clip_grad_norm_(disc.parameters(), 1.0)
                    opt_disc.step()
                    opt_disc.zero_grad(set_to_none=True)

            mse_a = F.mse_loss(recon_m, fused_m.detach())
            if disc is not None and cfg.use_gan:
                for p in disc.parameters():
                    p.requires_grad_(False)
                adv_g = generator_adversarial_loss(disc, recon_m)
                rec_loss = cfg.w_adv * adv_g + (1.0 - cfg.w_adv) * mse_a
            else:
                rec_loss = mse_a
            kl_loss = kl_div(mu_m, logvar_m) if cfg.use_vae else torch.zeros((), device=DEVICE)
            con_loss = (prototypical_contrastive_loss(z_m, labels_m.round().long())
                        if cfg.use_contrastive else torch.zeros((), device=DEVICE))
        else:
            z_m = model.bypass(fused_m)
            rec_loss = torch.zeros((), device=DEVICE)
            kl_loss = torch.zeros((), device=DEVICE)
            con_loss = (prototypical_contrastive_loss(z_m, labels_m.round().long())
                        if cfg.use_contrastive else torch.zeros((), device=DEVICE))

        cls_loss = loss_fn(pred, labels)
        loss = cls_loss + cfg.w_rec * rec_loss + cfg.w_kl * kl_loss + cfg.w_con * con_loss

        if scaler is not None:
            scaler.scale(loss / cfg.grad_accum).backward()
        else:
            (loss / cfg.grad_accum).backward()

        if disc is not None and cfg.use_gan and use_latent:
            for p in disc.parameters():
                p.requires_grad_(True)

        if (step + 1) % cfg.grad_accum == 0:
            if scaler is not None:
                scaler.unscale_(opt_main)
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            if scaler is not None:
                scaler.step(opt_main)
                scaler.update()
            else:
                opt_main.step()
            opt_main.zero_grad(set_to_none=True)

        total += float(loss.detach().cpu())
        nb += 1

    return total / max(1, nb)


def count_parameters(model):
    rows = {}
    for name, mod in [("drug_encoder", model.drug_encoder),
                      ("protein_node_encoder", model.protein_node_encoder),
                      ("cross_fusion", model.cross_fusion),
                      ("vae", model.vae), ("classifier", model.classifier)]:
        if mod is None:
            rows[name] = {"total": 0, "trainable": 0}
            continue
        tot = sum(p.numel() for p in mod.parameters())
        tr = sum(p.numel() for p in mod.parameters() if p.requires_grad)
        rows[name] = {"total": int(tot), "trainable": int(tr)}
    rows["MODEL_TOTAL"] = {
        "total": int(sum(p.numel() for p in model.parameters())),
        "trainable": int(sum(p.numel() for p in model.parameters() if p.requires_grad)),
    }
    return rows


def run_arm(cfg: RunConfig, loaders, esm_dim, out_dir, verbose=True):
    """Trains one arm and returns metrics under all three threshold rules."""
    os.makedirs(out_dir, exist_ok=True)
    seed_everything(cfg.seed)
    train_loader, valid_loader, test_loader = loaders

    model = CrossAttnVAEGAN(cfg, esm_dim).to(DEVICE)
    disc = (Discriminator(cfg.d_model, 512).to(DEVICE)
            if (cfg.use_gan and cfg.use_latent_module) else None)

    loss_fn = (AsymmetricFocalLoss(None, 0.0, 4.0, 0.01, 0.05) if cfg.use_focal
               else nn.BCEWithLogitsLoss())

    pretrained_ids = set(id(p) for p in model.drug_encoder.bert.parameters())
    if model.protein_node_encoder.encoder is not None:
        pretrained_ids |= set(id(p) for p in model.protein_node_encoder.encoder.parameters())
    pre = [p for p in model.parameters() if p.requires_grad and id(p) in pretrained_ids]
    new = [p for p in model.parameters() if p.requires_grad and id(p) not in pretrained_ids]

    opt_main = torch.optim.AdamW(
        [{"params": pre, "lr": cfg.lr * 0.1}, {"params": new, "lr": cfg.lr}],
        weight_decay=cfg.weight_decay)
    opt_disc = (torch.optim.AdamW(disc.parameters(), lr=cfg.lr_disc,
                                  betas=(0.5, 0.999), weight_decay=1e-4)
                if disc is not None else None)
    scaler = (torch.amp.GradScaler("cuda")
              if (cfg.amp and DEVICE.type == "cuda") else None)

    warmup = torch.optim.lr_scheduler.LambdaLR(
        opt_main, lr_lambda=lambda ep: min(1.0, (ep + 1) / max(1, cfg.warmup_epochs)))
    cosine = torch.optim.lr_scheduler.CosineAnnealingWarmRestarts(
        opt_main, T_0=max(2, cfg.epochs - cfg.warmup_epochs), T_mult=1, eta_min=1e-7)

    if DEVICE.type == "cuda":
        torch.cuda.reset_peak_memory_stats()

    best_auroc, wait, best_state = -1.0, 0, None
    history = {"loss": [], "val_auroc": [], "val_auprc": [], "epoch_seconds": []}
    t_start = time.time()

    for ep in range(1, cfg.epochs + 1):
        t0 = time.time()
        tr_loss = train_one_epoch(model, disc, train_loader, opt_main, opt_disc,
                                  loss_fn, cfg, scaler)
        yv, lv = collect_logits(model, valid_loader, fast=cfg.fast_eval,
                                amp=cfg.amp, verbose=(ep == 1 and verbose))
        pv = sigmoid_np(lv)
        try:
            va = roc_auc_score(yv, pv)
            vp = average_precision_score(yv, pv)
        except Exception:
            va, vp = float("nan"), float("nan")

        dt = time.time() - t0
        history["loss"].append(tr_loss)
        history["val_auroc"].append(float(va))
        history["val_auprc"].append(float(vp))
        history["epoch_seconds"].append(float(dt))

        if verbose:
            print(f"    ep {ep:03d} | loss {tr_loss:.4f} | val AUROC {va:.4f} "
                  f"AUPRC {vp:.4f} | {dt:.1f}s")

        if va > best_auroc:
            best_auroc = va
            best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
            wait = 0
        else:
            wait += 1
            if wait >= cfg.patience:
                if verbose:
                    print(f"    early stop at epoch {ep}")
                break

        if ep <= cfg.warmup_epochs:
            warmup.step()
        else:
            cosine.step(ep - cfg.warmup_epochs)

    train_seconds = time.time() - t_start
    if best_state is not None:
        model.load_state_dict(best_state)

    # ---- raw logits from the selected model ----
    yv, lv = collect_logits(model, valid_loader, fast=cfg.fast_eval, amp=cfg.amp)
    yt, lt = collect_logits(model, test_loader, fast=cfg.fast_eval, amp=cfg.amp)

    # Platt calibration is fitted on validation only
    pv_cal = platt_calibrate(lv, yv, lv)
    pt_cal = platt_calibrate(lv, yv, lt)
    pt_raw = sigmoid_np(lt)

    th_val = best_f1_threshold(yv, pv_cal)     # corrected rule
    th_test = best_f1_threshold(yt, pt_cal)    # rule used in the released script

    results = {
        "arm": cfg.arm, "seed": cfg.seed, "dataset": cfg.dataset, "split": cfg.split,
        "config": asdict(cfg),
        "epochs_run": len(history["loss"]),
        "train_seconds": float(train_seconds),
        "sec_per_epoch": float(np.mean(history["epoch_seconds"])),
        "peak_gpu_mem_MB": (float(torch.cuda.max_memory_allocated() / 1024 ** 2)
                            if DEVICE.type == "cuda" else 0.0),
        "params": count_parameters(model),
        "n_train": len(train_loader.dataset), "n_val": len(yv), "n_test": len(yt),
        "test_prevalence": float(np.mean(yt)),
        "metrics_threshold_on_validation": compute_metrics(yt, pt_cal, th_val),
        "metrics_threshold_on_test": compute_metrics(yt, pt_cal, th_test),
        "metrics_threshold_fixed_0.5": compute_metrics(yt, pt_cal, 0.5),
        "metrics_uncalibrated_val_threshold": compute_metrics(
            yt, pt_raw, best_f1_threshold(yv, sigmoid_np(lv))),
        "calibration": expected_calibration_error(yt, pt_cal),
        "risk_coverage": risk_coverage(yt, pt_cal, th_val),
        "auroc_boot": bootstrap_ci(yt, pt_cal, "AUROC"),
        "auprc_boot": bootstrap_ci(yt, pt_cal, "AUPRC"),
        "history": history,
    }

    tag = cfg.tag()
    np.savez_compressed(os.path.join(out_dir, f"logits_{tag}.npz"),
                        y_val=yv, logit_val=lv, y_test=yt, logit_test=lt,
                        prob_test_cal=pt_cal, prob_val_cal=pv_cal)
    if cfg.save_state and best_state is not None:
        torch.save({"state_dict": best_state, "config": asdict(cfg),
                    "esm_dim": int(esm_dim) if esm_dim else None},
                   os.path.join(out_dir, f"model_{tag}.pt"))
        results["state_path"] = os.path.join(out_dir, f"model_{tag}.pt")
    with open(os.path.join(out_dir, f"result_{tag}.json"), "w") as f:
        json.dump(results, f, indent=2)

    if verbose:
        m = results["metrics_threshold_on_validation"]
        print(f"  [{cfg.arm} seed {cfg.seed}] AUROC {m['AUROC']:.4f} "
              f"AUPRC {m['AUPRC']:.4f} F1 {m['F1']:.4f} MCC {m['MCC']:.4f} "
              f"SENS {m['SENS']:.4f} SPEC {m['SPEC']:.4f} (th={m['TH']:.3f}, "
              f"selected on validation)")
    return results


# --------------------------------------------------------------------------
# interpretability
#
# The released training scripts contain no explainability code, so the two
# procedures described in the manuscript are implemented here.
#
# This follows our earlier implementation (`run_shap_latent` in the BIOSNAP
# development script): the explained quantity is the interaction PROBABILITY
# as a function of the latent code, DeepExplainer is attempted first and
# GradientExplainer is the fallback, and the background and explained sets
# are drawn from the test partition.  The differences here are that the
# latent width follows the released configuration (256, not the 128 used in
# that earlier script) and that the per-class split shown in the published
# figure is reproduced.
# --------------------------------------------------------------------------


class _Z2Prob(nn.Module):
    """Latent code -> interaction probability, shaped (N, 1) for SHAP."""

    def __init__(self, classifier):
        super().__init__()
        self.classifier = classifier

    def forward(self, z):
        return torch.sigmoid(self.classifier(z).squeeze(-1)).unsqueeze(1)


@torch.no_grad()
def collect_latents(model, loader, max_samples=None):
    """Latent codes, labels and predictions for the pairs in a loader."""
    model.eval()
    zs, ys, ps = [], [], []
    n = 0
    for b in loader:
        out = model(b["drug_ids"].to(DEVICE), b["drug_mask"].to(DEVICE),
                    b["prot_feats"].to(DEVICE), b["prot_mask"].to(DEVICE))
        zs.append(out["z"].detach().cpu())
        ys.append(b["label"])
        ps.append(out["prediction"].squeeze(-1).detach().cpu())
        n += len(b["label"])
        if max_samples is not None and n >= max_samples:
            break
    z = torch.cat(zs)[:max_samples]
    y = torch.cat(ys)[:max_samples].numpy()
    p = torch.cat(ps)[:max_samples].numpy()
    return z, y, p


def shap_latent_importance(model, loader, n_background=100, n_explain=400,
                           out_dir=".", tag="full", seed=0):
    """SHAP attributions over the latent dimensions of the classifier head.
    """
    import shap
    rng = np.random.default_rng(seed)

    z, y, _ = collect_latents(model, loader, max_samples=n_background + n_explain)
    idx = rng.permutation(len(z))
    bg = z[idx[:n_background]].to(DEVICE)
    fg = z[idx[n_background:n_background + n_explain]].to(DEVICE)
    fg_y = y[idx[n_background:n_background + n_explain]]

    z2prob = _Z2Prob(model.classifier).to(DEVICE).eval()
    try:
        explainer = shap.DeepExplainer(z2prob, bg)
        values = explainer.shap_values(fg)
        method = "DeepExplainer"
    except Exception as exc:
        print(f"  DeepExplainer failed ({type(exc).__name__}: {str(exc)[:120]})"
              f" -> falling back to GradientExplainer")
        explainer = shap.GradientExplainer(z2prob, bg)
        values = explainer.shap_values(fg)
        method = "GradientExplainer"

    if isinstance(values, list):
        values = values[0]
    values = np.squeeze(np.array(values))
    if values.ndim == 3:
        values = values[:, :, 0]

    mean_abs = np.abs(values).mean(axis=0)
    order = np.argsort(-mean_abs)
    has_pos, has_neg = bool((fg_y == 1).any()), bool((fg_y == 0).any())
    summary = pd.DataFrame({
        "latent_dim": order,
        "mean_abs_shap": mean_abs[order],
        "mean_abs_shap_positive_pairs": (np.abs(values[fg_y == 1]).mean(axis=0)[order]
                                         if has_pos else np.nan),
        "mean_abs_shap_negative_pairs": (np.abs(values[fg_y == 0]).mean(axis=0)[order]
                                         if has_neg else np.nan),
    })
    summary.to_csv(os.path.join(out_dir, f"shap_latent_importance_{tag}.csv"), index=False)
    np.savez_compressed(os.path.join(out_dir, f"shap_values_{tag}.npz"),
                        shap_values=values, latents=fg.cpu().numpy(), labels=fg_y)

    # Panel 1 reproduces the published figure: mean |SHAP| per latent dimension,
    # split by class. Panel 2 is the per-sample (beeswarm-style) view.
    top = summary.head(15)
    dims = list(top.latent_dim)
    x = np.arange(len(dims))
    fig, ax = plt.subplots(1, 2, figsize=(16, 5))
    ax[0].bar(x - 0.2, top.mean_abs_shap_positive_pairs, width=0.4,
              label="Interacting (Label=1)", color="#e8463a")
    ax[0].bar(x + 0.2, top.mean_abs_shap_negative_pairs, width=0.4,
              label="Non-Interacting (Label=0)", color="#2e8fe8")
    ax[0].set_xticks(x)
    ax[0].set_xticklabels([f"dim {d}" for d in dims], rotation=45, ha="right")
    ax[0].set_ylabel("Mean |SHAP value|")
    ax[0].set_title(f"Latent-dimension importance ({method})")
    ax[0].legend()

    fgv = fg.cpu().numpy()
    for rank, d in enumerate(dims[:12]):
        ax[1].scatter(values[:, d], np.full(len(values), rank)
                      + rng.normal(0, 0.08, len(values)),
                      c=fgv[:, d], s=6, alpha=0.6, cmap="coolwarm")
    ax[1].set_yticks(range(12))
    ax[1].set_yticklabels([f"dim {d}" for d in dims[:12]])
    ax[1].axvline(0, lw=1, color="0.4")
    ax[1].set_xlabel("SHAP value")
    ax[1].set_title("Per-sample attributions (colour = latent value)")
    for a in ax:
        a.grid(alpha=.3)
    plt.tight_layout()
    plt.savefig(os.path.join(out_dir, f"shap_latent_{tag}.png"), dpi=600)
    plt.close()

    return {"method": method, "n_explained": int(len(values)),
            "n_background": int(len(bg)), "latent_dim": int(values.shape[1]),
            "n_positive_explained": int((fg_y == 1).sum()),
            "n_negative_explained": int((fg_y == 0).sum()),
            "top_dims": [int(d) for d in order[:10]],
            "top_mean_abs": [float(v) for v in mean_abs[order[:10]]]}


@torch.no_grad()
def attention_profile(model, loader, n_pairs=8, out_dir=".", tag="full"):
    """Per-residue attention weights from the drug-to-protein direction.
    """
    if not isinstance(model.cross_fusion, BiCrossAttentionFusion):
        return {"available": False,
                "reason": "the selected fusion block does not expose per-residue attention"}
    model.eval()
    rows, mats = [], []
    done = 0
    for b in loader:
        out = model(b["drug_ids"].to(DEVICE), b["drug_mask"].to(DEVICE),
                    b["prot_feats"].to(DEVICE), b["prot_mask"].to(DEVICE),
                    need_attn=True)
        attn = out["attn"]
        if attn is None:
            return {"available": False, "reason": "attention weights were not returned"}
        attn = attn.squeeze(1).cpu().numpy()          # (B, L)
        mask = b["prot_mask"].numpy()
        for i in range(attn.shape[0]):
            L = int(mask[i].sum())
            w = attn[i, :L]
            rows.append({"pair_index": done, "label": float(b["label"][i]),
                         "n_residues": L, "max_weight": float(w.max()),
                         "argmax_residue": int(w.argmax()),
                         "entropy": float(-(w * np.log(w + 1e-12)).sum()),
                         "uniform_entropy": float(np.log(L)) if L > 1 else float("nan"),
                         "top10pct_mass": float(np.sort(w)[::-1][:max(1, L // 10)].sum())})
            mats.append(w)
            done += 1
            if done >= n_pairs:
                break
        if done >= n_pairs:
            break

    df = pd.DataFrame(rows)
    df.to_csv(os.path.join(out_dir, f"attention_summary_{tag}.csv"), index=False)
    np.savez_compressed(os.path.join(out_dir, f"attention_weights_{tag}.npz"),
                        **{f"pair_{i}": m for i, m in enumerate(mats)})

    width = max(m.shape[0] for m in mats)
    grid = np.full((len(mats), width), np.nan)
    for i, m in enumerate(mats):
        grid[i, :len(m)] = m
    fig, ax = plt.subplots(figsize=(12, 0.5 * len(mats) + 2))
    im = ax.imshow(grid, aspect="auto", cmap="viridis", interpolation="nearest")
    ax.set_xlabel("Protein residue position")
    ax.set_ylabel("Drug-target pair")
    ax.set_yticks(range(len(mats)))
    ax.set_yticklabels([f"pair {i} (y={int(r['label'])})" for i, r in df.iterrows()])
    # Deliberately NOT called a binding-site panel: no binding-site annotation
    # is used anywhere in this study.
    ax.set_title("Drug-to-protein cross-attention weight per residue")
    fig.colorbar(im, ax=ax, label="attention weight")
    plt.tight_layout()
    plt.savefig(os.path.join(out_dir, f"attention_heatmap_{tag}.png"), dpi=600)
    plt.close()

    ratio = (df.entropy / df.uniform_entropy).replace([np.inf, -np.inf], np.nan)
    return {"available": True, "n_pairs": int(len(df)),
            "mean_entropy_ratio_vs_uniform": float(ratio.mean()),
            "mean_top10pct_mass": float(df.top10pct_mass.mean()),
            "uniform_reference_top10pct_mass": 0.1}


@torch.no_grad()
def measure_inference_latency(model, loaders, esm_dim=None,
                              batch_sizes=(1, 8, 32), n_batches=20):
    """Inference latency and throughput, reported per drug-target pair.
    """
    _, _, test_loader = loaders
    ds = test_loader.dataset
    model.eval()
    rows = []
    for bs in batch_sizes:
        dl = DataLoader(ds, batch_size=bs, shuffle=False, collate_fn=collate, num_workers=0)
        times = []
        for i, b in enumerate(dl):
            if i >= n_batches:
                break
            if DEVICE.type == "cuda":
                torch.cuda.synchronize()
            t0 = time.time()
            model(b["drug_ids"].to(DEVICE), b["drug_mask"].to(DEVICE),
                  b["prot_feats"].to(DEVICE), b["prot_mask"].to(DEVICE))
            if DEVICE.type == "cuda":
                torch.cuda.synchronize()
            times.append(time.time() - t0)
        if times:
            t = float(np.median(times))
            rows.append({"batch_size": bs, "median_batch_s": t,
                         "ms_per_pair": 1000.0 * t / bs,
                         "pairs_per_second": bs / t})
    return rows


# --------------------------------------------------------------------------
# data loading and alternative splits
# --------------------------------------------------------------------------

def standardize_df(df: pd.DataFrame) -> pd.DataFrame:
    def pick(cands):
        for c in cands:
            if c in df.columns:
                return c
        return None
    dc = pick(["SMILES", "smiles", "Drug", "drug", "drug_smiles", "compound_iso_smiles"])
    pc = pick(["Target Sequence", "target_seq", "targetseq", "Protein", "protein",
               "sequence", "Sequence"])
    lc = pick(["Label", "label", "Y", "y", "interaction", "Interaction"])
    if None in (dc, pc, lc):
        raise ValueError(f"columns not found: {list(df.columns)}")
    out = pd.DataFrame({
        "smiles": df[dc].astype(str).str.strip().str.replace(" ", "", regex=False),
        "target_seq": df[pc].astype(str).str.strip().str.replace(" ", "", regex=False).str.upper(),
        "label": pd.to_numeric(df[lc], errors="coerce"),
    }).dropna()
    out["label"] = out["label"].astype(int)
    return out[(out["smiles"].str.len() > 0)
               & (out["target_seq"].str.len() > 0)].reset_index(drop=True)


def load_benchmark(root: str, dataset: str = "DAVIS", scenario: str = "") -> Dict[str, pd.DataFrame]:
    base = os.path.join(root, dataset, *(scenario.split("/") if scenario else []))
    return {sp: standardize_df(pd.read_csv(os.path.join(base, f"{sp}.csv")))
            for sp in ["train", "val", "test"]}


def make_cold_start_split(dfs: Dict[str, pd.DataFrame], mode: str, seed: int = 42,
                          test_frac: float = 0.2, val_frac: float = 0.1):
    """Builds unseen-drug / unseen-protein / unseen-both splits by partitioning
    the ENTITIES first, so no test drug (or protein, or either) ever appears in
    training.  Returns the three frames plus a verification record."""
    allp = pd.concat([dfs["train"], dfs["val"], dfs["test"]], ignore_index=True)
    rng = np.random.default_rng(seed)

    def split_entities(values):
        v = np.array(sorted(set(values)))
        rng.shuffle(v)
        n = len(v)
        n_test = max(1, int(round(test_frac * n)))
        n_val = max(1, int(round(val_frac * n)))
        return (set(v[: n - n_test - n_val]), set(v[n - n_test - n_val: n - n_test]),
                set(v[n - n_test:]))

    if mode in ("unseen_drug", "unseen_both"):
        dtr, dva, dte = split_entities(allp["smiles"])
    else:
        dtr = dva = dte = set(allp["smiles"])
    if mode in ("unseen_protein", "unseen_both"):
        ptr, pva, pte = split_entities(allp["target_seq"])
    else:
        ptr = pva = pte = set(allp["target_seq"])

    def sel(ds, ps):
        return allp[allp["smiles"].isin(ds) & allp["target_seq"].isin(ps)].reset_index(drop=True)

    tr, va, te = sel(dtr, ptr), sel(dva, pva), sel(dte, pte)
    verify = {
        "mode": mode, "seed": seed,
        "n_train": len(tr), "n_val": len(va), "n_test": len(te),
        "n_train_drugs": int(tr["smiles"].nunique()) if len(tr) else 0,
        "n_test_drugs": int(te["smiles"].nunique()) if len(te) else 0,
        "n_train_proteins": int(tr["target_seq"].nunique()) if len(tr) else 0,
        "n_test_proteins": int(te["target_seq"].nunique()) if len(te) else 0,
        "test_drugs_in_train": len(set(te["smiles"]) & set(tr["smiles"])),
        "test_prots_in_train": len(set(te["target_seq"]) & set(tr["target_seq"])),
        "val_drugs_in_train": len(set(va["smiles"]) & set(tr["smiles"])),
        "val_prots_in_train": len(set(va["target_seq"]) & set(tr["target_seq"])),
        "train_pos_rate": float(tr["label"].mean()) if len(tr) else float("nan"),
        "test_pos_rate": float(te["label"].mean()) if len(te) else float("nan"),
    }
    return {"train": tr, "val": va, "test": te}, verify


def make_scaffold_split(dfs: Dict[str, pd.DataFrame], seed: int = 42,
                        test_frac: float = 0.2, val_frac: float = 0.1):
    """Bemis-Murcko scaffold split.
    """
    from rdkit import Chem, RDLogger
    from rdkit.Chem.Scaffolds import MurckoScaffold
    RDLogger.DisableLog("rdApp.*")

    allp = pd.concat([dfs["train"], dfs["val"], dfs["test"]], ignore_index=True)
    scaf = {}
    for s in sorted(set(allp["smiles"])):
        m = Chem.MolFromSmiles(s)
        scaf[s] = (MurckoScaffold.MurckoScaffoldSmiles(mol=m, includeChirality=False)
                   if m is not None else "")
    groups: Dict[str, List[str]] = {}
    for s, sc in scaf.items():
        groups.setdefault(sc, []).append(s)

    ordered = sorted(groups.values(), key=lambda g: (-len(g), g[0]))
    n = len(allp)
    n_train = int(round((1.0 - test_frac - val_frac) * n))
    n_val = int(round(val_frac * n))
    counts = allp["smiles"].value_counts().to_dict()

    bucket = {"train": set(), "val": set(), "test": set()}
    size = {"train": 0, "val": 0, "test": 0}
    for g in ordered:
        gsz = sum(counts.get(s, 0) for s in g)
        if size["train"] + gsz <= n_train:
            tgt = "train"
        elif size["val"] + gsz <= n_val:
            tgt = "val"
        else:
            tgt = "test"
        bucket[tgt].update(g)
        size[tgt] += gsz

    out = {k: allp[allp["smiles"].isin(v)].reset_index(drop=True) for k, v in bucket.items()}
    verify = {
        "convention": "largest scaffold groups assigned to train first",
        "n_scaffold_groups": len(groups),
        "n_train": len(out["train"]), "n_val": len(out["val"]), "n_test": len(out["test"]),
        "n_train_scaffolds": len({scaf[s] for s in bucket["train"]}),
        "n_test_scaffolds": len({scaf[s] for s in bucket["test"]}),
        "scaffolds_shared_train_test": len(
            {scaf[s] for s in bucket["train"]} & {scaf[s] for s in bucket["test"]}),
        "test_drugs_in_train": len(bucket["train"] & bucket["test"]),
        "train_pos_rate": float(out["train"]["label"].mean()) if len(out["train"]) else float("nan"),
        "test_pos_rate": float(out["test"]["label"].mean()) if len(out["test"]) else float("nan"),
    }
    return out, verify


def make_hard_negative_split(dfs: Dict[str, pd.DataFrame], seed: int = 42):
    """Alternative negative sampling for the TRAINING set.
    """
    from rdkit import Chem, DataStructs, RDLogger
    from rdkit.Chem import AllChem
    RDLogger.DisableLog("rdApp.*")
    rng = np.random.default_rng(seed)

    tr = dfs["train"]
    pos = tr[tr["label"] == 1]
    n_neg = int((tr["label"] == 0).sum())
    drugs = sorted(set(tr["smiles"]))
    gen = AllChem.GetMorganGenerator(radius=2, fpSize=2048)
    fps = {}
    for s in drugs:
        m = Chem.MolFromSmiles(s)
        fps[s] = gen.GetFingerprint(m) if m is not None else None

    binders: Dict[str, List[str]] = {}
    for _, r in pos.iterrows():
        binders.setdefault(r["target_seq"], []).append(r["smiles"])

    known = set(zip(tr["smiles"], tr["target_seq"]))
    cands = []
    for prot, bs in binders.items():
        bset = set(bs)
        bfps = [fps[b] for b in bset if fps[b] is not None]
        sims = []
        for s in drugs:
            if s in bset or fps[s] is None or (s, prot) in known:
                continue
            best = max((DataStructs.TanimotoSimilarity(fps[s], bf) for bf in bfps),
                       default=0.0)
            sims.append((best, s, prot))
        sims.sort(key=lambda t: -t[0])
        cands.extend(sims[: max(1, len(bs))])

    cands.sort(key=lambda t: -t[0])
    chosen = cands[:n_neg]
    n_padded = 0
    if len(chosen) < n_neg and cands:
        # Not enough distinct hard negatives exist; the shortfall is filled by
        # sampling with replacement.  The count is reported so the duplication
        # is visible rather than hidden.
        extra = [cands[i] for i in rng.integers(0, len(cands), n_neg - len(chosen))]
        n_padded = len(extra)
        chosen = chosen + extra

    neg_df = pd.DataFrame([{"smiles": s, "target_seq": p, "label": 0} for _, s, p in chosen])
    new_train = pd.concat([pos, neg_df], ignore_index=True).sample(
        frac=1.0, random_state=seed).reset_index(drop=True)
    sims_only = [c[0] for c in chosen]
    verify = {
        "n_positive": int(len(pos)),
        "n_hard_negative": int(len(neg_df)),
        "n_distinct_candidates": int(len(cands)),
        "n_filled_by_resampling": int(n_padded),
        "mean_tanimoto_to_nearest_binder": float(np.mean(sims_only)) if sims_only else float("nan"),
        "median_tanimoto": float(np.median(sims_only)) if sims_only else float("nan"),
        "min_tanimoto": float(np.min(sims_only)) if sims_only else float("nan"),
        "max_tanimoto": float(np.max(sims_only)) if sims_only else float("nan"),
    }
    return {"train": new_train, "val": dfs["val"], "test": dfs["test"]}, verify


def build_loaders(dfs, store: FeatureStore, cfg: RunConfig):
    store.build_proteins(pd.concat([dfs[s] for s in dfs])["target_seq"].tolist())
    store.build_drugs(pd.concat([dfs[s] for s in dfs])["smiles"].tolist())

    def mk(df, shuffle, drop_last, bs):
        return DataLoader(PairDataset(df, store), batch_size=bs, shuffle=shuffle,
                          num_workers=0, collate_fn=collate, drop_last=drop_last,
                          pin_memory=(DEVICE.type == "cuda"))

    return (mk(dfs["train"], True, True, cfg.batch_size),
            mk(dfs["val"], False, False, cfg.eval_batch_size),
            mk(dfs["test"], False, False, cfg.eval_batch_size))


# --------------------------------------------------------------------------
# arm definitions
# --------------------------------------------------------------------------

def arm_configs(base: RunConfig, which: str = "ablation") -> List[RunConfig]:
    import copy

    def var(arm, **kw):
        c = copy.deepcopy(base)
        c.arm = arm
        for k, v in kw.items():
            setattr(c, k, v)
        return c

    if which == "ablation":
        return [
            var("full"),
            var("no_cross_attention", use_cross_attention=False, fusion="concat"),
            var("no_graphbert", use_graphbert=False),
            var("no_vae", use_vae=False),
            var("no_gan", use_gan=False),
            var("no_vae_gan", use_latent_module=False, use_vae=False, use_gan=False),
            var("no_cosine_classifier", use_cosine_classifier=False),
            var("no_contrastive", use_contrastive=False, w_con=0.0),
            var("no_mixup", use_mixup=False, p_mixup=0.0),
            var("no_focal_loss", use_focal=False),
        ]
    if which == "fusion":
        return [
            var("fusion_bicross", fusion="bicross", use_cross_attention=True),
            var("fusion_concat", fusion="concat", use_cross_attention=False),
            var("fusion_gated", fusion="gated", use_cross_attention=True),
            var("fusion_selfattn", fusion="selfattn", use_cross_attention=True),
        ]
    if which == "adv_weight":
        return [var(f"w_adv_{w}", w_adv=w) for w in (0.0, 0.25, 0.5, 0.75)]
    if which == "latent_dim":
        return [var(f"latent_{d}", latent_dim=d) for d in (64, 128, 256, 512)]
    raise ValueError(which)


METRIC_COLS = ["AUROC", "AUPRC", "F1", "ACC", "MCC", "SENS", "SPEC", "TH"]


def summarise(results: List[Dict[str, Any]],
              rule: str = "metrics_threshold_on_validation"):
    """Returns (per_run_df, mean_std_df). Empty frames if there are no results."""
    rows = []
    for r in results:
        m = r[rule]
        rows.append({"arm": r["arm"], "seed": r["seed"], "split": r["split"],
                     **{k: m[k] for k in METRIC_COLS},
                     "AUPRC_over_baseline": m.get("AUPRC_over_baseline", float("nan")),
                     "epochs_run": r.get("epochs_run", float("nan")),
                     "sec_per_epoch": r["sec_per_epoch"],
                     "peak_gpu_mem_MB": r["peak_gpu_mem_MB"],
                     "params_trainable": r["params"]["MODEL_TOTAL"]["trainable"]})
    df = pd.DataFrame(rows)
    if df.empty:
        return df, df
    agg = (df.groupby("arm")[METRIC_COLS].agg(["mean", "std"]).round(4))
    return df, agg


def delta_table(per_run: pd.DataFrame, reference: str = "full") -> pd.DataFrame:
    """Mean +/- std per arm plus the change relative to the reference arm."""
    if per_run.empty or reference not in set(per_run["arm"]):
        return pd.DataFrame()
    g = per_run.groupby("arm")[METRIC_COLS]
    mean, std = g.mean(), g.std().fillna(0.0)
    rows = []
    for arm in mean.index:
        row = {"arm": arm}
        for c in ["AUROC", "AUPRC", "F1", "MCC", "SENS", "SPEC"]:
            row[c] = f"{mean.loc[arm, c]:.4f}+/-{std.loc[arm, c]:.4f}"
            row[f"d{c}"] = round(float(mean.loc[arm, c] - mean.loc[reference, c]), 4)
        rows.append(row)
    out = pd.DataFrame(rows).set_index("arm")
    return out.reindex([reference] + [a for a in out.index if a != reference])
