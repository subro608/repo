"""Wav2Vec2 backbone — contrastive SSL with optional XYZ/dist_contrastive auxiliary loss.

Wraps HuggingFace Wav2Vec2ForPreTraining with the contrastive masked
prediction objective from the Lfp2vec paper. Optionally adds:
  - XYZ coordinate prediction head (anti-collapse regularizer)
  - Soft distance-weighted contrastive loss (spatially ground embeddings)
  - Pairwise distance prediction loss

L_total = ssl_lambda * L_contrastive + xyz_lambda * L_xyz
        + dist_lambda * L_dist + distpred_lambda * L_distpred

Set ssl_lambda=0.0 to disable InfoNCE entirely (spatial-only mode).
In spatial-only mode the expensive masked forward pass is skipped;
only the encoder trunk runs, saving ~40% compute.
"""

from typing import Any, Dict, List, Optional

import torch
import torch.nn as nn
import torch.nn.functional as F

from transformers import Wav2Vec2Config, Wav2Vec2ForPreTraining
from transformers.models.wav2vec2.modeling_wav2vec2 import (
    _compute_mask_indices,
    _sample_negative_indices,
)

from backbones.base import BackboneBase


class Wav2Vec2Backbone(BackboneBase):
    """Wav2Vec2 backbone for SSL pretraining on LFP signals.

    Wraps HuggingFace Wav2Vec2ForPreTraining with the contrastive masked
    prediction objective from the Lfp2vec paper.

    Optional XYZ auxiliary loss forces spatially-grounded representations
    by predicting electrode CCF coordinates from mean-pooled embeddings.
    """

    def __init__(self, config: dict):
        super().__init__()

        self._hidden_dim = config.get("hidden_size", 768)

        w2v2_config = Wav2Vec2Config(
            vocab_size=32,
            hidden_size=self._hidden_dim,
            num_hidden_layers=config.get("num_hidden_layers", 12),
            num_attention_heads=config.get("num_attention_heads", 12),
            intermediate_size=config.get("intermediate_size", 3072),
            hidden_act="gelu",
            hidden_dropout=config.get("hidden_dropout", 0.1),
            attention_dropout=config.get("attention_dropout", 0.1),
            final_dropout=config.get("final_dropout", 0.0),
            initializer_range=0.02,
            layer_norm_eps=1e-12,
            feat_extract_norm="group",
            feat_proj_dropout=0.0,
            feat_extract_activation="gelu",
            feat_quantizer_dropout=0.0,
            conv_dim=(512, 512, 512, 512, 512, 512, 512),
            conv_stride=(5, 2, 2, 2, 2, 2, 2),
            conv_kernel=(10, 3, 3, 3, 3, 2, 2),
            conv_bias=False,
            num_conv_pos_embeddings=128,
            num_conv_pos_embeddings_groups=16,
            apply_spec_augment=True,
            mask_time_prob=config.get("mask_time_prob", 0.065),
            mask_time_length=config.get("mask_time_length", 10),
            mask_time_min_masks=2,
            mask_feature_prob=0.0,
            mask_feature_length=10,
            num_codevectors_per_group=int(config.get("num_codevectors_per_group", 320)),
            num_codevector_groups=int(config.get("num_codevector_groups", 2)),
            contrastive_logits_temperature=float(config.get("contrastive_temperature", 0.1)),
            num_negatives=config.get("num_negatives", 100),
            codevector_dim=256,
            proj_codevector_dim=256,
            diversity_loss_weight=float(config.get("diversity_loss_weight", 0.1)),
            ctc_loss_reduction="sum",
            ctc_zero_infinity=False,
            use_weighted_layer_sum=False,
            classifier_proj_size=256,
        )

        pretrained_id = config.get("pretrained_model", "facebook/wav2vec2-base")
        rand_init = config.get("rand_init", False)

        if rand_init or pretrained_id is None:
            self.model = Wav2Vec2ForPreTraining(w2v2_config)
        else:
            self.model = Wav2Vec2ForPreTraining.from_pretrained(
                pretrained_id, config=w2v2_config, ignore_mismatched_sizes=True
            )

        self._cached_seq_len: Optional[int] = None

        # Partial encoder freezing: freeze all but top-k transformer layers.
        # unfreeze_top_k_layers=num_hidden_layers (default) → fully unfrozen
        # unfreeze_top_k_layers=0 → whole encoder frozen; only aux heads train
        self._num_encoder_layers = int(config.get("num_hidden_layers", 12))
        unfreeze_k = int(config.get("unfreeze_top_k_layers", self._num_encoder_layers))
        unfreeze_k = max(0, min(unfreeze_k, self._num_encoder_layers))
        if unfreeze_k < self._num_encoder_layers:
            self.model.wav2vec2.encoder.requires_grad_(False)
            if unfreeze_k > 0:
                for layer in self.model.wav2vec2.encoder.layers[-unfreeze_k:]:
                    layer.requires_grad_(True)
                self.model.wav2vec2.encoder.layer_norm.requires_grad_(True)
            print(f"[wav2vec2] Partial freeze: top {unfreeze_k}/{self._num_encoder_layers} layers unfrozen")

        # XYZ coordinate prediction head (anti-collapse auxiliary loss)
        self.xyz_lambda = float(config.get("xyz_lambda", 0.0))
        _coord_dim_for_xyz = int(config.get("coord_dim", 3))
        if self.xyz_lambda > 0 and _coord_dim_for_xyz < 3:
            raise ValueError(
                f"xyz_lambda={self.xyz_lambda} requires 3D CCF coords but coord_dim={_coord_dim_for_xyz}. "
                "Set xyz_lambda=0 when using 2D probe coords (channels_csv)."
            )
        self.xyz_head = nn.Sequential(
            nn.Linear(self._hidden_dim, 128),
            nn.GELU(),
            nn.Linear(128, 3),
        )
        # Register normalization stats (computed on first batch if needed)
        self.register_buffer("xyz_mean", torch.zeros(3))
        self.register_buffer("xyz_std", torch.ones(3))
        self.register_buffer("xyz_stats_initialized", torch.tensor(False))

        # InfoNCE contrastive loss weight (set to 0 for spatial-only mode)
        self.ssl_lambda = float(config.get("ssl_lambda", 1.0))

        # Soft distance-weighted contrastive loss
        self.dist_lambda = float(config.get("dist_lambda", 0.0))
        self.dist_temperature = float(config.get("dist_temperature", 0.2))
        self.dist_sigma = float(config.get("dist_sigma", 500.0))  # µm

        # MoCo-style memory queue for dist_contrastive (extends negatives beyond batch)
        self.queue_size = int(config.get("queue_size", 0))
        self.coord_dim = int(config.get("coord_dim", 3))  # 3=CCF, 2=probe shank (horiz,vert)
        if self.queue_size > 0:
            D = self._hidden_dim
            self.register_buffer("queue", F.normalize(torch.randn(self.queue_size, D), dim=1))
            self.register_buffer("queue_coords", torch.zeros(self.queue_size, self.coord_dim))
            self.register_buffer("queue_ptr", torch.zeros(1, dtype=torch.long))
            self.register_buffer("queue_filled", torch.zeros(1, dtype=torch.long))

        # Pairwise distance prediction loss (regression MLP)
        self.distpred_lambda = float(config.get("distpred_lambda", 0.0))
        if self.distpred_lambda > 0:
            D = self._hidden_dim
            self.dist_pred_head = nn.Sequential(
                nn.Linear(2 * D, 256),
                nn.GELU(),
                nn.Linear(256, 64),
                nn.GELU(),
                nn.Linear(64, 1),
            )

        # VICReg: variance + covariance regularization (Bardes et al. 2021, arxiv:2105.04906)
        # Prevents representational collapse by enforcing diversity across embedding dimensions.
        # var term: pushes per-dim std >= gamma (hinge loss)
        # cov term: penalizes off-diagonal covariance (decororrelation)
        self.vicreg_var_coeff = float(config.get("vicreg_var_coeff", 0.0))
        self.vicreg_cov_coeff = float(config.get("vicreg_cov_coeff", 0.0))
        self.vicreg_gamma = float(config.get("vicreg_gamma", 1.0))  # target std per dim

        # normalize_context: L2-normalize project_hid output before contrastive comparison.
        # Bounds embedding space to unit sphere — prevents magnitude collapse.
        self.normalize_context = bool(config.get("normalize_context", False))
        if self.normalize_context:
            def _proj_norm_hook(module, input, output):
                return F.normalize(output, dim=-1)
            self._proj_norm_hook_handle = (
                self.model.project_hid.register_forward_hook(_proj_norm_hook)
            )

        # Masked reconstruction loss (MAE/BERT style — no contrastive, no negatives).
        # Single forward pass: masked input → transformer → decode → MSE vs projected CNN features.
        # Targets = feature_projection output at unmasked positions (768-dim, stop-grad).
        # Decoder: 768 → 768 linear (predicts what unmasked token embedding looked like).
        # NOTE: prone to collapse without VICReg — use vicreg_var_coeff > 0 if needed.
        self.recon_lambda = float(config.get("recon_lambda", 0.0))
        if self.recon_lambda > 0:
            self.recon_decoder = nn.Linear(self._hidden_dim, self._hidden_dim)

        # Gumbel logit clamp: prevents weight_proj outputs from growing → ±inf → NaN in
        # gumbel_softmax. Clamps the linear projection that produces per-code logits.
        # Set gumbel_logit_clamp > 0 to enable (e.g. 10.0). Disabled by default (0 = off).
        _gumbel_clamp = float(config.get("gumbel_logit_clamp", 0.0))
        if _gumbel_clamp > 0 and not config.get("bypass_quantizer", False):
            def _clamp_hook(module, input, output):
                return torch.clamp(output, -_gumbel_clamp, _gumbel_clamp)
            self._gumbel_clamp_hook = (
                self.model.quantizer.weight_proj.register_forward_hook(_clamp_hook)
            )
            print(f"[wav2vec2] Gumbel logit clamp: ±{_gumbel_clamp}")

        # bypass_quantizer: two-pass stop-grad predictive coding (BENDR/DirectCLR style).
        # Unmasked encoder pass (stop-grad) provides targets; masked pass provides queries.
        # InfoNCE over full B×T negative pool (~6000 negatives). Eliminates Gumbel collapse.
        self.bypass_quantizer = bool(config.get("bypass_quantizer", False))
        # Temperature for bypass contrastive loss — searched separately since bypass uses
        # ~6000 negatives vs original 100 (default 0.1 was calibrated for 100 negatives).
        self._bypass_temperature = float(config.get("contrastive_temperature",
                                                     self.model.config.contrastive_logits_temperature))

        # Per-epoch collapse stat accumulators — reset each epoch via reset_collapse_stats()
        self._acc_stats: dict = {}
        self._acc_n: int = 0

    @property
    def hidden_dim(self) -> int:
        return self._hidden_dim

    @property
    def needs_resampling(self) -> bool:
        return True

    @property
    def encoder(self):
        """Alias for wav2vec2 encoder (compatibility with finetune code)."""
        return self.model.wav2vec2.encoder

    @torch.no_grad()
    def _init_xyz_stats(self, coords: torch.Tensor):
        """Compute z-score normalization stats from first batch of coords."""
        self.xyz_mean.copy_(coords.mean(dim=0))
        std = coords.std(dim=0)
        std[std < 1e-6] = 1.0  # prevent division by zero
        self.xyz_std.copy_(std)
        self.xyz_stats_initialized.fill_(True)

    def _normalize_xyz(self, coords: torch.Tensor) -> torch.Tensor:
        """Z-score normalize coordinates."""
        return (coords - self.xyz_mean) / self.xyz_std

    def _compute_masks(
        self, input_values: torch.Tensor
    ) -> tuple:
        batch_size, raw_seq_len = input_values.shape
        device = input_values.device

        if self._cached_seq_len is None:
            with torch.no_grad():
                self._cached_seq_len = int(
                    self.model._get_feat_extract_output_lengths(raw_seq_len).item()
                )

        seq_len = self._cached_seq_len

        mask_time_indices = _compute_mask_indices(
            (batch_size, seq_len),
            mask_prob=self.model.config.mask_time_prob,
            mask_length=self.model.config.mask_time_length,
        )
        sampled_negatives = _sample_negative_indices(
            (batch_size, seq_len),
            num_negatives=self.model.config.num_negatives,
            mask_time_indices=mask_time_indices,
        )

        mask_time_indices = torch.from_numpy(mask_time_indices).to(device)
        sampled_negatives = torch.from_numpy(sampled_negatives).to(device)

        return mask_time_indices, sampled_negatives

    # ------------------------------------------------------------------ #
    # Collapse diagnostics                                                #
    # ------------------------------------------------------------------ #

    def reset_collapse_stats(self):
        """Reset per-epoch collapse stat accumulators (call at start of each epoch)."""
        self._acc_stats = {}
        self._acc_n = 0

    def get_collapse_stats(self) -> dict:
        """Return mean accumulated collapse stats since last reset_collapse_stats()."""
        if self._acc_n == 0:
            return {}
        return {k: v / self._acc_n for k, v in self._acc_stats.items()}

    @staticmethod
    def _compute_vicreg_loss(z: torch.Tensor, gamma: float = 1.0):
        """VICReg variance + covariance regularization (Bardes et al. 2021).

        Args:
            z: [B, D] encoder embeddings (NOT l2-normalized)
            gamma: target std per dimension (default 1.0)

        Returns:
            (var_loss, cov_loss) — both scalar tensors on same device as z
        """
        N, D = z.shape
        if N < 2:
            zero = torch.tensor(0.0, device=z.device)
            return zero, zero
        z = z - z.mean(dim=0)  # center
        # Variance term: penalize dimensions where std < gamma
        std = torch.sqrt(z.var(dim=0) + 1e-4)
        var_loss = F.relu(gamma - std).mean()
        # Covariance term: penalize off-diagonal entries of normalized covariance
        cov = (z.T @ z) / (N - 1)  # [D, D]
        diag_mask = torch.eye(D, device=z.device, dtype=torch.bool)
        cov_loss = cov.masked_fill(diag_mask, 0.0).pow(2).sum() / D
        return var_loss, cov_loss

    @torch.no_grad()
    def _enqueue_and_dequeue(self, embeds: torch.Tensor, coords: torch.Tensor):
        """Update MoCo memory queue with current batch (FIFO, wraparound)."""
        Q = self.queue_size
        embeds_norm = F.normalize(embeds.detach().float(), dim=1)
        coords_f = coords.detach().float()

        # If batch larger than queue, keep only the last Q items
        if embeds_norm.shape[0] > Q:
            embeds_norm = embeds_norm[-Q:]
            coords_f = coords_f[-Q:]

        B = embeds_norm.shape[0]
        ptr = int(self.queue_ptr)

        end = min(ptr + B, Q)
        first = end - ptr
        self.queue[ptr:end] = embeds_norm[:first]
        self.queue_coords[ptr:end] = coords_f[:first]

        if first < B:  # wraparound
            rem = B - first
            self.queue[:rem] = embeds_norm[first:]
            self.queue_coords[:rem] = coords_f[first:]

        self.queue_ptr[0] = (ptr + B) % Q
        self.queue_filled[0] = min(int(self.queue_filled) + B, Q)

    def _compute_dist_contrastive_loss(
        self, chunk_embeds: torch.Tensor, coords: torch.Tensor,
    ) -> torch.Tensor:
        """Soft distance-weighted contrastive loss on embeddings.

        Uses Gaussian kernel over pairwise Euclidean distances as soft targets.
        Optionally extends negatives with MoCo memory queue if queue_size > 0.
        """
        z = F.normalize(chunk_embeds, dim=-1)  # [B, D]
        B = z.shape[0]
        if B < 2:
            return torch.tensor(0.0, device=z.device)

        # Extend keys with memory queue (if enabled and has entries)
        if self.queue_size > 0 and int(self.queue_filled) > 0:
            filled = int(self.queue_filled)
            queue_z = self.queue[:filled].to(z.dtype)
            queue_c = self.queue_coords[:filled].to(z.dtype)
            all_z = torch.cat([z, queue_z], dim=0)               # [B+Q, D]
            all_c = torch.cat([coords.float(), queue_c], dim=0)  # [B+Q, 3]
        else:
            all_z = z
            all_c = coords.float()

        K = all_z.shape[0]

        sim_matrix = z @ all_z.T / self.dist_temperature  # [B, K]
        diag_mask = torch.zeros(B, K, device=z.device, dtype=torch.bool)
        diag_mask[:, :B] = torch.eye(B, device=z.device, dtype=torch.bool)
        sim_matrix = sim_matrix.masked_fill(diag_mask, float("-inf"))
        log_probs = F.log_softmax(sim_matrix, dim=-1)  # [B, K]

        with torch.no_grad():
            diff = coords.float().unsqueeze(1) - all_c.unsqueeze(0)  # [B, K, 3]
            dist_sq = (diff ** 2).sum(dim=-1)                         # [B, K]
            soft_target = torch.exp(-dist_sq / (2.0 * self.dist_sigma ** 2))
            soft_target.masked_fill_(diag_mask, 0.0)
            row_sums = soft_target.sum(dim=-1, keepdim=True).clamp(min=1e-8)
            soft_target = soft_target / row_sums  # [B, K]

        log_probs = log_probs.masked_fill(diag_mask, 0.0)
        loss = -(soft_target * log_probs).sum(dim=-1).mean()
        return loss

    def _compute_pairwise_dist_loss(
        self, chunk_embeds: torch.Tensor, coords: torch.Tensor,
    ) -> torch.Tensor:
        """Pairwise distance prediction loss.

        Samples B random pairs from the batch, concatenates their embeddings,
        and regresses the log-scaled Euclidean distance between CCF coordinates.
        """
        B = chunk_embeds.shape[0]
        if B < 2:
            return (chunk_embeds * 0.0).sum()  # differentiable zero

        # Sample B random pairs (i, j) where i != j
        idx_i = torch.randint(0, B, (B,), device=chunk_embeds.device)
        idx_j = torch.randint(0, B - 1, (B,), device=chunk_embeds.device)
        idx_j = idx_j + (idx_j >= idx_i).long()  # shift to avoid self-pairs

        # Concatenate pair embeddings
        z_i = chunk_embeds[idx_i]  # [B, D]
        z_j = chunk_embeds[idx_j]  # [B, D]
        pair_embeds = torch.cat([z_i, z_j], dim=-1)  # [B, 2*D]

        # Predict distance
        pred_dist = self.dist_pred_head(pair_embeds).squeeze(-1)  # [B]

        # Target: log(1 + euclidean_distance)
        with torch.no_grad():
            coord_diff = coords[idx_i] - coords[idx_j]  # [B, 3]
            euclidean_dist = torch.sqrt((coord_diff ** 2).sum(dim=-1) + 1e-8)
            target_dist = torch.log1p(euclidean_dist)

        return F.mse_loss(pred_dist, target_dist)

    def _compute_bypass_contrastive_loss(
        self, input_values: torch.Tensor, mask_time_indices: torch.Tensor
    ):
        """Two-pass stop-grad InfoNCE (BENDR/DirectCLR style).

        Pass 1 (no_grad): unmasked encoder → project_hid → L2-normalize → targets.
        Pass 2 (grad):    masked encoder  → project_hid → L2-normalize → queries.
        InfoNCE over full B×T negative pool (all positions in batch).

        Returns:
            (loss, query_hidden): loss is scalar; query_hidden is [B, T, D] for VICReg.
        """
        B = input_values.shape[0]
        device = input_values.device
        if self._cached_seq_len is None:
            with torch.no_grad():
                self._cached_seq_len = int(
                    self.model._get_feat_extract_output_lengths(input_values.shape[1]).item()
                )
        seq_len = self._cached_seq_len
        empty_mask = torch.zeros(B, seq_len, dtype=torch.bool, device=device)

        with torch.no_grad():
            target_hidden = self.model.wav2vec2(
                input_values, mask_time_indices=empty_mask
            ).last_hidden_state                          # [B, T, D]
            target_proj = self.model.project_hid(target_hidden)  # hook normalizes if set
            target_proj = F.normalize(target_proj, dim=-1)

        query_hidden = self.model.wav2vec2(
            input_values, mask_time_indices=mask_time_indices
        ).last_hidden_state                              # [B, T, D]
        query_proj = self.model.project_hid(query_hidden)
        query_proj = F.normalize(query_proj, dim=-1)

        mask = mask_time_indices.bool()                  # [B, T]
        q = query_proj[mask]                             # [N_masked, D]
        if q.shape[0] == 0:
            zero = torch.tensor(0.0, device=device, requires_grad=True)
            return zero, query_hidden

        t_all = target_proj.reshape(-1, target_proj.shape[-1])  # [B*T, D]
        pos_idx = mask.reshape(-1).nonzero(as_tuple=True)[0]    # [N_masked]

        logits = q @ t_all.T / self._bypass_temperature          # [N_masked, B*T]
        loss = F.cross_entropy(logits, pos_idx)
        return loss, query_hidden

    def _compute_recon_loss(self, input_values: torch.Tensor,
                             mask_time_indices: torch.Tensor) -> torch.Tensor:
        """Single-pass masked reconstruction loss (MAE/BERT style).

        Targets = feature_projection output (768-dim, stop-grad).
        Decoder predicts masked token embeddings from transformer output.
        MSE loss computed only at masked positions.
        """
        with torch.no_grad():
            feat = self.model.wav2vec2.feature_extractor(input_values)  # [B, 512, T_feat]
            feat = feat.transpose(1, 2)                                   # [B, T_feat, 512]
            targets, _ = self.model.wav2vec2.feature_projection(feat)    # [B, T_feat, 768]
            targets = targets.detach()

        encoder_out = self.model.wav2vec2(
            input_values, mask_time_indices=mask_time_indices
        )
        hidden = encoder_out.last_hidden_state                            # [B, T_feat, 768]
        predicted = self.recon_decoder(hidden)                            # [B, T_feat, 768]

        mask_bool = mask_time_indices.bool()                              # [B, T_feat]
        if mask_bool.sum() == 0:
            return torch.tensor(0.0, device=input_values.device)
        return F.mse_loss(predicted[mask_bool], targets[mask_bool])

    def ssl_forward(self, input_values: torch.Tensor,
                    coords: Optional[torch.Tensor] = None) -> torch.Tensor:
        """Contrastive SSL forward pass with optional spatial/VICReg auxiliary losses.

        Args:
            input_values: [B, T] raw waveform (already resampled to 16kHz)
            coords: [B, 3] optional XYZ coordinates for spatial losses

        Returns:
            Scalar combined loss.  Also updates self._acc_stats / self._acc_n with
            per-batch collapse diagnostics (codebook_perplexity, mean_std_z,
            vicreg_var, vicreg_cov) — read via get_collapse_stats() after each epoch.
        """
        xyz_loss = torch.tensor(0.0, device=input_values.device)
        dist_loss = torch.tensor(0.0, device=input_values.device)
        distpred_loss = torch.tensor(0.0, device=input_values.device)
        contrastive_loss = torch.tensor(0.0, device=input_values.device)
        vicreg_var_loss = torch.tensor(0.0, device=input_values.device)
        vicreg_cov_loss = torch.tensor(0.0, device=input_values.device)
        recon_loss = torch.tensor(0.0, device=input_values.device)

        chunk_embeds: Optional[torch.Tensor] = None
        needs_vicreg = self.vicreg_var_coeff > 0 or self.vicreg_cov_coeff > 0

        mask_time_indices = None
        if self.ssl_lambda > 0 or self.recon_lambda > 0:
            mask_time_indices, sampled_negatives = self._compute_masks(input_values)

            if self.ssl_lambda > 0:
                if self.bypass_quantizer:
                    # Two-pass stop-grad predictive coding — no Gumbel quantizer
                    contrastive_loss, bypass_hidden = self._compute_bypass_contrastive_loss(
                        input_values, mask_time_indices
                    )
                    if needs_vicreg and chunk_embeds is None:
                        chunk_embeds = bypass_hidden.mean(dim=1)  # [B, D]
                else:
                    outputs = self.model(
                        input_values=input_values,
                        mask_time_indices=mask_time_indices,
                        sampled_negative_indices=sampled_negatives,
                        output_hidden_states=needs_vicreg,
                    )
                    contrastive_loss = outputs.loss

                    # Track quantizer collapse: perplexity < 10 → codebook underutilized
                    # Guard: skip NaN perplexity (from NaN-loss batches) to avoid poisoning accumulator
                    if hasattr(outputs, 'codevector_perplexity') and outputs.codevector_perplexity is not None:
                        perp = float(outputs.codevector_perplexity.item())
                        if perp == perp:  # NaN != NaN, so this skips NaN
                            self._acc_stats['codebook_perplexity'] = (
                                self._acc_stats.get('codebook_perplexity', 0.0) + perp)

                    # Grab encoder hidden states from masked forward (no second pass needed)
                    if needs_vicreg and outputs.hidden_states is not None:
                        chunk_embeds = outputs.hidden_states[-1].mean(dim=1)  # [B, D]

            if self.recon_lambda > 0:
                recon_loss = self._compute_recon_loss(input_values, mask_time_indices)

        needs_spatial = (self.xyz_lambda > 0 or self.dist_lambda > 0
                         or self.distpred_lambda > 0) and coords is not None
        if needs_spatial or (needs_vicreg and chunk_embeds is None):
            # Unmasked encoder pass (spatial-only mode or vicreg without ssl)
            encoder_out = self.model.wav2vec2(input_values)
            chunk_embeds = encoder_out.last_hidden_state.mean(dim=1)  # [B, D]

        if chunk_embeds is not None:
            # Track encoder collapse diagnostics (healthy: std~0.5-1.5, cosine<0.5, rank>10)
            with torch.no_grad():
                std_z = float(chunk_embeds.std(dim=0).mean().item())
                self._acc_stats['mean_std_z'] = (
                    self._acc_stats.get('mean_std_z', 0.0) + std_z)

                # Avg pairwise cosine similarity (→1.0 on collapse) — use abs() to match
                # existing codebase (analyze_raytune_embeddings.py, train_ssl.py)
                if chunk_embeds.shape[0] > 1:
                    z_norm = F.normalize(chunk_embeds, dim=-1)
                    sim_matrix = z_norm @ z_norm.T
                    mask = ~torch.eye(z_norm.shape[0], dtype=torch.bool, device=z_norm.device)
                    avg_cosine = float(sim_matrix[mask].abs().mean().item())
                    self._acc_stats['avg_cosine_sim'] = (
                        self._acc_stats.get('avg_cosine_sim', 0.0) + avg_cosine)

                # Effective rank: exp(entropy of centered covariance eigenspectrum)
                # Centered to match analyze_raytune_embeddings.py and train_ssl.py
                if chunk_embeds.shape[0] > 1:
                    try:
                        z_c = chunk_embeds.float() - chunk_embeds.float().mean(dim=0)
                        s = torch.linalg.svdvals(z_c)
                        s = s ** 2  # eigenvalues of covariance (unnormalized)
                        s = s / (s.sum() + 1e-8)
                        eff_rank = float(torch.exp(-(s * torch.log(s + 1e-8)).sum()).item())
                        self._acc_stats['effective_rank'] = (
                            self._acc_stats.get('effective_rank', 0.0) + eff_rank)
                    except Exception:
                        pass

            if needs_spatial and coords is not None:
                if self.xyz_lambda > 0:
                    if not self.xyz_stats_initialized:
                        self._init_xyz_stats(coords)
                    pred_xyz = self.xyz_head(chunk_embeds)
                    target_xyz = self._normalize_xyz(coords)
                    xyz_loss = F.mse_loss(pred_xyz, target_xyz)

                if self.dist_lambda > 0:
                    dist_loss = self._compute_dist_contrastive_loss(chunk_embeds, coords)
                    if self.queue_size > 0 and self.training:
                        self._enqueue_and_dequeue(chunk_embeds, coords)

                if self.distpred_lambda > 0:
                    distpred_loss = self._compute_pairwise_dist_loss(chunk_embeds, coords)

            if needs_vicreg:
                vicreg_var_loss, vicreg_cov_loss = self._compute_vicreg_loss(
                    chunk_embeds, self.vicreg_gamma)
                self._acc_stats['vicreg_var'] = (
                    self._acc_stats.get('vicreg_var', 0.0) + vicreg_var_loss.item())
                self._acc_stats['vicreg_cov'] = (
                    self._acc_stats.get('vicreg_cov', 0.0) + vicreg_cov_loss.item())

        self._acc_n += 1

        loss = (self.ssl_lambda * contrastive_loss + self.xyz_lambda * xyz_loss
                + self.dist_lambda * dist_loss + self.distpred_lambda * distpred_loss
                + self.recon_lambda * recon_loss
                + self.vicreg_var_coeff * vicreg_var_loss
                + self.vicreg_cov_coeff * vicreg_cov_loss)
        return loss

    def encode(self, input_values: torch.Tensor) -> torch.Tensor:
        outputs = self.model.wav2vec2(input_values)
        hidden_states = outputs.last_hidden_state  # [B, seq_len, hidden_dim]
        return hidden_states.mean(dim=1)  # [B, hidden_dim]

    def get_optimizer_params(self, lr: float) -> List[Dict[str, Any]]:
        """Return optimizer params — model + all aux heads with separate LR groups."""
        has_aux = self.xyz_lambda > 0 or self.distpred_lambda > 0 or self.recon_lambda > 0
        if has_aux:
            model_params = [p for p in self.model.parameters() if p.requires_grad]
            groups = [{"params": model_params, "lr": lr}]
            # Always include xyz_head (it exists unconditionally)
            groups.append({"params": list(self.xyz_head.parameters()), "lr": lr})
            if self.distpred_lambda > 0:
                groups.append({"params": list(self.dist_pred_head.parameters()), "lr": lr})
            if self.recon_lambda > 0:
                groups.append({"params": list(self.recon_decoder.parameters()), "lr": lr})
            return groups
        return [{"params": self.parameters(), "lr": lr}]

    def get_num_params(self, trainable_only: bool = True) -> int:
        """Count parameters including XYZ head."""
        if trainable_only:
            return sum(p.numel() for p in self.parameters() if p.requires_grad)
        return sum(p.numel() for p in self.parameters())
