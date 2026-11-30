import time
from tqdm import tqdm

import torch
import torch.nn as nn
import torch.nn.functional as F

from torch_cluster import random_walk

import numpy as np

from utils.plot import plot_tsne
import time
from tqdm import tqdm

import torch
import torch.nn.functional as F


class GRAM4ModalLoss(nn.Module):
    """
    Four-modality Gramian-volume contrastive loss.

    Each molecular anchor is scored against a tuple of cell morphology,
    genetic perturbation, and gene expression representations. Scores are
    negative regularized Gramian volumes, with bidirectional cross-entropy.
    The volume formulation extends TRIDENT's three-modality alignment.
    """

    def __init__(self, contra_temp=0.04, label_smoothing=0.1,
                 normalize=True, ridge=1e-6):
        super().__init__()
        self.contra_temp = contra_temp
        self.label_smoothing = label_smoothing
        self.normalize = normalize
        self.ridge = ridge  # Gram 矩阵对角扰动，保证数值稳定（避免 det<0 / NaN）

    def compute_volume(self, molecule, cell, gene, expression):
        """
        Args:
            molecule   : [B1, D]  anchor
            cell       : [B2, D]
            gene       : [B2, D]
            expression : [B2, D]

        Returns:
            volume: [B1, B2]
        """
        B1 = molecule.shape[0]
        B2 = cell.shape[0]

        # anchor 与自身：[B1, 1] -> [B1, B2]
        mm = torch.einsum('bi,bi->b', molecule, molecule).unsqueeze(1).expand(-1, B2)

        # anchor 与其他三个模态（真正的 cross-batch 项）：[B1, B2]
        mc = molecule @ cell.T
        mg = molecule @ gene.T
        me = molecule @ expression.T

        # 其他三个模态彼此之间（同一 index j 内部）：[1, B2] -> [B1, B2]
        cc = torch.einsum('bi,bi->b', cell, cell).unsqueeze(0).expand(B1, -1)
        cg = torch.einsum('bi,bi->b', cell, gene).unsqueeze(0).expand(B1, -1)
        ce = torch.einsum('bi,bi->b', cell, expression).unsqueeze(0).expand(B1, -1)
        gg = torch.einsum('bi,bi->b', gene, gene).unsqueeze(0).expand(B1, -1)
        ge = torch.einsum('bi,bi->b', gene, expression).unsqueeze(0).expand(B1, -1)
        ee = torch.einsum('bi,bi->b', expression, expression).unsqueeze(0).expand(B1, -1)

        # Gram matrix: [B1, B2, 4, 4]
        G = torch.stack([
            torch.stack([mm, mc, mg, me], dim=-1),
            torch.stack([mc, cc, cg, ce], dim=-1),
            torch.stack([mg, cg, gg, ge], dim=-1),
            torch.stack([me, ce, ge, ee], dim=-1),
        ], dim=-2)

        G = G.float()
        if self.ridge > 0:
            G = G + torch.eye(4, device=G.device, dtype=G.dtype) * self.ridge

        det = torch.det(G)
        volume = torch.sqrt(torch.clamp(det.abs(), min=1e-12))
        return volume

    def forward(self, molecule_feats, cell_feats, gene_feats, expression_feats):
        """
        Args:
            molecule_feats   : [B, D]
            cell_feats       : [B, D]
            gene_feats       : [B, D]
            expression_feats : [B, D]

        Returns:
            scalar loss
        """
        if self.normalize:
            molecule_feats = F.normalize(molecule_feats, dim=-1)
            cell_feats = F.normalize(cell_feats, dim=-1)
            gene_feats = F.normalize(gene_feats, dim=-1)
            expression_feats = F.normalize(expression_feats, dim=-1)

        B = molecule_feats.size(0)
        targets = torch.arange(B, device=molecule_feats.device)

        # [B, B]：行 i = molecule_i 对所有 (cell_j, gene_j, expr_j) 三元组的体积
        volume = self.compute_volume(
            molecule_feats, cell_feats, gene_feats, expression_feats
        ) / self.contra_temp

        # molecule -> others
        loss_m2o = F.cross_entropy(-volume, targets,
                                   label_smoothing=self.label_smoothing)
        # others -> molecule（单卡时即转置）
        loss_o2m = F.cross_entropy(-volume.T, targets,
                                   label_smoothing=self.label_smoothing)

        return (loss_m2o + loss_o2m) / 2


class CompactEncoder(nn.Module):
    """Modality-specific bottleneck encoder."""

    def __init__(self, input_dim, emb_dim, dropout=0.2):
        super().__init__()
        self.net = nn.Sequential(
            nn.LayerNorm(input_dim),
            nn.Linear(input_dim, emb_dim * 2),
            nn.BatchNorm1d(emb_dim * 2),
            nn.SiLU(),
            nn.Dropout(dropout),
            nn.Linear(emb_dim * 2, emb_dim),
            nn.BatchNorm1d(emb_dim),
        )

    def forward(self, x):
        return self.net(x)


class CompactDecoder(nn.Module):
    """Shared latent-space decoder."""

    def __init__(self, emb_dim, output_dim, dropout=0.2, input_dim=None):
        super().__init__()
        input_dim = emb_dim if input_dim is None else input_dim
        self.net = nn.Sequential(
            nn.LayerNorm(input_dim),
            nn.Linear(input_dim, emb_dim * 2),
            nn.BatchNorm1d(emb_dim * 2),
            nn.SiLU(),
            nn.Dropout(dropout),
            nn.Linear(emb_dim * 2, output_dim),
        )

    def forward(self, z):
        return self.net(z)


def context_propagation_recon_loss(pred, target, weight, nan_mask, mode="auto"):
    """
    Weighted reconstruction loss for sampled context features.

    Binary targets use binary cross-entropy with logits. Continuous targets
    use Smooth L1 loss after applying sigmoid to the predictions.
    """
    expanded_weight = weight.unsqueeze(2).expand_as(target)
    pred_valid = pred[~nan_mask]
    target_valid = target[~nan_mask]
    w = expanded_weight[~nan_mask]

    if mode == "auto":
        is_binary = (
                target_valid.min().item() >= 0.0 and
                target_valid.max().item() <= 1.0 and
                target_valid.unique().numel() <= 10
        )
    else:
        is_binary = (mode == "binary")

    if is_binary:
        loss = F.binary_cross_entropy_with_logits(pred_valid, target_valid, weight=w, reduction="none")
    else:
        loss = F.smooth_l1_loss(torch.sigmoid(pred_valid), target_valid, reduction="none")
        loss = loss * w

    return loss.mean()


def semantic_consistency_alignment_loss(
        zi: torch.Tensor,
        zj: torch.Tensor,
        temperature: float = 0.2,
        mode: str = "info_nce",  # "info_nce" or "vicreg"
        invar: float = 1.0,
        var: float = 1.0,
        cov: float = 1.0,
        eps: float = 1e-4,
):
    """
    Computes alignment loss between two projected modalities.
    Supports InfoNCE and VICReg styles.

    Args:
        zi, zj (Tensor): (B, D) projected features from two modalities
        temperature (float): temperature scaling for InfoNCE
        mode (str): "info_nce" or "vicreg"
        invar, var, cov (float): VICReg weights
        eps (float): numerical stability for std
    Returns:
        loss (Tensor): computed alignment loss
    """
    if mode == "info_nce":
        # InfoNCE style
        z_a = F.normalize(zi, dim=-1)
        z_b = F.normalize(zj, dim=-1)
        logits = z_a @ z_b.t() / temperature  # (B, B)
        labels = torch.arange(z_a.size(0), device=z_a.device)
        return F.cross_entropy(logits, labels)

    elif mode == "vicreg":
        # VICReg style
        # 1. Invariance loss (MSE)
        invariance_loss = F.mse_loss(zi, zj)

        # 2. Variance regularization
        def variance_loss(x):
            std = torch.sqrt(x.var(dim=0) + eps)
            return torch.mean(F.relu(1.0 - std))

        var_loss = variance_loss(zi) + variance_loss(zj)

        # 3. Covariance regularization
        def covariance_loss(x):
            x = x - x.mean(dim=0, keepdim=True)
            cov = (x.T @ x) / (x.size(0) - 1)
            cov_no_diag = cov - torch.diag_embed(torch.diagonal(cov))
            return (cov_no_diag ** 2).sum() / x.size(1)

        cov_loss = covariance_loss(zi) + covariance_loss(zj)

        return invar * invariance_loss + var * var_loss + cov * cov_loss

    else:
        raise ValueError(f"Unknown alignment mode: {mode}")


def normalized_mse_loss(
        pred: torch.Tensor,
        target: torch.Tensor,
        eps: float = 1e-8,
) -> torch.Tensor:
    """
    Compute latent reconstruction loss after L2-normalizing each sample.

    Only the prediction branch receives gradients. The target latent is detached
    so the cross-reconstruction objective learns to reconstruct a stable target
    instead of moving both sides toward each other.

    Summing over the embedding dimension avoids shrinking the loss by 1 / D,
    which would happen with the default element-wise mean in F.mse_loss.
    For unit-normalized vectors, this loss is equivalent to:
        2 - 2 * cosine_similarity(pred, target)
    averaged over the batch.
    """
    if pred.shape != target.shape:
        raise ValueError(
            "normalized_mse_loss expects pred and target to have the same shape, "
            f"but got pred={tuple(pred.shape)} and target={tuple(target.shape)}."
        )

    pred_normalized = F.normalize(pred, p=2, dim=-1, eps=eps)
    target_normalized = F.normalize(target.detach(), p=2, dim=-1, eps=eps)

    return (
        (pred_normalized - target_normalized)
        .pow(2)
        .sum(dim=-1)
        .mean()
    )


def pretrain_func(args, model, loaders, aligned_data, aug_data, ctx_graph, optimizer, scheduler, epoch):
    """
    Pre-training function for multi-modal representation learning.
    Includes:
        - Context-Propagation Reconstruction (CPR) loss
        - GRAM alignment loss plus augmentation consistency loss
        - Cross-modal molecular latent reconstruction loss
    """
    model.train()
    device = args.device

    from utils.misc import AverageMeter
    meters = {
        k: AverageMeter()
        for k in [
            "total",
            "cpr",
            "sca",
            "gram",
            "da",
            "cross_1d",
            "cross_2d",
            "cross_3d",
        ]
    }

    gram_criterion = GRAM4ModalLoss()

    mol_id_to_idx = {k: i for i, k in enumerate(aligned_data["mol_id"])}

    # Constants from context graph
    edge_w = torch.cat([ctx_graph.weight,
                        torch.zeros(1, dtype=ctx_graph.weight.dtype, device=ctx_graph.weight.device)])
    idx_map = {t: i for i, t in enumerate(ctx_graph.type)}

    # Progress bar
    pbar = tqdm(range(args.steps), disable=args.no_print)

    emb_list_mo_1D = []
    emb_list_mo_2D = []
    emb_list_mo_3D = []
    emb_list_mo_anchor = []
    emb_list_cell = []
    emb_list_gene = []
    emb_list_gene_expr = []

    for step in pbar:
        optimizer.zero_grad(set_to_none=True)

        try:
            batch = next(loaders["train_iter"])
        except StopIteration:
            loaders["train_iter"] = iter(loaders["train_loader"])
            batch = next(loaders["train_iter"])
        batch = batch.to(device)

        if batch.x.size(0) == 1 or batch.batch[-1] == 0:
            continue

        # Gather modality inputs
        input1D = batch.feature_1D.float()
        input2D = model.encode_kpgt_2d(batch)
        input3D = batch.feature_3D.float()

        mol_ids = batch.type
        selected_idx = [mol_id_to_idx[mid] for mid in mol_ids]

        gene_crispr_emb = torch.tensor(aligned_data["crispr_feat"][selected_idx], device=device, dtype=torch.float32)
        gene_orf_emb = torch.tensor(aligned_data["orf_feat"][selected_idx], device=device, dtype=torch.float32)
        input_gene = torch.cat([gene_crispr_emb, gene_orf_emb], dim=1)

        cell_cp_bray_emb = torch.tensor(aligned_data["cp_bray_feat"][selected_idx], device=device, dtype=torch.float32)
        cell_cp_jump_emb = torch.tensor(aligned_data["cp_jump_feat"][selected_idx], device=device, dtype=torch.float32)
        input_cell = torch.cat([cell_cp_bray_emb, cell_cp_jump_emb], dim=1)

        input_express = torch.tensor(aligned_data["express_feat"][selected_idx], device=device, dtype=torch.float32)

        modal_inputs = [input1D, input2D, input3D, input_gene, input_cell, input_express]

        gene_crispr_emb_aug = torch.tensor(aug_data["crispr_feat"][selected_idx], device=device, dtype=torch.float32)
        gene_orf_emb_aug = torch.tensor(aug_data["orf_feat"][selected_idx], device=device, dtype=torch.float32)
        input_gene_aug = torch.cat([gene_crispr_emb_aug, gene_orf_emb_aug], dim=1)

        cell_cp_bray_emb_aug = torch.tensor(aug_data["cp_bray_feat"][selected_idx], device=device, dtype=torch.float32)
        cell_cp_jump_emb_aug = torch.tensor(aug_data["cp_jump_feat"][selected_idx], device=device, dtype=torch.float32)
        input_cell_aug = torch.cat([cell_cp_bray_emb_aug, cell_cp_jump_emb_aug], dim=1)

        input_express_aug = torch.tensor(aug_data["express_feat"][selected_idx], device=device, dtype=torch.float32)

        modal_inputs_aug = [input_gene_aug, input_cell_aug, input_express_aug]

        # Graph random walk (for CPR supervision)
        start_idx = torch.tensor([idx_map[t] for t in batch.type])
        walk, edge_seq = random_walk(ctx_graph.edge_index[0], ctx_graph.edge_index[1],
                                     start_idx, args.walk_length,
                                     num_nodes=ctx_graph.num_nodes, return_edge_indices=True)
        path_w = edge_w[edge_seq].view(-1, args.walk_length).cumprod(-1).to(device)
        path_w = torch.cat([torch.ones_like(path_w[:, :1]), path_w], dim=1)  # include start step

        # Targets from graph propagation

        tgt_mol = ctx_graph.mol_target[walk].to(device)
        tgt_gene = ctx_graph.gene_target[walk].to(device)
        tgt_cell = ctx_graph.cell_target[walk].to(device)
        tgt_expr = ctx_graph.express_target[walk].to(device)
        masks = {"mol": torch.isnan(tgt_mol),
                 "gene": torch.isnan(tgt_gene),
                 "cell": torch.isnan(tgt_cell),
                 "expr": torch.isnan(tgt_expr)}

        # Forward pass
        modal_latents, projected_aug, modal_reconstructions, cross_reconstructions = model(
            modal_inputs, modal_inputs_aug
        )

        # Compute losses
        # (1) Context-Propagation Reconstruction Loss (CPR)
        expand = lambda p, tgt: p.unsqueeze(1).expand(-1, tgt.size(1), -1)
        preds = [expand(p, t) for p, t in zip(modal_reconstructions, [tgt_mol, tgt_gene, tgt_cell, tgt_expr])]
        targets = [tgt_mol, tgt_gene, tgt_cell, tgt_expr]
        modality_keys = ["mol", "gene", "cell", "expr"]

        cpr_loss = 0.0
        for pred, tgt, key in zip(preds, targets, modality_keys):
            cpr_loss += context_propagation_recon_loss(pred, tgt, path_w, masks[key])

        # (2) GRAM Alignment + Data Augmentation Consistency
        # Sum structural embeddings to form the molecular anchor.
        anchor_latent = sum(modal_latents[:3])

        # modal_latents order is: 1D, 2D, 3D, gene, cell, expression.
        gram_loss = gram_criterion(
            anchor_latent,
            modal_latents[4],  # cell
            modal_latents[3],  # gene
            modal_latents[5],  # expression
        )

        # VICReg consistency across cellular response modalities.
        da_loss = 0.0
        for j in range(3, len(modal_latents)):
            da_loss += semantic_consistency_alignment_loss(
                modal_latents[j],
                projected_aug[j - 3],
                mode="vicreg",
            )

        # L_Align = L_LAlign + lambda_Align * L_GAlign.
        align_loss = cpr_loss + args.lambda_align * gram_loss

        # (3) Cross-Modal Molecular Latent Reconstruction
        z_hat_1d, z_hat_2d, z_hat_3d = cross_reconstructions
        cross_1d_loss = normalized_mse_loss(z_hat_1d, modal_latents[0])
        cross_2d_loss = normalized_mse_loss(z_hat_2d, modal_latents[1])
        cross_3d_loss = normalized_mse_loss(z_hat_3d, modal_latents[2])

        # Only the 1D and 3D paths contribute to L_Rec.
        # The 2D reconstruction loss is recorded for monitoring only.
        rec_loss = (
                args.lambda_1d_cross * cross_1d_loss
                + args.lambda_3d_cross * cross_3d_loss
        )
        # L_Pre = L_Rec + L_Aug + L_Align; augmentation has unit weight.
        total_loss = rec_loss + da_loss + align_loss

        # Backward and optimize
        total_loss.backward()
        optimizer.step()
        scheduler.step()

        # Update meters
        meters["total"].update(total_loss.item())
        meters["cpr"].update(cpr_loss.item())
        meters["sca"].update(align_loss.item())
        meters["gram"].update(gram_loss.item())
        meters["da"].update(da_loss.item())
        meters["cross_1d"].update(cross_1d_loss.item())
        meters["cross_2d"].update(cross_2d_loss.item())
        meters["cross_3d"].update(cross_3d_loss.item())

        pbar.set_description(
            f"Ep {epoch + 1}/{args.epochs} | It {step + 1}/{args.steps} | "
            f"Tot {meters['total'].avg:.3f} "
            f"(CPR {meters['cpr'].avg:.3f}, Align {meters['sca'].avg:.3f}, "
            f"GRAM {meters['gram'].avg:.3f}, DA {meters['da'].avg:.3f}, "
            f"1D-Cross {meters['cross_1d'].avg:.3f}, "
            f"2D-Cross(mon) {meters['cross_2d'].avg:.3f}, "
            f"3D-Cross {meters['cross_3d'].avg:.3f})"
        )

    if args.vis_plot == True:
        emb_list_mo_1D.append(modal_latents[0].detach().cpu().numpy())
        emb_list_mo_2D.append(modal_latents[1].detach().cpu().numpy())
        emb_list_mo_3D.append(modal_latents[2].detach().cpu().numpy())
        emb_list_mo_anchor.append(anchor_latent.detach().cpu().numpy())
        emb_list_gene.append(projected_aug[0].detach().cpu().numpy())
        emb_list_cell.append(projected_aug[1].detach().cpu().numpy())
        emb_list_gene_expr.append(projected_aug[2].detach().cpu().numpy())

        if epoch % 10 == 0:
            import numpy as np
            import matplotlib.pyplot as plt
            from sklearn.manifold import TSNE

            # Concatenate the embeddings from the four lists
            emb_list_mo_1D_numpy = np.concatenate(emb_list_mo_1D, axis=0)
            emb_list_mo_2D_numpy = np.concatenate(emb_list_mo_2D, axis=0)
            emb_list_mo_3D_numpy = np.concatenate(emb_list_mo_3D, axis=0)
            emb_list_mo_anchor_numpy = np.concatenate(emb_list_mo_anchor, axis=0)
            emb_list_gene_numpy = np.concatenate(emb_list_gene, axis=0)
            emb_list_cell_numpy = np.concatenate(emb_list_cell, axis=0)
            emb_list_gene_expr_numpy = np.concatenate(emb_list_gene_expr, axis=0)

            emb_all = np.concatenate([
                emb_list_mo_1D_numpy,
                emb_list_mo_2D_numpy,
                emb_list_mo_3D_numpy,
                # emb_list_mo_anchor_numpy,
                emb_list_gene_numpy,
                emb_list_cell_numpy,
                emb_list_gene_expr_numpy
            ], axis=0)

            labels = (
                    [0] * emb_list_mo_1D_numpy.shape[0] +
                    [1] * emb_list_mo_2D_numpy.shape[0] +
                    [2] * emb_list_mo_3D_numpy.shape[0] +
                    # [0] * emb_list_mo_anchor_numpy.shape[0] +
                    [3] * emb_list_gene_numpy.shape[0] +
                    [4] * emb_list_cell_numpy.shape[0] +
                    [5] * emb_list_gene_expr_numpy.shape[0]
            )
            labels = np.array(labels, dtype=int)

            path_dict = plot_tsne(
                emb_all=emb_all,
                # labels=np.array(labels),
                labels=labels,
                epoch=epoch + 1,
                m0_tree_rout_dict=None, )

    pbar.close()
    if not args.no_print:
        args.logger.info(
            f"Epoch {epoch + 1}: "
            f"Total {meters['total'].avg:.4f}, "
            f"CPR {meters['cpr'].avg:.4f}, "
            f"Align {meters['sca'].avg:.4f}, "
            f"GRAM {meters['gram'].avg:.4f}, "
            f"DA {meters['da'].avg:.4f}, "
            f"1D-Cross {meters['cross_1d'].avg:.4f}, "
            f"2D-Cross(mon) {meters['cross_2d'].avg:.4f}, "
            f"3D-Cross {meters['cross_3d'].avg:.4f}"
        )
    return meters["total"].avg, loaders


class GNN(torch.nn.Module):
    def __init__(
            self,
            *,
            emb_dim=300,
            drop_ratio=0.5,
            pro_dims=None,
            decoder_dims=None,
    ):
        super().__init__()
        decoder_dims = decoder_dims or [1024, 1111 + 862, 1783 + 966, 978]
        # Molecular inputs: fingerprints, KPGT readouts, and Uni-Mol features.
        pro_dims = pro_dims or [1024 + 167, 768, 512, 1111 + 862, 1783 + 966,
                                978]
        self.kpgt_feature_dim = pro_dims[1]

        molecular_projectors = [
            CompactEncoder(dim, emb_dim, drop_ratio) for dim in pro_dims[:3]
        ]
        external_projectors = [
            nn.Sequential(
                nn.LayerNorm(dim),
                nn.Linear(dim, emb_dim),
                nn.SiLU()
            ) for dim in pro_dims[3:]
        ]
        self.modal_projectors = nn.ModuleList(
            molecular_projectors + external_projectors
        )

        self.modal_decoders = nn.ModuleList([
            MLP(emb_dim, hidden_features=emb_dim * 4, out_features=d) for d in decoder_dims
        ])

        # Shared latent reconstruction modules:
        #   2D + 3D -> 1D, 1D + 3D -> 2D, and 1D + 2D -> 3D.
        self.cross_encoder = CompactEncoder(emb_dim * 2, emb_dim, drop_ratio)
        self.cross_decoder = CompactDecoder(
            emb_dim=emb_dim,
            input_dim=emb_dim,
            output_dim=emb_dim,
            dropout=drop_ratio,
        )

    def forward(self, modal_inputs, modal_inputs_aug=None):
        """
        Args:
            modal_inputs: List of tensors for each modality.
        Returns:
            - modal_latents: Projected modal features
            - projected_aug: Projected augmented external features
            - modal_reconstructions: Local reconstruction decoder outputs
            - cross_reconstructions: Reconstructed 1D, 2D, and 3D molecular latents
        """
        # Project modalities into shared embedding space
        modal_latents = [proj(x) for proj, x in zip(self.modal_projectors, modal_inputs)]

        projected_aug = None
        if modal_inputs_aug is not None:
            projected_aug = [
                proj(x_aug) for proj, x_aug in zip(self.modal_projectors[3:], modal_inputs_aug)
            ]

        # Aggregate molecular modalities as anchor
        anchor_latent = sum(modal_latents[:3])  # Combine 1D, 2D, 3D features

        # Decode modalities
        modal_reconstructions = [
            decoder(x) for decoder, x in zip(
                self.modal_decoders,
                [anchor_latent, modal_latents[3], modal_latents[4], modal_latents[5]]
            )
        ]

        # Cross-modal molecular latent reconstruction.
        z_hat_1d = self.cross_decoder(
            self.cross_encoder(torch.cat([modal_latents[1], modal_latents[2]], dim=1))
        )
        z_hat_2d = self.cross_decoder(
            self.cross_encoder(torch.cat([modal_latents[0], modal_latents[2]], dim=1))
        )
        z_hat_3d = self.cross_decoder(
            self.cross_encoder(torch.cat([modal_latents[0], modal_latents[1]], dim=1))
        )

        return modal_latents, projected_aug, modal_reconstructions, [
            z_hat_1d,
            z_hat_2d,
            z_hat_3d,
        ]

    def encode_kpgt_2d(self, batch):
        if not hasattr(batch, "kpgt_features"):
            raise AttributeError(
                "The batch has no 'kpgt_features'. Generate kpgt_base.npz and "
                "delete/rebuild the dataset's processed PyG cache."
            )
        features = batch.kpgt_features.float()
        if (
            features.ndim != 2
            or features.shape[1] != self.kpgt_feature_dim
        ):
            raise ValueError(
                f"Expected KPGT features [B, {self.kpgt_feature_dim}], got "
                f"{tuple(features.shape)}."
            )
        return features.detach()

    def train(self, mode=True):
        return super().train(mode)


class MLP(nn.Module):
    def __init__(
            self,
            in_features: int,
            hidden_features: int,
            out_features: int,
            act_layer: type[nn.Module] = nn.GELU,
            bias: bool = True,
            drop: float = 0.3,
    ):
        super().__init__()
        out_features = out_features or in_features
        hidden_features = hidden_features or in_features
        self.net = nn.Sequential(
            nn.LayerNorm(in_features),
            nn.Linear(in_features, hidden_features, bias=bias),
            act_layer(),
            nn.Dropout(drop),
            nn.Linear(hidden_features, out_features, bias=bias),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:  # type: ignore
        return self.net(x)

