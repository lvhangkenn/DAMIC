import torch
import torch.nn as nn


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


class FineTuneGNN(nn.Module):
    """DAMIC downstream model using the frozen 768-D KPGT graph readout."""

    def __init__(
            self,
            args=None,
            num_tasks=None,
            emb_dim=300,
            drop_ratio=0.5,
    ):
        super().__init__()

        self.dist_net = nn.Sequential(
            nn.SiLU(),
            nn.Linear(emb_dim, 2 * emb_dim, bias=True)
        )

        # 1D, KPGT graph readout, 3D, gene, cell, expression.
        pro_dims = [
            1024 + 167,
            768,
            512,
            1111 + 862,
            1783 + 966,
            978,
        ]
        self.kpgt_feature_dim = pro_dims[1]

        molecular_projectors = [
            CompactEncoder(dim, emb_dim, drop_ratio)
            for dim in pro_dims[:3]
        ]
        external_projectors = [
            nn.Sequential(
                nn.LayerNorm(dim),
                nn.Linear(dim, emb_dim),
                nn.SiLU(),
            )
            for dim in pro_dims[3:]
        ]
        self.modal_projectors = nn.ModuleList(
            molecular_projectors + external_projectors
        )
        self.backbone_frozen = False

        self.dataset = args.dataset
        self.dropout = args.task_dropout
        self.hidden = args.hidden
        self.use_raw_1d = getattr(args, "use_raw_1d", True)
        self.raw_1d_dim = pro_dims[0]

        decoder_input_dim = 3 * emb_dim
        if self.use_raw_1d:
            decoder_input_dim += self.raw_1d_dim

        self.task_decoder = MLP(
            decoder_input_dim,
            hidden_features=args.hidden * emb_dim,
            out_features=num_tasks,
            dropout=args.task_dropout,
            dataset=args.dataset,
        )
        self.return_tree = False

    def _get_kpgt_features(self, batched_data):
        if not hasattr(batched_data, "kpgt_features"):
            raise AttributeError(
                "The batch has no 'kpgt_features'. Generate kpgt_base.npz and "
                "delete/rebuild the dataset's processed PyG cache."
            )
        features = batched_data.kpgt_features.float()
        if (
            features.ndim != 2
            or features.shape[1] != self.kpgt_feature_dim
        ):
            raise ValueError(
                f"Expected KPGT features [B, {self.kpgt_feature_dim}], got "
                f"{tuple(features.shape)}."
            )
        return features

    def forward(self, batched_data):
        kpgt_features = self._get_kpgt_features(batched_data)

        if self.backbone_frozen:
            self.modal_projectors.eval()
            with torch.no_grad():
                projected_features_1D = self.modal_projectors[0](
                    batched_data.mol_features.float()
                )
                projected_features_2D = self.modal_projectors[1](
                    kpgt_features
                )
                projected_features_3D = self.modal_projectors[2](
                    batched_data.unimol_features.float()
                )
        else:
            projected_features_1D = self.modal_projectors[0](
                batched_data.mol_features.float()
            )
            projected_features_2D = self.modal_projectors[1](
                kpgt_features
            )
            projected_features_3D = self.modal_projectors[2](
                batched_data.unimol_features.float()
            )

        decoder_features = [
            projected_features_1D,
            projected_features_2D,
            projected_features_3D,
        ]
        if self.use_raw_1d:
            decoder_features.insert(
                0, batched_data.mol_features.float()
            )
        decoder_input = torch.cat(decoder_features, dim=1)

        # NN-only downstream prediction for all datasets.
        task_out = self.task_decoder(decoder_input)

        if self.return_tree:
            return [
                batched_data.mol_features.float(),
                kpgt_features,
                batched_data.unimol_features.float(),
                kpgt_features,
            ], [
                projected_features_1D,
                projected_features_2D,
                projected_features_3D,
            ]
        return task_out

    def load_pretrained_backbone(self, model_path):
        """Load DAMIC modal projectors trained with 768-D graph-readout inputs."""
        saved_state_dict = torch.load(
            model_path, map_location=torch.device("cpu")
        )
        if (
            isinstance(saved_state_dict, dict)
            and "state_dict" in saved_state_dict
        ):
            saved_state_dict = saved_state_dict["state_dict"]
        projector_state = {
            key.replace("modal_projectors.", "", 1): value
            for key, value in saved_state_dict.items()
            if key.startswith("modal_projectors.")
        }
        if not projector_state:
            raise KeyError(
                f"No modal_projectors.* parameters found in {model_path}. "
                "Use a DAMIC checkpoint pretrained after the KPGT integration."
            )
        try:
            self.modal_projectors.load_state_dict(
                projector_state, strict=True
            )
        except RuntimeError as exc:
            raise RuntimeError(
                "The checkpoint projector shapes are incompatible. "
                "This graph-readout model requires a 768-D KPGT "
                "projector. Checkpoints from the legacy 300-D 2D model or the "
                "2304-D full-KPGT model are incompatible. Re-run DAMIC "
                "pretraining for the GraphReadout768 variant."
            ) from exc

    def freeze_pretrained_backbone(self):
        for param in self.modal_projectors.parameters():
            param.requires_grad_(False)
        self.backbone_frozen = True
        self.modal_projectors.eval()

    def train(self, mode=True):
        super().train(mode)
        if self.backbone_frozen:
            self.modal_projectors.eval()
        return self


class MLP(nn.Module):
    def __init__(
            self,
            in_features,
            hidden_features=None,
            out_features=None,
            act_layer=nn.GELU,
            bias=True,
            dropout=0.8,
            dataset=None,
    ):
        super().__init__()
        out_features = out_features or in_features
        hidden_features = hidden_features or in_features

        self.fc1 = nn.Linear(
            in_features, hidden_features, bias=bias
        )
        if dataset in [
            "finetune-molhiv",
            "finetune-molbace",
            "finetune-molsider",
        ]:
            self.norm = nn.BatchNorm1d(hidden_features)
        else:
            self.norm = nn.LayerNorm(hidden_features)
        self.act = act_layer()
        self.drop1 = nn.Dropout(dropout)
        self.fc2 = nn.Linear(
            hidden_features, out_features, bias=bias
        )

    def forward(self, x):
        x = self.fc1(x)
        x = self.norm(x)
        x = self.act(x)
        x = self.drop1(x)
        x = self.fc2(x)
        return x
