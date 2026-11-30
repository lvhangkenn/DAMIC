#!/usr/bin/env python3
"""Extract complete 2304-D frozen KPGT embeddings for DAMIC datasets.

This script is intentionally separate from DAMIC training. KPGT is loaded in
``eval`` mode, every parameter is frozen, and inference runs under
``torch.inference_mode()``. The resulting ``kpgt_base.npz`` is then consumed
as an ordinary fixed 2D molecular feature by the existing PyG data pipeline.
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path
from typing import Sequence

import numpy as np
import pandas as pd
import torch
from rdkit import Chem
from torch.utils.data import DataLoader, Dataset
from tqdm import tqdm

PROJECT_ROOT = Path(__file__).resolve().parents[1]
KPGT_ROOT = PROJECT_ROOT / "third_party" / "KPGT"
if str(KPGT_ROOT) not in sys.path:
    sys.path.insert(0, str(KPGT_ROOT))

try:
    import dgl
    from src.data.collator import preprocess_batch_light
    from src.data.descriptors.rdNormalizedDescriptors import RDKit2DNormalized
    from src.data.featurizer import (
        N_ATOM_TYPES,
        N_BOND_TYPES,
        Vocab,
        smiles_to_graph_tune,
    )
    from src.model.light import LiGhTPredictor
    from src.model_config import config_dict
except ImportError as exc:
    raise SystemExit(
        "KPGT extraction dependencies are missing. Create/use the original KPGT "
        "environment from third_party/KPGT/environment.yml before running this script.\n"
        f"Original import error: {exc}"
    ) from exc

FEATURE_DIM = 2304
DEFAULT_MODEL_PATH = (
    PROJECT_ROOT / "pretrained" / "pretrained" / "base" / "base.pth"
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    source = parser.add_mutually_exclusive_group(required=True)
    source.add_argument(
        "--dataset",
        help=(
            "DAMIC dataset name, e.g. pretrain, finetune-molbace, "
            "finetune-chembl2k, or a bare data name such as molbace."
        ),
    )
    source.add_argument(
        "--input-csv", type=Path, help="Direct CSV/CSV.GZ input path."
    )
    parser.add_argument(
        "--raw-root", type=Path, default=PROJECT_ROOT / "raw_data"
    )
    parser.add_argument("--output", type=Path, default=None)
    parser.add_argument("--smiles-column", default="smiles")
    parser.add_argument(
        "--drop-duplicates-column",
        default=None,
        help="Optional row de-duplication column. Auto-set to mol_id for pretrain.",
    )
    parser.add_argument("--model-path", type=Path, default=DEFAULT_MODEL_PATH)
    parser.add_argument("--config", choices=sorted(config_dict), default="base")
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--num-workers", type=int, default=0)
    parser.add_argument(
        "--device", default="cuda" if torch.cuda.is_available() else "cpu"
    )
    parser.add_argument("--overwrite", action="store_true")
    return parser.parse_args()


def resolve_dataset_source(
    args: argparse.Namespace,
) -> tuple[Path, Path, str | None]:
    if args.input_csv is not None:
        csv_path = args.input_csv.expanduser().resolve()
        output = args.output or (csv_path.parent / "kpgt_base.npz")
        return csv_path, output, args.drop_duplicates_column

    name = str(args.dataset)
    if name.startswith("finetune-"):
        name = name.split("-", 1)[1]

    if name == "pretrain":
        dataset_dir = args.raw_root / "pretrain"
        csv_path = dataset_dir / "raw" / "structure.csv.gz"
        dedup = args.drop_duplicates_column or "mol_id"
    else:
        dataset_dir_name = f"ogbg_{name}" if name.startswith("mol") else name
        dataset_dir = args.raw_root / dataset_dir_name
        csv_path = dataset_dir / "raw" / "assays.csv.gz"
        dedup = args.drop_duplicates_column

    output = args.output or (dataset_dir / "raw" / "kpgt_base.npz")
    return csv_path.resolve(), output.resolve(), dedup


class SmilesKPGTDataset(Dataset):
    def __init__(self, smiles: Sequence[str], path_length: int):
        self.smiles = list(smiles)
        self.path_length = path_length
        self.descriptor_generator = RDKit2DNormalized()

    def __len__(self) -> int:
        return len(self.smiles)

    def __getitem__(self, index: int):
        smiles = self.smiles[index]
        mol = Chem.MolFromSmiles(smiles)
        if mol is None:
            raise ValueError(
                f"Invalid SMILES at feature row {index}: {smiles!r}"
            )

        graph = smiles_to_graph_tune(
            smiles,
            max_length=self.path_length,
            n_virtual_nodes=2,
            add_self_loop=True,
        )
        if graph is None:
            raise ValueError(
                f"KPGT graph construction failed at row {index}: {smiles!r}"
            )

        fingerprint = torch.tensor(
            list(
                Chem.RDKFingerprint(
                    mol, minPath=1, maxPath=7, fpSize=512
                )
            ),
            dtype=torch.float32,
        )
        descriptor_result = self.descriptor_generator.process(smiles)
        if descriptor_result is None:
            raise ValueError(
                f"KPGT descriptor calculation failed at row {index}: {smiles!r}"
            )
        descriptor_values = np.asarray(
            descriptor_result[1:], dtype=np.float32
        )
        if descriptor_values.size != 200:
            raise ValueError(
                f"Expected 200 KPGT descriptors at row {index}, "
                f"got {descriptor_values.size}."
            )

        # KPGT input preprocessing:
        # src/data/pretrain_dataset.py and finetune_dataset.py replace
        # descriptor NaN values with 0 before model input.
        nan_mask = np.isnan(descriptor_values)
        if nan_mask.any():
            descriptor_values = np.where(
                nan_mask, np.float32(0.0), descriptor_values
            )

        # The upstream KPGT loader only defines NaN replacement. Do not
        # silently alter +/-Inf values; report the exact molecule instead.
        inf_mask = np.isinf(descriptor_values)
        if inf_mask.any():
            bad_dims = np.flatnonzero(inf_mask).tolist()
            raise ValueError(
                f"Infinite KPGT descriptors at feature row {index}, "
                f"dimensions {bad_dims[:20]}, SMILES={smiles!r}."
            )

        descriptor = torch.from_numpy(
            np.ascontiguousarray(descriptor_values)
        )
        return index, graph, fingerprint, descriptor


def collate_kpgt(samples):
    indices, graphs, fingerprints, descriptors = map(
        list, zip(*samples)
    )
    graph = dgl.batch(graphs)
    graph.edata["path"][:, :] = preprocess_batch_light(
        graph.batch_num_nodes(),
        graph.batch_num_edges(),
        graph.edata["path"][:, :],
    )
    return (
        torch.tensor(indices, dtype=torch.long),
        graph,
        torch.stack(fingerprints, dim=0),
        torch.stack(descriptors, dim=0),
    )


def build_model(
    config_name: str, model_path: Path, device: torch.device
) -> LiGhTPredictor:
    config = config_dict[config_name]
    vocab = Vocab(N_ATOM_TYPES, N_BOND_TYPES)
    model = LiGhTPredictor(
        d_node_feats=config["d_node_feats"],
        d_edge_feats=config["d_edge_feats"],
        d_g_feats=config["d_g_feats"],
        d_hpath_ratio=config["d_hpath_ratio"],
        n_mol_layers=config["n_mol_layers"],
        path_length=config["path_length"],
        n_heads=config["n_heads"],
        n_ffn_dense_layers=config["n_ffn_dense_layers"],
        input_drop=0.0,
        attn_drop=0.0,
        feat_drop=0.0,
        n_node_types=vocab.vocab_size,
    )

    if not model_path.is_file():
        raise FileNotFoundError(
            f"KPGT weight not found: {model_path}\n"
            "Put the official base.pth at "
            "pretrained/pretrained/base/base.pth or pass --model-path."
        )
    checkpoint = torch.load(model_path, map_location="cpu")
    if isinstance(checkpoint, dict) and "state_dict" in checkpoint:
        checkpoint = checkpoint["state_dict"]
    if not isinstance(checkpoint, dict):
        raise TypeError(
            f"Unsupported KPGT checkpoint format in {model_path}"
        )
    state_dict = {
        str(key).replace("module.", "", 1): value
        for key, value in checkpoint.items()
    }
    model.load_state_dict(state_dict, strict=True)

    model.to(device)
    model.eval()
    for parameter in model.parameters():
        parameter.requires_grad_(False)
    return model


def main() -> None:
    args = parse_args()
    csv_path, output_path, dedup_column = resolve_dataset_source(args)
    if not csv_path.is_file():
        raise FileNotFoundError(f"Input table not found: {csv_path}")
    if output_path.exists() and not args.overwrite:
        raise FileExistsError(
            f"Output already exists: {output_path}. "
            "Use --overwrite to replace it."
        )

    frame = pd.read_csv(csv_path)
    if args.smiles_column not in frame.columns:
        raise KeyError(
            f"Column {args.smiles_column!r} is absent from {csv_path}"
        )
    if dedup_column:
        if dedup_column not in frame.columns:
            raise KeyError(
                f"De-duplication column {dedup_column!r} "
                f"is absent from {csv_path}"
            )
        frame = frame.drop_duplicates(subset=dedup_column)

    smiles = frame[args.smiles_column].astype(str).tolist()
    if not smiles:
        raise ValueError(f"No SMILES rows found in {csv_path}")

    config = config_dict[args.config]
    dataset = SmilesKPGTDataset(
        smiles, path_length=config["path_length"]
    )
    loader = DataLoader(
        dataset,
        batch_size=args.batch_size,
        shuffle=False,
        num_workers=args.num_workers,
        collate_fn=collate_kpgt,
        drop_last=False,
        pin_memory=str(args.device).startswith("cuda"),
    )
    device = torch.device(args.device)
    model = build_model(
        args.config, args.model_path.expanduser().resolve(), device
    )

    # Fill with NaN first so a missing/unwritten row can never look valid.
    features = np.full(
        (len(dataset), FEATURE_DIM), np.nan, dtype=np.float32
    )
    written_rows = np.zeros(len(dataset), dtype=bool)

    with torch.inference_mode():
        for indices, graph, fingerprint, descriptor in tqdm(
            loader, desc="Frozen KPGT"
        ):
            graph = graph.to(device)
            fingerprint = fingerprint.to(
                device, non_blocking=True
            )
            descriptor = descriptor.to(
                device, non_blocking=True
            )

            if not torch.isfinite(fingerprint).all():
                raise RuntimeError(
                    "Non-finite fingerprint input detected for dataset rows "
                    f"{indices.tolist()}."
                )
            if not torch.isfinite(descriptor).all():
                bad_local = torch.where(
                    ~torch.isfinite(descriptor).all(dim=1)
                )[0].cpu()
                bad_indices = indices[bad_local].tolist()
                bad_smiles = [smiles[i] for i in bad_indices]
                raise RuntimeError(
                    "Non-finite descriptor input remained after NaN cleanup "
                    f"for rows {bad_indices[:20]}; "
                    f"SMILES={bad_smiles[:20]}."
                )

            batch_features = model.generate_fps(
                graph, fingerprint, descriptor
            )
            if (
                batch_features.ndim != 2
                or batch_features.shape[1] != FEATURE_DIM
            ):
                raise RuntimeError(
                    f"Unexpected KPGT output shape "
                    f"{tuple(batch_features.shape)}; "
                    f"expected [B, {FEATURE_DIM}]."
                )

            finite_rows = torch.isfinite(batch_features).all(dim=1)
            if not finite_rows.all():
                bad_local = torch.where(~finite_rows)[0].cpu()
                bad_indices = indices[bad_local].tolist()
                bad_smiles = [smiles[i] for i in bad_indices]
                bad_values = int(
                    (~torch.isfinite(batch_features[bad_local])).sum().item()
                )
                raise RuntimeError(
                    "KPGT produced NaN/Inf values before saving. "
                    f"Bad dataset rows={bad_indices[:20]}, "
                    f"bad value count={bad_values}, "
                    f"SMILES={bad_smiles[:20]}."
                )

            numpy_indices = indices.numpy()
            features[numpy_indices] = (
                batch_features.float().cpu().numpy()
            )
            written_rows[numpy_indices] = True

    if not written_rows.all():
        missing = np.flatnonzero(~written_rows).tolist()
        raise RuntimeError(
            f"KPGT extraction did not write {len(missing)} dataset rows; "
            f"first missing rows={missing[:20]}."
        )
    if not np.isfinite(features).all():
        bad_rows = np.flatnonzero(
            ~np.isfinite(features).all(axis=1)
        ).tolist()
        raise RuntimeError(
            "Extracted KPGT features still contain NaN or Inf values; "
            f"first bad rows={bad_rows[:20]}."
        )

    output_path.parent.mkdir(parents=True, exist_ok=True)
    payload = {
        "fps": features,
        "smiles": np.asarray(smiles, dtype=str),
        "source_rows": frame.index.to_numpy(dtype=np.int64),
        "config": np.asarray(args.config),
        "feature_dim": np.asarray(
            FEATURE_DIM, dtype=np.int64
        ),
    }
    if dedup_column:
        payload[dedup_column] = (
            frame[dedup_column].astype(str).to_numpy()
        )
    np.savez_compressed(output_path, **payload)
    print(f"Saved frozen KPGT features: {output_path}")
    print(f"Shape: {features.shape}")


if __name__ == "__main__":
    main()
