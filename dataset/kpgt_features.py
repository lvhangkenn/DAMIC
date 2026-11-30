"""Load the frozen 768-D KPGT graph readout from a 2304-D feature archive."""
from __future__ import annotations

from pathlib import Path
from typing import Iterable, Sequence

import numpy as np
import torch

KPGT_SOURCE_FEATURE_DIM = 2304
KPGT_FEATURE_DIM = 768
KPGT_GRAPH_READOUT_START = 1536
KPGT_GRAPH_READOUT_END = 2304
KPGT_FEATURE_FILENAME = "kpgt_base.npz"


def _as_smiles_list(smiles: Iterable[object]) -> list[str]:
    return [str(value) for value in smiles]


def load_kpgt_features(
    raw_dir: str | Path,
    expected_smiles: Sequence[object],
    filename: str = KPGT_FEATURE_FILENAME,
) -> torch.Tensor:
    """Load and validate the KPGT graph-readout features for a DAMIC dataset.

    Read graph features from ``kpgt_base.npz`` and validate SMILES row order.
    For 2304-D features, columns ``1536:2304`` contain the 768-D graph readout.
    """
    raw_dir = Path(raw_dir)
    feature_path = raw_dir / filename
    if not feature_path.is_file():
        raise FileNotFoundError(
            f"Missing frozen KPGT features: {feature_path}\n"
            "Generate them before constructing the PyG dataset, for example:\n"
            "  python tools/extract_kpgt_features.py --dataset pretrain\n"
            "or:\n"
            "  python tools/extract_kpgt_features.py --dataset finetune-molbace"
        )

    with np.load(feature_path, allow_pickle=False) as archive:
        if "fps" in archive:
            features = archive["fps"]
        elif "features" in archive:
            features = archive["features"]
        else:
            raise KeyError(
                f"{feature_path} must contain an 'fps' or 'features' array."
            )
        stored_smiles = archive["smiles"] if "smiles" in archive else None

    features = np.asarray(features, dtype=np.float32)
    expected = _as_smiles_list(expected_smiles)

    if features.ndim != 2:
        raise ValueError(
            f"Invalid KPGT feature shape in {feature_path}: {features.shape}; "
            "expected a 2-D array."
        )

    # ``KPGT.generate_fps`` concatenates features in this exact order:
    #   [fingerprint virtual node (768),
    #    descriptor virtual node (768),
    #    graph readout (768)]
    # Select the graph-readout block from concatenated KPGT features.
    if features.shape[1] == KPGT_SOURCE_FEATURE_DIM:
        features = features[
            :, KPGT_GRAPH_READOUT_START:KPGT_GRAPH_READOUT_END
        ]
    elif features.shape[1] != KPGT_FEATURE_DIM:
        raise ValueError(
            f"Invalid KPGT feature shape in {feature_path}: {features.shape}; "
            f"expected [N, {KPGT_SOURCE_FEATURE_DIM}] (full archive) or "
            f"[N, {KPGT_FEATURE_DIM}] (pre-sliced graph readout)."
        )

    features = np.ascontiguousarray(features, dtype=np.float32)
    if features.shape[1] != KPGT_FEATURE_DIM:
        raise RuntimeError(
            f"KPGT graph-readout slicing produced shape {features.shape}; "
            f"expected [N, {KPGT_FEATURE_DIM}]."
        )

    if features.shape[0] != len(expected):
        raise ValueError(
            f"KPGT row count mismatch in {feature_path}: {features.shape[0]} "
            f"features for {len(expected)} dataset rows. Regenerate the file "
            "from the exact source CSV used by this dataset."
        )
    if not np.isfinite(features).all():
        bad_count = int((~np.isfinite(features)).sum())
        raise ValueError(f"{feature_path} contains {bad_count} non-finite values.")

    if stored_smiles is not None:
        stored = _as_smiles_list(stored_smiles.tolist())
        if stored != expected:
            mismatch = next(
                (
                    idx
                    for idx, (left, right) in enumerate(zip(stored, expected))
                    if left != right
                ),
                None,
            )
            if mismatch is None and len(stored) != len(expected):
                mismatch = min(len(stored), len(expected))
            raise ValueError(
                f"SMILES order mismatch for {feature_path} at row {mismatch}. "
                "Delete the feature file and regenerate it from the current CSV."
            )

    return torch.from_numpy(features)
