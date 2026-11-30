#!/usr/bin/env python3
import argparse
import json
import re
import tarfile
import time
import urllib.request
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from rdkit import Chem


QM9_XYZ_URL = "https://figshare.com/ndownloader/files/3195389"
HAR2EV = 27.211386246
EXPECTED_TOTAL = 133885
EXPECTED_SKIP = 3054
EXPECTED_KEEP = 130831


def parse_args():
    parser = argparse.ArgumentParser(
        description=(
            "Prepare QM9 for the 1D + KPGT + UniMol downstream pipeline. "
            "Use the ORIGINAL QM9 XYZ archive only as the SMILES source; "
            "keep local PyG gdb9.sdf.csv labels and uncharacterized.txt."
        )
    )
    parser.add_argument(
        "--pyg-raw-dir",
        default="raw_data/_qm9_pyg_source/raw",
        help=(
            "Directory containing gdb9.sdf.csv and uncharacterized.txt. "
            "Default: raw_data/_qm9_pyg_source/raw"
        ),
    )
    parser.add_argument(
        "--xyz-archive",
        default="",
        help=(
            "Optional local dsgdb9nsd.xyz.tar.bz2. "
            "If omitted, the original QM9 archive is downloaded from Figshare."
        ),
    )
    parser.add_argument(
        "--xyz-cache-dir",
        default="raw_data/_qm9_xyz_source",
        help=(
            "Cache directory for the original QM9 XYZ archive when "
            "--xyz-archive is not supplied."
        ),
    )
    parser.add_argument(
        "--root",
        default="raw_data/qm9",
        help="Output dataset root. Default: raw_data/qm9",
    )
    parser.add_argument(
        "--split-seed",
        type=int,
        default=0,
        help="Fixed random 80/10/10 split seed. Default: 0",
    )
    return parser.parse_args()


def require_file(path: Path):
    if not path.is_file():
        raise FileNotFoundError(f"Required file not found: {path}")


def download_with_progress(url: str, dst: Path, retries: int = 5):
    dst.parent.mkdir(parents=True, exist_ok=True)

    if dst.exists() and dst.stat().st_size > 0:
        print(f"Using existing XYZ archive: {dst}")
        return

    part = Path(str(dst) + ".part")

    for attempt in range(1, retries + 1):
        try:
            print(f"Downloading original QM9 XYZ archive ({attempt}/{retries})...")
            print(url)

            with urllib.request.urlopen(url, timeout=180) as response:
                total = int(response.headers.get("Content-Length", "0"))
                downloaded = 0
                last_print = 0

                with open(part, "wb") as f:
                    while True:
                        chunk = response.read(1024 * 1024)
                        if not chunk:
                            break
                        f.write(chunk)
                        downloaded += len(chunk)

                        if downloaded - last_print >= 10 * 1024 * 1024:
                            if total > 0:
                                pct = 100.0 * downloaded / total
                                print(
                                    f"  {downloaded / 1024**2:.1f} MB "
                                    f"({pct:.1f}%)"
                                )
                            else:
                                print(f"  {downloaded / 1024**2:.1f} MB")
                            last_print = downloaded

            part.replace(dst)
            print(f"Saved: {dst}")
            return

        except Exception as exc:
            print(f"Download failed: {exc}")
            if part.exists():
                part.unlink()
            if attempt == retries:
                raise
            time.sleep(3)


def get_xyz_archive(args) -> Path:
    if args.xyz_archive:
        path = Path(args.xyz_archive)
        require_file(path)
        print(f"Using supplied XYZ archive: {path}")
        return path

    cache_dir = Path(args.xyz_cache_dir)
    cache_dir.mkdir(parents=True, exist_ok=True)
    path = cache_dir / "dsgdb9nsd.xyz.tar.bz2"

    download_with_progress(QM9_XYZ_URL, path)
    return path


def read_skip_ids(path: Path):
    """
    Match PyG's official QM9 uncharacterized filtering.
    The file stores 1-based GDB molecule indices.
    """
    text = path.read_text(encoding="utf-8", errors="ignore")
    lines = text.split("\n")[9:-2]

    ids = []
    for line in lines:
        fields = line.split()
        if not fields:
            continue
        ids.append(int(fields[0]))

    ids = sorted(set(ids))

    if len(ids) != EXPECTED_SKIP:
        raise RuntimeError(
            f"Expected {EXPECTED_SKIP} uncharacterized IDs, got {len(ids)} "
            f"from {path}"
        )

    print(f"Loaded {len(ids)} uncharacterized molecule IDs.")
    return set(ids)


def parse_gdb_id(value, fallback=None):
    match = re.search(r"(\d+)", str(value))
    if match is not None:
        return int(match.group(1))
    if fallback is not None:
        return int(fallback)
    raise ValueError(f"Cannot parse QM9/GDB ID: {value}")


def parse_xyz_filename_id(filename):
    """
    Parse the molecule ID from original QM9 XYZ filenames such as:
        dsgdb9nsd_000001.xyz

    IMPORTANT:
    Do not use a generic first-number regex here, because it would match
    the '9' in 'dsgdb9nsd' and map every archive member to molecule 9.
    """
    name = Path(filename).name
    match = re.search(r"_(\d+)\.xyz$", name, flags=re.IGNORECASE)
    if match is None:
        raise ValueError(f"Cannot parse QM9 XYZ filename: {filename}")
    return int(match.group(1))


def read_labels(csv_path: Path):
    """
    Keep the same local PyG gdb9.sdf.csv labels.
    HOMO/LUMO/GAP are converted from Hartree to eV.
    """
    df = pd.read_csv(csv_path)

    if len(df) != EXPECTED_TOTAL:
        raise RuntimeError(
            f"Expected {EXPECTED_TOTAL} rows in {csv_path}, got {len(df)}."
        )

    normalized = {
        str(col).strip().lower(): col
        for col in df.columns
    }

    required = {"homo", "lumo", "gap"}
    if not required.issubset(normalized):
        raise RuntimeError(
            f"Cannot locate HOMO/LUMO/GAP in {csv_path}. "
            f"Columns: {list(df.columns)}"
        )

    id_col = df.columns[0]

    result = pd.DataFrame(
        {
            "gdb_id": [
                parse_gdb_id(v, fallback=i + 1)
                for i, v in enumerate(df[id_col].astype(str))
            ],
            "HOMO": (
                pd.to_numeric(df[normalized["homo"]], errors="raise")
                * HAR2EV
            ),
            "LUMO": (
                pd.to_numeric(df[normalized["lumo"]], errors="raise")
                * HAR2EV
            ),
            "GAP": (
                pd.to_numeric(df[normalized["gap"]], errors="raise")
                * HAR2EV
            ),
        }
    )

    if result["gdb_id"].duplicated().any():
        raise RuntimeError("Duplicate GDB IDs found in gdb9.sdf.csv.")

    if set(result["gdb_id"]) != set(range(1, EXPECTED_TOTAL + 1)):
        raise RuntimeError(
            "gdb9.sdf.csv IDs are not exactly GDB 1..133885."
        )

    print("Loaded HOMO/LUMO/GAP labels from local gdb9.sdf.csv.")
    return result


def parse_original_xyz_smiles(archive: Path, skip_ids):
    """
    Read SMILES directly from the ORIGINAL QM9 XYZ files.

    The original QM9 data descriptor states that, after the atom block,
    harmonic frequencies, SMILES and InChI are appended as extra lines.
    Therefore, after stripping blank lines, the second-to-last line is the
    SMILES line and the last line is the InChI line.

    The SMILES line may contain two whitespace-separated SMILES strings.
    We use the FIRST one: the original GDB-17 SMILES. This avoids deriving
    connectivity/bond orders from any SDF file.

    Only the 130831 retained molecules are required to pass normal RDKit
    parsing. No sanitize=False fallback, no repair, no silent skipping.
    """
    smiles_map = {}
    bad = []
    xyz_count = 0

    print(f"Reading original QM9 XYZ archive: {archive}")

    with tarfile.open(archive, mode="r:bz2") as tf:
        for member in tf:
            if not member.isfile():
                continue
            if not member.name.lower().endswith(".xyz"):
                continue

            xyz_count += 1

            # File names are like dsgdb9nsd_000001.xyz.
            # Use the trailing numeric field, not the "9" in "dsgdb9nsd".
            gdb_id = parse_xyz_filename_id(member.name)

            extracted = tf.extractfile(member)
            if extracted is None:
                raise RuntimeError(
                    f"Could not read archive member: {member.name}"
                )

            text = extracted.read().decode("utf-8", errors="replace")
            lines = [
                line.strip()
                for line in text.splitlines()
                if line.strip()
            ]

            if len(lines) < 4:
                raise RuntimeError(
                    f"Unexpectedly short XYZ file: {member.name}"
                )

            try:
                n_atoms = int(lines[0])
            except ValueError as exc:
                raise RuntimeError(
                    f"Cannot parse atom count in {member.name}: {lines[0]}"
                ) from exc

            # Basic format sanity check:
            # atom count + comment + atoms + freq + SMILES + InChI.
            if len(lines) < n_atoms + 5:
                raise RuntimeError(
                    f"Unexpected QM9 XYZ format in {member.name}: "
                    f"n_atoms={n_atoms}, nonempty_lines={len(lines)}"
                )

            if gdb_id in skip_ids:
                if xyz_count % 10000 == 0:
                    print(f"  scanned {xyz_count}/{EXPECTED_TOTAL}")
                continue

            smiles_fields = lines[-2].split()
            if not smiles_fields:
                raise RuntimeError(
                    f"Missing SMILES line in {member.name}"
                )

            # The first SMILES is the original GDB-17 SMILES.
            smiles = smiles_fields[0]

            mol = Chem.MolFromSmiles(smiles)
            if mol is None:
                bad.append((gdb_id, member.name, smiles))
            else:
                canonical = Chem.MolToSmiles(
                    mol,
                    isomericSmiles=True,
                )
                smiles_map[gdb_id] = canonical

            if xyz_count % 10000 == 0:
                print(f"  scanned {xyz_count}/{EXPECTED_TOTAL}")

    if xyz_count != EXPECTED_TOTAL:
        raise RuntimeError(
            f"Expected {EXPECTED_TOTAL} XYZ files, found {xyz_count}."
        )

    # There should be one retained SMILES per non-skipped GDB ID.
    expected_ids = set(range(1, EXPECTED_TOTAL + 1)) - skip_ids
    observed_ids = set(smiles_map)
    if observed_ids != expected_ids and not bad:
        missing = sorted(expected_ids - observed_ids)
        extra = sorted(observed_ids - expected_ids)
        raise RuntimeError(
            "QM9 XYZ ID alignment check failed. "
            f"missing={missing[:20]}, extra={extra[:20]}"
        )

    if bad:
        preview = "\n".join(
            f"gdb_id={gdb_id}, file={name}, smiles={smiles}"
            for gdb_id, name, smiles in bad[:20]
        )
        raise RuntimeError(
            f"{len(bad)} retained ORIGINAL QM9 SMILES failed normal "
            "RDKit parsing.\n"
            "No molecule was repaired or skipped.\n"
            f"First failures:\n{preview}"
        )

    if len(smiles_map) != EXPECTED_KEEP:
        missing = sorted(
            set(range(1, EXPECTED_TOTAL + 1))
            - skip_ids
            - set(smiles_map)
        )
        raise RuntimeError(
            f"Expected {EXPECTED_KEEP} retained valid SMILES, got "
            f"{len(smiles_map)}. First missing IDs: {missing[:20]}"
        )

    print(
        f"All {EXPECTED_KEEP} retained original QM9 SMILES "
        "passed normal RDKit parsing."
    )
    return smiles_map


def build_assays(labels, smiles_map, skip_ids):
    rows = []

    for row in labels.itertuples(index=False):
        gdb_id = int(row.gdb_id)

        if gdb_id in skip_ids:
            continue

        smiles = smiles_map.get(gdb_id)
        if smiles is None:
            raise RuntimeError(
                f"No valid original SMILES for gdb_{gdb_id}."
            )

        rows.append(
            {
                "mol_id": f"gdb_{gdb_id}",
                "smiles": smiles,
                "HOMO": float(row.HOMO),
                "LUMO": float(row.LUMO),
                "GAP": float(row.GAP),
            }
        )

    assays = pd.DataFrame(rows)

    if len(assays) != EXPECTED_KEEP:
        raise RuntimeError(
            f"Expected {EXPECTED_KEEP} final molecules, got {len(assays)}."
        )

    if assays["mol_id"].duplicated().any():
        raise RuntimeError("Duplicate mol_id in final assays.")

    return assays


def save_outputs(assays, root: Path, split_seed: int, xyz_archive: Path):
    raw_dir = root / "raw"
    split_dir = root / "split" / "random"

    raw_dir.mkdir(parents=True, exist_ok=True)
    split_dir.mkdir(parents=True, exist_ok=True)

    assays_path = raw_dir / "assays.csv.gz"
    assays.to_csv(
        assays_path,
        index=False,
        compression="gzip",
    )

    meta = {
        "num_tasks": 3,
        "start_column": 2,
        "eval_metric": "avg_mae",
        "task_type": "regression",
        "task_names": ["HOMO", "LUMO", "GAP"],
        "num_molecules": EXPECTED_KEEP,
        "target_unit": "eV",
        "smiles_source": (
            "Original QM9 Figshare XYZ archive, first SMILES entry "
            "from each retained molecule"
        ),
        "smiles_archive": str(xyz_archive),
        "label_source": "Local PyG gdb9.sdf.csv",
        "filter_source": "Local PyG uncharacterized.txt",
        "split": "fixed_random_80_10_10",
        "split_seed": split_seed,
        "unimol": {
            "data_type": "molecule",
            "remove_hs": False,
        },
    }

    meta_path = raw_dir / "meta.json"
    meta_path.write_text(
        json.dumps(meta, indent=2),
        encoding="utf-8",
    )

    rng = np.random.RandomState(split_seed)
    perm = rng.permutation(len(assays))

    n_train = int(0.8 * len(assays))
    n_valid = int(0.1 * len(assays))

    split = {
        "train": torch.tensor(
            perm[:n_train],
            dtype=torch.long,
        ),
        "valid": torch.tensor(
            perm[n_train:n_train + n_valid],
            dtype=torch.long,
        ),
        "test": torch.tensor(
            perm[n_train + n_valid:],
            dtype=torch.long,
        ),
    }

    split_path = split_dir / "split_dict.pt"
    torch.save(split, split_path)

    total = sum(len(v) for v in split.values())
    if total != EXPECTED_KEEP:
        raise RuntimeError(
            f"Split sizes sum to {total}, expected {EXPECTED_KEEP}."
        )

    print()
    print("=" * 72)
    print("QM9 preparation completed successfully.")
    print("=" * 72)
    print(f"assays: {assays_path}")
    print(f"meta:   {meta_path}")
    print(f"split:  {split_path}")
    print(
        f"count: train={len(split['train'])}, "
        f"valid={len(split['valid'])}, "
        f"test={len(split['test'])}, "
        f"total={len(assays)}"
    )
    print("targets: HOMO / LUMO / GAP (eV)")
    print(
        'UniMol: UniMolRepr(data_type="molecule", remove_hs=False)'
    )
    print()
    print("Next step:")
    print(
        "python tools/extract_kpgt_features.py "
        "--dataset finetune-qm9"
    )


def main():
    args = parse_args()

    pyg_raw = Path(args.pyg_raw_dir)
    labels_path = pyg_raw / "gdb9.sdf.csv"
    skip_path = pyg_raw / "uncharacterized.txt"

    require_file(labels_path)
    require_file(skip_path)

    xyz_archive = get_xyz_archive(args)

    print()
    print("Sources:")
    print(f"  labels: {labels_path}")
    print(f"  skip:   {skip_path}")
    print(f"  SMILES: {xyz_archive}")
    print()

    skip_ids = read_skip_ids(skip_path)
    labels = read_labels(labels_path)
    smiles_map = parse_original_xyz_smiles(
        archive=xyz_archive,
        skip_ids=skip_ids,
    )

    assays = build_assays(
        labels=labels,
        smiles_map=smiles_map,
        skip_ids=skip_ids,
    )

    save_outputs(
        assays=assays,
        root=Path(args.root),
        split_seed=args.split_seed,
        xyz_archive=xyz_archive,
    )


if __name__ == "__main__":
    main()
