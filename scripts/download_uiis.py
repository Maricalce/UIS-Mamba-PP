#!/usr/bin/env python3
"""Download the official UIIS release and validate its COCO layout."""

import argparse
import json
import os
import shutil
import tempfile
from pathlib import Path
from zipfile import ZipFile

os.environ.setdefault("HF_HUB_DISABLE_XET", "1")


GOOGLE_DRIVE_URL = (
    "https://drive.google.com/file/d/"
    "1MwGvsr2kJgKBGbU3zoZlXiqSSiP1ysGR/view?usp=sharing"
)
HF_REPOSITORY = "LiamLian0727/UIIS"
HF_REVISION = "44ca5db46599f14faf8e57643014664435823738"
EXPECTED_IMAGES = {"train": 3937, "val": 691}
EXPECTED_CATEGORIES = 7


def validate_dataset(root: Path) -> None:
    for split, expected_count in EXPECTED_IMAGES.items():
        annotation_file = root / "annotations" / f"{split}.json"
        if not annotation_file.is_file():
            raise FileNotFoundError(f"Missing annotation file: {annotation_file}")
        payload = json.loads(annotation_file.read_text(encoding="utf-8"))
        images = payload.get("images", [])
        categories = payload.get("categories", [])
        if len(images) != expected_count:
            raise ValueError(
                f"{split}: expected {expected_count} images, found {len(images)}"
            )
        if len(categories) != EXPECTED_CATEGORIES:
            raise ValueError(
                f"{split}: expected {EXPECTED_CATEGORIES} categories, "
                f"found {len(categories)}"
            )
        missing = [
            image["file_name"]
            for image in images
            if not (root / split / image["file_name"]).is_file()
        ]
        if missing:
            raise FileNotFoundError(
                f"{split}: {len(missing)} annotated image(s) are missing; "
                f"first missing files: {missing[:3]}"
            )


def download_google_drive(output: Path) -> None:
    try:
        import gdown
    except ImportError as exc:
        raise RuntimeError("Install gdown first: python -m pip install gdown") from exc

    output.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(prefix="uiis-download-", dir=output.parent) as tmp:
        tmp_dir = Path(tmp)
        archive = tmp_dir / "UIIS_official.zip"
        result = gdown.download(GOOGLE_DRIVE_URL, output=str(archive), quiet=False)
        if not result or not archive.is_file():
            raise RuntimeError("Google Drive did not return the official UIIS archive")

        extract_dir = tmp_dir / "extracted"
        extract_dir.mkdir()
        with ZipFile(archive) as zipped:
            bad_member = zipped.testzip()
            if bad_member is not None:
                raise RuntimeError(f"Corrupt UIIS archive member: {bad_member}")
            base = extract_dir.resolve()
            for member in zipped.infolist():
                target = (extract_dir / member.filename).resolve()
                if target != base and base not in target.parents:
                    raise RuntimeError(f"Unsafe path in UIIS archive: {member.filename}")
            zipped.extractall(extract_dir)

        source = extract_dir / "UIIS" / "UDW"
        validate_dataset(source)
        output.mkdir(parents=True, exist_ok=True)
        for split in ("train", "val"):
            existing_annotation = output / "annotations" / f"{split}.json"
            source_annotation = source / "annotations" / f"{split}.json"
            if existing_annotation.exists() and (
                existing_annotation.read_bytes() != source_annotation.read_bytes()
            ):
                raise RuntimeError(
                    f"Existing {existing_annotation} differs from the official release; "
                    "move it aside before downloading"
                )
        shutil.copytree(source, output, dirs_exist_ok=True)


def download_huggingface(output: Path, workers: int) -> None:
    from huggingface_hub import snapshot_download

    snapshot_download(
        repo_id=HF_REPOSITORY,
        repo_type="dataset",
        revision=HF_REVISION,
        local_dir=str(output.resolve()),
        allow_patterns=["README.md", "annotations/*.json", "train/*.jpg", "val/*.jpg"],
        max_workers=workers,
    )


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--output", type=Path, default=Path("data/UIIS/UDW"))
    parser.add_argument("--source", choices=("google-drive", "huggingface"), default="google-drive")
    parser.add_argument("--workers", type=int, default=8)
    args = parser.parse_args()

    if args.source == "google-drive":
        download_google_drive(args.output)
    else:
        download_huggingface(args.output, args.workers)
    validate_dataset(args.output)
    print(f"Validated official UIIS data at {args.output.resolve()}")


if __name__ == "__main__":
    main()
