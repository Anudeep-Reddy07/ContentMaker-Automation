"""Download, verify and report the pinned CLIP ONNX model.

Usage:
    uv run python -m scripts.setup_models            # download + verify
    uv run python -m scripts.setup_models --verify   # verify only (no network)

Writes ``MODEL_INFO.json`` next to the model files and optionally records the
digests in SQLite.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from core.config import load_config
from core.exceptions import ModelError
from core.logging import configure_logging, get_logger
from database.connection import Database
from database.repository import Repository
from vision.model_manager import ClipModelManager

logger = get_logger("scripts.setup_models")


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Set up the CLIP ViT-B/32 ONNX model")
    parser.add_argument("--verify", action="store_true", help="verify existing files only")
    parser.add_argument("--json", action="store_true", help="print machine-readable output")
    parser.add_argument("--record", action="store_true", help="record digests in SQLite")
    args = parser.parse_args(argv)

    config = load_config()
    configure_logging(config.settings.app.log_level)
    manager = ClipModelManager(config.settings, model_dir=config.model_dir)

    try:
        manager.ensure_files(download=not args.verify)
    except ModelError as exc:
        logger.error("model setup failed: %s (%s)", exc.message, exc.detail or "")
        return 2

    info = manager.info()
    total_bytes = sum(int(f["size_bytes"] or 0) for f in info.files.values())
    payload = {
        "model_id": info.model_id,
        "model_name": info.name,
        "revision": info.revision,
        "license": info.license,
        "source": f"{config.settings.vision.hf_base_url}/{info.model_id}",
        "total_size_bytes": total_bytes,
        "total_size_mb": round(total_bytes / (1024 * 1024), 1),
        "files": info.files,
        "preprocessing": {
            "image_size": config.settings.vision.image_size,
            "mean": config.settings.vision.image_mean,
            "std": config.settings.vision.image_std,
            "max_text_tokens": 77,
        },
        "execution_provider": "CPUExecutionProvider",
    }
    info_path = config.model_dir / "MODEL_INFO.json"
    info_path.write_text(json.dumps(payload, indent=2), encoding="utf-8")

    if args.record:
        db = Database(config.database_path)
        repo = Repository(db)
        repo.record_model_files(
            info.model_id,
            info.revision,
            [
                (name, str(meta["sha256"]), int(meta["size_bytes"] or 0))
                for name, meta in info.files.items()
            ],
        )
        db.close()

    if args.json:
        print(json.dumps(payload, indent=2))
    else:
        print(f"model:    {info.name} ({info.model_id})")
        print(f"revision: {info.revision}")
        print(f"license:  {info.license}")
        print(f"location: {config.model_dir}")
        print(f"size:     {payload['total_size_mb']} MB across {len(info.files)} files")
        for name, meta in info.files.items():
            print(
                f"  - {name}: {int(meta['size_bytes'] or 0) / (1024 * 1024):.1f} MB sha256={meta['sha256']}"
            )
        print(f"info:     {Path(info_path).relative_to(config.root)}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
