"""CLIP ViT-B/32 ONNX model lifecycle.

The model is a pinned revision of ``Xenova/clip-vit-base-patch32`` (MIT), an
ONNX export of OpenAI CLIP ViT-B/32 with split vision/text encoders. Files are
downloaded from Hugging Face, verified against recorded SHA-256 digests, cached
on disk (and, in Actions, via the GitHub cache), and loaded lazily into a single
CPU session per encoder.

Model failure is fatal by design: the pipeline must never quietly degrade to
metadata-only scoring.
"""

from __future__ import annotations

import hashlib
import time
from dataclasses import dataclass, field
from pathlib import Path

import httpx

from core.config import Settings
from core.exceptions import ModelError
from core.logging import get_logger

logger = get_logger(__name__)

#: Files that must exist before inference can start.
REQUIRED_FILES = (
    "onnx/vision_model.onnx",
    "onnx/text_model.onnx",
    "tokenizer.json",
)


@dataclass
class ModelPaths:
    root: Path
    vision_model: Path
    text_model: Path
    tokenizer: Path

    def as_dict(self) -> dict[str, str]:
        return {
            "root": str(self.root),
            "vision_model": str(self.vision_model),
            "text_model": str(self.text_model),
            "tokenizer": str(self.tokenizer),
        }


@dataclass
class ModelInfo:
    model_id: str
    revision: str
    license: str
    name: str
    files: dict[str, dict[str, int | str | None]] = field(default_factory=dict)


def sha256_file(path: Path, chunk_size: int = 1 << 20) -> str:
    digest = hashlib.sha256()
    with Path(path).open("rb") as handle:
        for chunk in iter(lambda: handle.read(chunk_size), b""):
            digest.update(chunk)
    return digest.hexdigest()


class ClipModelManager:
    def __init__(self, settings: Settings, *, model_dir: Path | None = None) -> None:
        self.settings = settings
        self.vision_cfg = settings.vision
        self.model_dir = Path(model_dir) if model_dir else Path(self.vision_cfg.model_dir)
        self._vision_session = None
        self._text_session = None
        self._paths: ModelPaths | None = None
        self.init_seconds: float | None = None

    # -- file management -------------------------------------------------
    @property
    def paths(self) -> ModelPaths:
        if self._paths is None:
            raise ModelError("model files have not been prepared yet; call ensure_files()")
        return self._paths

    def ensure_files(self, *, download: bool = True) -> ModelPaths:
        """Verify local files, downloading any that are missing or corrupt."""
        self.model_dir.mkdir(parents=True, exist_ok=True)
        for relative in REQUIRED_FILES:
            target = self.model_dir / relative
            expected = self.vision_cfg.files.get(relative)
            if self._verify(target, expected):
                continue
            if target.exists():
                logger.warning("model file %s failed verification; re-downloading", relative)
                target.unlink(missing_ok=True)
            if not download:
                raise ModelError(f"missing model file: {target}")
            self._download(relative, target)
            if not self._verify(target, expected):
                raise ModelError(
                    f"model file {relative} failed SHA-256 verification after download"
                )
        self._paths = ModelPaths(
            root=self.model_dir,
            vision_model=self.model_dir / "onnx/vision_model.onnx",
            text_model=self.model_dir / "onnx/text_model.onnx",
            tokenizer=self.model_dir / "tokenizer.json",
        )
        logger.info("model ready at %s (revision %s)", self.model_dir, self.vision_cfg.revision)
        return self._paths

    def _verify(self, path: Path, expected: str | None) -> bool:
        if not path.exists() or path.stat().st_size == 0:
            return False
        if not expected:
            return True
        return sha256_file(path) == expected

    def _download(self, relative: str, target: Path) -> None:
        if not self.vision_cfg.revision:
            raise ModelError(
                "vision.revision is not pinned; refusing to download an unpinned model"
            )
        url = (
            f"{self.vision_cfg.hf_base_url.rstrip('/')}/{self.vision_cfg.model_id}"
            f"/resolve/{self.vision_cfg.revision}/{relative}"
        )
        target.parent.mkdir(parents=True, exist_ok=True)
        partial = target.with_suffix(target.suffix + ".part")
        logger.info("downloading model file %s", relative)
        started = time.monotonic()
        try:
            with (
                httpx.Client(follow_redirects=True, timeout=120.0) as client,
                client.stream("GET", url) as response,
            ):
                if response.status_code >= 400:
                    raise ModelError(f"failed to download {relative}: HTTP {response.status_code}")
                with partial.open("wb") as handle:
                    for chunk in response.iter_bytes(1 << 20):
                        handle.write(chunk)
        except httpx.HTTPError as exc:
            partial.unlink(missing_ok=True)
            raise ModelError(f"network failure downloading {relative}", detail=str(exc)) from exc
        except Exception:
            partial.unlink(missing_ok=True)
            raise
        partial.replace(target)
        logger.info(
            "downloaded %s (%.1f MB in %.1fs)",
            relative,
            target.stat().st_size / (1024 * 1024),
            time.monotonic() - started,
        )

    # -- inference sessions ----------------------------------------------
    def _session_options(self, *, for_vision: bool):  # type: ignore[no-untyped-def]
        import onnxruntime as ort

        options = ort.SessionOptions()
        options.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
        options.intra_op_num_threads = max(1, self.vision_cfg.intra_op_threads)
        options.inter_op_num_threads = max(1, self.vision_cfg.inter_op_threads)
        options.execution_mode = ort.ExecutionMode.ORT_SEQUENTIAL
        if for_vision:
            options.enable_mem_pattern = True
        return options

    def _open_session(self, path: Path, *, for_vision: bool):  # type: ignore[no-untyped-def]
        import onnxruntime as ort

        providers = ["CPUExecutionProvider"]
        requested = self.vision_cfg.execution_provider
        if requested != "CPUExecutionProvider":
            logger.warning("execution provider %s is not supported; using CPU", requested)
        try:
            session = ort.InferenceSession(
                str(path),
                sess_options=self._session_options(for_vision=for_vision),
                providers=providers,
            )
        except Exception as exc:
            raise ModelError(
                f"failed to initialise ONNX session for {path.name}: {exc}",
                detail="check that onnxruntime is installed and the model files are intact",
            ) from exc
        if "CPUExecutionProvider" not in session.get_providers():
            raise ModelError("ONNX Runtime did not expose CPUExecutionProvider")
        return session

    @property
    def vision_session(self):  # type: ignore[no-untyped-def]
        if self._vision_session is None:
            self.ensure_files()
            if self.init_seconds is None:
                started = time.perf_counter()
                self._vision_session = self._open_session(self.paths.vision_model, for_vision=True)
                self._text_session = self._open_session(self.paths.text_model, for_vision=False)
                self.init_seconds = time.perf_counter() - started
            else:
                self._vision_session = self._open_session(self.paths.vision_model, for_vision=True)
        return self._vision_session

    @property
    def text_session(self):  # type: ignore[no-untyped-def]
        if self._text_session is None:
            _ = self.vision_session  # initialises both sessions together
        return self._text_session

    def info(self) -> ModelInfo:
        files: dict[str, dict[str, int | str | None]] = {}
        for relative in REQUIRED_FILES:
            path = self.model_dir / relative
            if path.exists():
                files[relative] = {
                    "size_bytes": path.stat().st_size,
                    "sha256": sha256_file(path),
                }
        return ModelInfo(
            model_id=self.vision_cfg.model_id,
            revision=self.vision_cfg.revision,
            license=self.vision_cfg.model_license,
            name=self.vision_cfg.model_name,
            files=files,
        )
