"""Configuration loading and validation tests."""

from __future__ import annotations

import pytest
import yaml
from pydantic import ValidationError

from core.config import (
    Config,
    ScoringConfig,
    Settings,
    load_config,
)
from core.exceptions import ConfigError


def test_loads_real_config():
    config = load_config()
    assert isinstance(config, Config)
    assert config.settings.limits.max_search_candidates == 120
    assert set(config.usable_providers()) >= {"wikimedia", "openverse", "nasa"}
    assert config.scoring.weights.semantic_relevance == 0.40


def test_weights_must_sum_to_one():
    with pytest.raises(ValidationError):
        ScoringConfig.model_validate(
            {"weights": {"semantic_relevance": 0.5, "subject_accuracy": 0.5, "visual_quality": 0.5}}
        )


def test_negative_weight_rejected():
    with pytest.raises(ValidationError):
        ScoringConfig.model_validate(
            {
                "weights": {
                    "semantic_relevance": 1.2,
                    "subject_accuracy": -0.2,
                    "visual_quality": 0,
                    "composition": 0,
                    "uniqueness": 0,
                }
            }
        )


def test_clip_bounds_must_be_ordered():
    with pytest.raises(ValidationError):
        ScoringConfig.model_validate(
            {"normalization": {"clip_similarity": {"min": 0.4, "max": 0.2}}}
        )


def test_download_schemes_are_restricted():
    with pytest.raises(ValidationError):
        Settings.model_validate({"download": {"allowed_schemes": ["http", "file"]}})


def test_missing_config_file_raises(tmp_path):
    with pytest.raises(ConfigError):
        load_config(root=tmp_path)


def test_invalid_yaml_value_raises(tmp_path):
    config_dir = tmp_path / "config"
    config_dir.mkdir()
    for name in ("settings.yaml", "providers.yaml", "scoring.yaml", "subjects.yaml"):
        (config_dir / name).write_text("{}", encoding="utf-8")
    (config_dir / "providers.yaml").write_text("providers: {}", encoding="utf-8")
    with pytest.raises(ConfigError):
        load_config(root=tmp_path)


def test_provider_without_key_is_not_usable(monkeypatch):
    config = load_config()
    monkeypatch.delenv("PEXELS_API_KEY", raising=False)
    pexels = config.providers.providers["pexels"]
    assert pexels.requires_key is True
    assert pexels.api_key is None
    assert pexels.usable is False
    assert "pexels" not in config.usable_providers()


def test_provider_with_key_is_usable(monkeypatch):
    config = load_config()
    monkeypatch.setenv("PEXELS_API_KEY", "test-key-123")
    assert config.providers.providers["pexels"].usable is True


def test_config_hash_changes_with_scoring(tmp_path):
    config = load_config()
    before = config.scoring_hash()
    config.scoring.gates.semantic_relevance_min = 0.9
    assert config.scoring_hash() != before


def test_web_registry_site_requires_endpoint(tmp_path):
    source = (load_config().root / "config" / "providers.yaml").read_text(encoding="utf-8")
    data = yaml.safe_load(source)
    data["web_registry"]["sites"][0].pop("search_base")
    config_dir = tmp_path / "config"
    config_dir.mkdir()
    for name in ("settings.yaml", "scoring.yaml", "subjects.yaml"):
        (config_dir / name).write_text(
            (load_config().root / "config" / name).read_text(encoding="utf-8"), encoding="utf-8"
        )
    (config_dir / "providers.yaml").write_text(yaml.safe_dump(data), encoding="utf-8")
    with pytest.raises(ConfigError):
        load_config(root=tmp_path)


def test_paths_resolve_against_root():
    config = load_config()
    assert config.database_path.is_absolute()
    assert config.model_dir.name == "clip-vit-base-patch32"
