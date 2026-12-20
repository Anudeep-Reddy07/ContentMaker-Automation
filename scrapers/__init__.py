"""Media providers and approved-web discovery adapters."""

from __future__ import annotations

import httpx

from core.config import Settings
from core.logging import get_logger
from scrapers.base import BaseProvider
from scrapers.cleveland import ClevelandProvider
from scrapers.nasa import NasaProvider
from scrapers.openverse import OpenverseProvider
from scrapers.pexels import PexelsProvider
from scrapers.pixabay import PixabayProvider
from scrapers.smk import SmkProvider
from scrapers.unsplash import UnsplashProvider
from scrapers.web_scraper import build_site_providers
from scrapers.wikimedia import WikimediaProvider

logger = get_logger(__name__)

PROVIDER_CLASSES: dict[str, type[BaseProvider]] = {
    "wikimedia": WikimediaProvider,
    "openverse": OpenverseProvider,
    "nasa": NasaProvider,
    "cleveland": ClevelandProvider,
    "smk": SmkProvider,
    "pexels": PexelsProvider,
    "unsplash": UnsplashProvider,
    "pixabay": PixabayProvider,
}


def build_providers(settings: Settings, client: httpx.AsyncClient, cfg) -> dict[str, BaseProvider]:
    """Instantiate every usable provider; unavailable ones are reported, not raised."""
    providers: dict[str, BaseProvider] = {}
    for name, provider_cfg in cfg.providers.providers.items():
        if not provider_cfg.enabled:
            logger.info("provider %s disabled in config", name)
            continue
        if provider_cfg.requires_key and not provider_cfg.api_key:
            logger.info(
                "provider %s skipped: %s is not set", name, provider_cfg.key_env or "API key"
            )
            continue
        cls = PROVIDER_CLASSES.get(name)
        if cls is None:
            logger.warning("provider %s has no implementation; skipping", name)
            continue
        providers[name] = cls(provider_cfg, settings, client)

    # Approved-site discovery adapters, one provider per enabled site.
    registry = cfg.providers.web_registry
    if registry.enabled:
        web_cfg = provider_cfg_for_web(cfg)
        providers.update(build_site_providers(settings, client, registry, web_cfg))

    return providers


def provider_cfg_for_web(cfg):  # type: ignore[no-untyped-def]
    """Settings for web adapters, reusing the shared HTTP/politeness defaults."""
    from core.config import ProviderConfig

    return ProviderConfig(
        enabled=True,
        requires_key=False,
        base_url="",
        min_interval_s=cfg.providers.web_registry.request_delay_s,
    )


__all__ = [
    "PROVIDER_CLASSES",
    "BaseProvider",
    "ClevelandProvider",
    "NasaProvider",
    "OpenverseProvider",
    "PexelsProvider",
    "PixabayProvider",
    "SmkProvider",
    "WikimediaProvider",
    "build_providers",
]
