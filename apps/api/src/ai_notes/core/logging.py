import logging


def configure_logging(level: str) -> None:
    """Configure privacy-safe application logging once at startup."""

    logging.basicConfig(
        level=level.upper(),
        format="%(asctime)s level=%(levelname)s logger=%(name)s %(message)s",
        force=True,
    )
