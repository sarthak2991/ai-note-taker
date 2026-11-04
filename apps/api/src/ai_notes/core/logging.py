import logging

LOG_FORMAT = (
    "%(asctime)s level=%(levelname)s logger=%(name)s "
    "source=%(filename)s:%(lineno)d %(message)s"
)


def configure_logging(level: str) -> None:
    """Configure privacy-safe logging with the emitting source location."""

    logging.basicConfig(
        level=level.upper(),
        format=LOG_FORMAT,
        force=True,
    )
