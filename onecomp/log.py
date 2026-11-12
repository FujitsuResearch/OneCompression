"""

Copyright 2025-2026 Fujitsu Ltd.

Author: Keiji Kimura

"""

import logging
import os
from logging import Filter, basicConfig, getLogger


class _RankZeroFilter(Filter):
    """Allow OneComp log records only on rank 0 when launched by torchrun."""

    def filter(self, record):
        if not (record.name == "onecomp" or record.name.startswith("onecomp.")):
            return True

        rank = os.environ.get("RANK")
        return rank is None or int(rank) == 0


def setup_logger(level: str = "INFO", basic: str = "WARNING", filemode: str = "w", **kwargs):
    """Setup the logger

    Args:
        level: Logging level for the 'onecomp' logger.
        basic: Logging level for the root logger used in `basicConfig`.
        **kwargs: Additional keyword arguments.
        logfile: Name of the log file to write logs to.
    """

    # Make keyword argument for the `basicConfig` function
    basic_config_args = {
        "level": basic,
        "format": "%(message)s",
    }
    if "logfile" in kwargs:
        basic_config_args["filename"] = kwargs["logfile"]
        basic_config_args["filemode"] = filemode

    basicConfig(**basic_config_args)
    getLogger("onecomp").setLevel(level)

    # setup_logger() is commonly called before init_process_group(), so use
    # torchrun's environment instead of querying torch.distributed here.
    rank_zero_filter = _RankZeroFilter()
    for handler in logging.getLogger().handlers:
        if not any(isinstance(item, _RankZeroFilter) for item in handler.filters):
            handler.addFilter(rank_zero_filter)
