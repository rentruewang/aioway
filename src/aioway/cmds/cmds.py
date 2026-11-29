# Copyright (c) AIoWay Authors - All Rights Reserved

from collections import abc as cabc

import loguru as L
import functools
from aioway._utils import render_fcall

__all__ = ["cmd"]


def cmd():
    def decorator[**P, T](func: cabc.Callable[P, T]) -> cabc.Callable[P, T]:
        @functools.wraps(func)
        def wrapper(*args: P.args, **kwargs: P.kwargs) -> T:
            # Right now, `Cmd` simply calls.
            L.logger.info(render_fcall(func, *args, **kwargs))
            return func(*args, **kwargs)

        return wrapper

    return decorator
