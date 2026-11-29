# Copyright (c) AIoWay Authors - All Rights Reserved


import loguru as L
from collections import abc as cabc

__all__ = ["cmd"]


def cmd():
    def decorator[**P, T](func: cabc.Callable[P, T]) -> cabc.Callable[P, T]:
        return func

    return decorator
