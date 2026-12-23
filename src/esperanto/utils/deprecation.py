"""Helpers for announcing deprecations."""

import warnings
from typing import Generic, Optional, TypeVar

T = TypeVar("T")


class DeprecatedClassAttribute(Generic[T]):
    """Class attribute that emits a ``DeprecationWarning`` when read.

    Works on the class and on instances. ``value`` gives the library itself
    access without the warning.
    """

    def __init__(self, value: T, instead: str) -> None:
        self.value = value
        self._instead = instead
        self._name = ""

    def __set_name__(self, owner: type, name: str) -> None:
        self._name = name

    def __get__(self, instance: object, owner: Optional[type] = None) -> T:
        # Name the class the caller used, which may inherit the attribute.
        cls = owner or type(instance)
        warnings.warn(
            f"{cls.__name__}.{self._name} is deprecated and will be removed in 3.0. {self._instead}",
            DeprecationWarning,
            stacklevel=2,
        )
        return self.value
