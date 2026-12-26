from __future__ import annotations

from importlib import import_module


def module(name: str) -> object:
    """A library that says nothing about its types: whoever loads it writes down what it uses of it, as a Protocol."""
    return import_module(name)
