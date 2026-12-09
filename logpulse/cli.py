"""Command line for profile-driven onboarding, query, description, and profile drafting."""

from __future__ import annotations


def main(argv=None):
    from .core.cli import main as core_main

    return core_main(argv)


if __name__ == "__main__":
    import sys

    main(sys.argv[1:])
