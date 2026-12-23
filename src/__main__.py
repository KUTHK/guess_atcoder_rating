"""Run the project without Windows batch wrappers: python -m src <command>."""
from .cli import main

if __name__ == "__main__":
    raise SystemExit(main())
