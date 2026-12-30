"""Run FlashMVS as a module."""

import struct
import sys

from .cli import main

try:
    main()
except (ValueError, OSError, RuntimeError, ImportError, struct.error) as exc:
    sys.exit(f"FlashMVS: {exc}")
