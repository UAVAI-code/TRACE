"""Verify source files, bundled assets and frozen TRACE predictions."""
from pathlib import Path
from trace_hsi.verification import verify

if __name__ == '__main__':
    verify(Path(__file__).resolve().parent)
