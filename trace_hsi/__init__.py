"""TRACE inference from precomputed spectral, material and spatial evidence."""

from .model import TraceModel, assemble_evidence
from .io import load_evidence

__version__ = '0.1.1'
__all__ = ['TraceModel', 'assemble_evidence', 'load_evidence']
