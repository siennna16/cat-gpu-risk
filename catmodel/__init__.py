"""GPU-accelerated catastrophe risk model (illustrative, synthetic data)."""
from .backend import available_backends, get_backend
from .catalogue import make_event_catalogue, make_portfolio
from .elt import build_elt
from .metrics import ep_table, peril_contribution, summary
from .treaty import Layer, layer_table
from .ylt import simulate

__all__ = [
    "available_backends",
    "get_backend",
    "make_event_catalogue",
    "make_portfolio",
    "build_elt",
    "simulate",
    "summary",
    "ep_table",
    "peril_contribution",
    "Layer",
    "layer_table",
]
