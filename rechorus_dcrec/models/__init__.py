"""Model registry for ReChorus-DCRec."""

from .base_model import BaseModel, GeneralModel, SequentialModel
from .general import POP, BPRMF
from .sequential import GRU4Rec, NARM, Caser, SASRec
from .dcrec import DCRec
from .adadcrec import AdaDCRec

MODEL_REGISTRY = {
    "POP": POP,
    "BPRMF": BPRMF,
    "GRU4Rec": GRU4Rec,
    "NARM": NARM,
    "Caser": Caser,
    "SASRec": SASRec,
    "DCRec": DCRec,
    "AdaDCRec": AdaDCRec,
}

__all__ = [
    "BaseModel",
    "GeneralModel",
    "SequentialModel",
    "POP",
    "BPRMF",
    "GRU4Rec",
    "NARM",
    "Caser",
    "SASRec",
    "DCRec",
    "AdaDCRec",
    "MODEL_REGISTRY",
]
