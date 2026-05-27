# Author: Haoqin Zhang
# Module: baselines package

from .cnn import VanillaCNN
from .wdcnn import WDCNN
from .mscnn import MultiScaleCNN
from .dctln import DCTLN
from .mrf_gcn import MRFGCN
from .maml import MAMLNetwork
from .fsm3 import FSM3Network
from .sgcn import SGCN
from .mixmatch import MixMatchClassifier
from .fixmatch import FixMatchClassifier

__all__ = [
    "VanillaCNN",
    "WDCNN",
    "MultiScaleCNN",
    "DCTLN",
    "MRFGCN",
    "MAMLNetwork",
    "FSM3Network",
    "SGCN",
    "MixMatchClassifier",
    "FixMatchClassifier",
]
