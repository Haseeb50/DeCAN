from decan.methods.baselines.dense import Dense
from decan.methods.baselines.dispfl import DisPFL
from decan.methods.baselines.fedbn import FedBN
from decan.methods.baselines.fedrolex import FedRolex
from decan.methods.baselines.fiarse import FIARSE
from decan.methods.baselines.fjord import FjORD
from decan.methods.baselines.groupnorm import GroupNorm
from decan.methods.baselines.heterofl import HeteroFL
from decan.methods.baselines.sentryfuse import SentryFuse

BASELINES = [Dense, HeteroFL, FjORD, FedRolex, FIARSE, DisPFL, FedBN, GroupNorm, SentryFuse]

__all__ = ["BASELINES"] + [baseline.__name__ for baseline in BASELINES]
