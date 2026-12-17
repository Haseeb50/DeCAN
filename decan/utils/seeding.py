import random

import numpy as np
import torch


def seed_everything(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)


class NodeGenerators:
    def __init__(self, seed, num_nodes):
        self.shuffle = [torch.Generator().manual_seed(seed * 1000 + i) for i in range(num_nodes)]
        self.modality_dropout = [np.random.default_rng([seed, i, 1]) for i in range(num_nodes)]
        self.method = [np.random.default_rng([seed, i, 2]) for i in range(num_nodes)]

    def state_dict(self):
        state = {
            "python": random.getstate(),
            "numpy": np.random.get_state(),
            "torch": torch.get_rng_state(),
            "shuffle": [generator.get_state() for generator in self.shuffle],
            "modality_dropout": [generator.bit_generator.state for generator in self.modality_dropout],
            "method": [generator.bit_generator.state for generator in self.method],
        }
        if torch.cuda.is_available():
            state["cuda"] = torch.cuda.get_rng_state_all()
        return state

    def load_state_dict(self, state):
        random.setstate(state["python"])
        np.random.set_state(state["numpy"])
        torch.set_rng_state(state["torch"])
        for generator, saved in zip(self.shuffle, state["shuffle"]):
            generator.set_state(saved)
        for generator, saved in zip(self.modality_dropout, state["modality_dropout"]):
            generator.bit_generator.state = saved
        for generator, saved in zip(self.method, state["method"]):
            generator.bit_generator.state = saved
        if "cuda" in state and torch.cuda.is_available():
            torch.cuda.set_rng_state_all(state["cuda"])
