import torch

from decan.methods.base import UniformWidthMethod


class FIARSE(UniformWidthMethod):
    key = "fiarse"

    def setup(self, sim):
        super().setup(sim)
        self.cache = [{"round": None, "specs": {}} for _ in range(sim.num_nodes)]

    def important_specs(self, sim, i, modality):
        specs = []
        for layer, total in enumerate(sim.arch.channels):
            count = sim.arch.num_channels(self.widths[i], layer)
            if count == total:
                specs.append(total)
                continue
            norms = sim.params[f"encoder.{modality}.conv{layer}.weight"][i].flatten(1).norm(dim=1)
            indices = torch.topk(norms, count).indices.sort().values
            specs.append(tuple(int(index) for index in indices.cpu()))
        return tuple(specs)

    def training_plan(self, sim, i, modalities):
        if self.cache[i]["round"] != sim.round:
            self.cache[i] = {"round": sim.round, "specs": {}}
        specs = self.cache[i]["specs"]
        for modality in modalities:
            if modality not in specs:
                specs[modality] = self.important_specs(sim, i, modality)
        return {modality: specs[modality] for modality in modalities}

    def deployment_plan(self, sim, i, observed):
        return {modality: self.important_specs(sim, i, modality) for modality in observed}
