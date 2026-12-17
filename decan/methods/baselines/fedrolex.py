from decan.methods.base import UniformWidthMethod


class FedRolex(UniformWidthMethod):
    key = "fedrolex"

    def rolling_specs(self, sim, i):
        specs = []
        for layer, total in enumerate(sim.arch.channels):
            count = sim.arch.num_channels(self.widths[i], layer)
            if count == total:
                specs.append(total)
            else:
                offset = (sim.round - 1) % total
                specs.append(tuple(sorted((offset + j) % total for j in range(count))))
        return tuple(specs)

    def training_plan(self, sim, i, modalities):
        return dict.fromkeys(modalities, self.rolling_specs(sim, i))

    def deployment_plan(self, sim, i, observed):
        return dict.fromkeys(observed, self.rolling_specs(sim, i))
