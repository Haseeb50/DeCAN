from decan.methods.base import UniformWidthMethod, sample_ordered_width


class FjORD(UniformWidthMethod):
    key = "fjord"

    def training_plan(self, sim, i, modalities):
        return sim.arch.uniform_plan(modalities, sample_ordered_width(sim, i, self.widths[i]))
