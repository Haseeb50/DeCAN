from decan.methods.base import UniformWidthMethod


class Dense(UniformWidthMethod):
    key = "dense"
    enforces_budget = False
    saves_models = True

    def setup(self, sim):
        self.widths = [1.0] * sim.num_nodes
