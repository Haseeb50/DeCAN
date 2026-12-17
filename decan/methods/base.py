from decan.utils.cost import largest_uniform_width, plan_flops


class Method:
    key = None
    norm = "batch"
    trains = True
    enforces_budget = True
    saves_models = False

    def __init__(self, config):
        self.config = config

    def setup(self, sim):
        pass

    def init_node(self, sim, i):
        pass

    def training_plan(self, sim, i, modalities):
        raise NotImplementedError

    def deployment_plan(self, sim, i, observed):
        raise NotImplementedError

    def after_local_training(self, sim):
        return {}

    def normalization_stats(self, sim, i, modality, specs):
        return None

    def weight_mask(self, i):
        return None

    def masked_head_params(self):
        return ()

    def is_local_param(self, name):
        return False

    def plan_cost(self, sim, i, plan):
        return plan_flops(sim.arch, plan)

    def state_dict(self):
        return {}

    def load_state_dict(self, state, device):
        pass


class UniformWidthMethod(Method):
    def setup(self, sim):
        self.widths = node_widths(sim)

    def training_plan(self, sim, i, modalities):
        return sim.arch.uniform_plan(modalities, self.widths[i])

    def deployment_plan(self, sim, i, observed):
        return sim.arch.uniform_plan(observed, self.widths[i])


class LightweightMethod(UniformWidthMethod):
    def setup(self, sim):
        self.widths = lightweight_widths(sim)


def node_widths(sim):
    return [largest_uniform_width(sim.arch, node.modalities, node.budget) for node in sim.nodes]


def lightweight_widths(sim):
    width = largest_uniform_width(sim.arch, sim.arch.modalities, min(sim.config["budgets"]["tiers"]))
    return [width] * sim.num_nodes


def sample_ordered_width(sim, i, max_width):
    widths = [width for width in sim.arch.ladder if width <= max_width + 1e-12]
    return widths[int(sim.generators.method[i].integers(len(widths)))]

