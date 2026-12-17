from decan.methods.base import LightweightMethod


class FedBN(LightweightMethod):
    key = "fedbn"

    def is_local_param(self, name):
        return name.startswith("encoder.") and ".norm" in name
