import torch


def default_device():
    return "cuda" if torch.cuda.is_available() else "cpu"


def configure_backend(deterministic):
    torch.backends.cudnn.benchmark = not deterministic
    torch.backends.cudnn.deterministic = deterministic
