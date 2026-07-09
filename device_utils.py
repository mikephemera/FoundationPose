import contextlib
import os
from typing import Any

import torch


def _musa_available() -> bool:
  try:
    import torch_musa  # noqa: F401
  except Exception:
    return False
  try:
    return bool(torch.musa.is_available())
  except Exception:
    return False


def normalize_device(device: Any = None) -> torch.device:
  if device is None:
    device = os.environ.get("FOUNDATIONPOSE_DEVICE")
  if device is None:
    if _musa_available():
      return torch.device("musa")
    if torch.cuda.is_available():
      return torch.device("cuda")
    return torch.device("cpu")

  dev = torch.device(device)
  if dev.type == "cuda" and not torch.cuda.is_available() and _musa_available():
    return torch.device("musa", dev.index)
  return dev


def device_type(device: Any = None) -> str:
  return normalize_device(device).type


def to_device(value: Any, device: Any = None) -> Any:
  dev = normalize_device(device)
  if torch.is_tensor(value):
    return value.to(dev)
  if isinstance(value, torch.nn.Module):
    return value.to(dev)
  return value


def empty_cache(device: Any = None) -> None:
  dev = normalize_device(device)
  if dev.type == "musa" and hasattr(torch, "musa"):
    torch.musa.empty_cache()
  elif dev.type == "cuda":
    torch.cuda.empty_cache()


def synchronize(device: Any = None) -> None:
  dev = normalize_device(device)
  if dev.type == "musa" and hasattr(torch, "musa"):
    torch.musa.synchronize(dev)
  elif dev.type == "cuda":
    torch.cuda.synchronize(dev)


def manual_seed_all(seed: int, device: Any = None) -> None:
  dev = normalize_device(device)
  if dev.type == "musa" and hasattr(torch, "musa"):
    torch.musa.manual_seed_all(seed)
  elif dev.type == "cuda":
    torch.cuda.manual_seed_all(seed)


def autocast(enabled: bool = True, device: Any = None):
  dev = normalize_device(device)
  if not enabled:
    return contextlib.nullcontext()
  if dev.type == "musa" and hasattr(torch, "musa") and hasattr(torch.musa, "amp"):
    return torch.musa.amp.autocast(enabled=True)
  if dev.type == "musa" and hasattr(torch, "amp"):
    return torch.amp.autocast("musa", enabled=True)
  if dev.type == "cuda":
    return torch.cuda.amp.autocast(enabled=True)
  return contextlib.nullcontext()
