import numpy as np
import torch


def make_memmap_stream(
    bin_path: str,
    batch_size: int,
    block_size: int,
    dtype=np.uint16,
    device="cpu",
    start_token: int = 0,
    end_token: int | None = None,   # new: stop here, so train and val don't overlap
    loop: bool = True,              # new: start over at the end instead of stopping
):
    """Yield (x, y) batches of shape (B, T) by reading the token file in order."""
    B, T = batch_size, block_size
    tokens = np.memmap(bin_path, dtype=dtype, mode="r")
    end = len(tokens) if end_token is None else min(end_token, len(tokens))
    step = B * T
    if end - start_token < step + 1:
        raise ValueError(f"range {start_token}:{end} is too small for one batch of {step + 1} tokens")

    while True:
        pos = start_token
        while pos + step + 1 <= end:
            # one contiguous slice of B*T + 1 tokens -> (B, T) inputs and targets
            raw = np.asarray(tokens[pos : pos + step + 1], dtype=np.int64)  # already a copy
            pos += step
            x = torch.from_numpy(raw[:-1].reshape(B, T)).to(device)
            y = torch.from_numpy(raw[1:].reshape(B, T)).to(device)
            yield x, y
        if not loop:
            return


def create_train_eval_loaders(train_bin: str, val_bin: str, batch_size: int, block_size: int,
                              device="cpu", dtype=np.uint16):
    """Return endless (x, y) batch streams for the train and validation .bin files."""
    train_stream = make_memmap_stream(train_bin, batch_size, block_size, dtype=dtype, device=device)
    val_stream = make_memmap_stream(val_bin, batch_size, block_size, dtype=dtype, device=device)
    return train_stream, val_stream
