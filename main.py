import os

import torch
from transformers import AutoTokenizer

from loader import create_train_eval_loaders
from maketoken import file_to_bin
from model import GPTConfig, GPTLanguageModel

tokenizer = AutoTokenizer.from_pretrained('openai-community/gpt2')
tokenizer.model_max_length = 10**9   # we only make ids here; silences the "longer than 1024" warning

# training settings
batch_size = 16      # how many independent sequences will we process in parallel?
block_size = 256     # context length. 1024 with batch 32 needs tens of GB for the (B, T, T)
                     # attention grids, more than a Mac has; raise these slowly
max_iters = 5000
eval_interval = 500
eval_iters = 100
learning_rate = 3e-4
device = "cuda" if torch.cuda.is_available() else ("mps" if torch.backends.mps.is_available() else "cpu")

# model settings
cfg = GPTConfig(
    vocab_size=len(tokenizer),   # 50257
    block_size=block_size,
    n_embd=768,
    n_head=8,                    # 768 / 8 = head size 96
    n_layer=6,
    dropout=0.2,
)


@torch.no_grad()
def estimate_loss(model, streams):
    out = {}
    model.eval()
    for split, stream in streams.items():
        losses = torch.zeros(eval_iters)
        for k in range(eval_iters):
            X, Y = next(stream)
            _, loss = model(X, Y)
            losses[k] = loss.item()
        out[split] = losses.mean()
    model.train()
    return out


if __name__ == '__main__':
    # 1. tokenize once; skipped on later runs because the .bin files already exist
    if not os.path.isfile('train.bin'):
        print('Creating train.bin file....')
        file_to_bin(tokenizer, 'datasets/train.txt', 'train.bin')
    if not os.path.isfile('val.bin'):
        print('Creating val.bin file....')
        file_to_bin(tokenizer, 'datasets/val.txt', 'val.bin')

    # 2. data
    train_stream, val_stream = create_train_eval_loaders(
        'train.bin', 'val.bin', batch_size, block_size, device=device)

    # 3. model
    model = GPTLanguageModel(cfg).to(device)
    print(sum(p.numel() for p in model.parameters()) / 1e6, 'M parameters, on', device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=learning_rate)

    # 4. train
    for iter in range(max_iters):
        if iter % eval_interval == 0 or iter == max_iters - 1:
            losses = estimate_loss(model, {'train': train_stream, 'val': val_stream})
            print(f"step {iter}: train loss {losses['train']:.4f}, val loss {losses['val']:.4f}")

        xb, yb = next(train_stream)
        _, loss = model(xb, yb)
        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        optimizer.step()

    torch.save(model.state_dict(), 'gpt.pt')

    # 5. sample, starting from <|endoftext|> ("a new document begins")
    context = torch.tensor([[tokenizer.eos_token_id]], dtype=torch.long, device=device)
    print(tokenizer.decode(model.generate(context, max_new_tokens=300)[0].tolist()))