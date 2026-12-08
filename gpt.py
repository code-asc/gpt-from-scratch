import numpy as np
import torch
import torch.nn as nn
from torch.nn import functional as F

# hyperparameters
batch_size = 16      # smaller than before: the model is much bigger now
block_size = 256     # maximum context length (tokens, not characters)
max_iters = 5000
eval_interval = 500
learning_rate = 3e-4
device = 'mps' if torch.backends.mps.is_available() else 'cpu'
eval_iters = 100
n_embd = 768
n_head = 8           # 768 / 8 = head size 96
n_layer = 6
dropout = 0.2
# ------------

torch.manual_seed(1337)

# GPT-2 tokenizer, the same one maketoken.py uses
from transformers import AutoTokenizer
tokenizer = AutoTokenizer.from_pretrained("openai-community/gpt2")
vocab_size = len(tokenizer)       # 50257
decode = tokenizer.decode

# train.bin / val.bin: made from datasets/ the first time, then reused on every later run
import os
from loader import make_memmap_stream
from maketoken import out_tokens_bin

for split in ('train', 'val'):
    if not os.path.isfile(f'{split}.bin'):
        print(f'Creating {split}.bin ...')
        out_tokens_bin(tokenizer=tokenizer, filepath=f'datasets/{split}.txt', outpath=f'{split}.bin')

n_train = len(np.memmap('train.bin', dtype=np.uint16, mode='r'))
streams = {
    'train': make_memmap_stream('train.bin', batch_size, block_size, device=device),
    'val':   make_memmap_stream('val.bin', batch_size, block_size, device=device),
}


def get_batch(split):
    return next(streams[split])


@torch.no_grad()
def estimate_loss():
    out = {}
    model.eval()
    for split in ['train', 'val']:
        losses = torch.zeros(eval_iters)
        for k in range(eval_iters):
            X, Y = get_batch(split)
            logits, loss = model(X, Y)
            losses[k] = loss.item()
        out[split] = losses.mean()
    model.train()
    return out


class Head(nn.Module):
    """ one head of self-attention """

    def __init__(self, head_size):
        super().__init__()
        self.key = nn.Linear(n_embd, head_size, bias=False)
        self.query = nn.Linear(n_embd, head_size, bias=False)
        self.value = nn.Linear(n_embd, head_size, bias=False)
        self.register_buffer('tril', torch.tril(torch.ones(block_size, block_size)))
        self.dropout = nn.Dropout(dropout)

    def forward(self, x):
        B, T, C = x.shape
        k = self.key(x)    # (B, T, hs)
        q = self.query(x)  # (B, T, hs)
        v = self.value(x)  # (B, T, hs)
        wei = q @ k.transpose(-2, -1) * k.shape[-1] ** -0.5               # (B, T, T), divide by sqrt(hs)
        wei = wei.masked_fill(self.tril[:T, :T] == 0, float('-inf'))     # hide future tokens
        wei = F.softmax(wei, dim=-1)                                      # scores -> weights, -inf -> 0
        wei = self.dropout(wei)
        out = wei @ v                                                     # (B, T, hs)
        return out


class MultiHeadAttention(nn.Module):
    """ several heads in parallel, joined and projected back """

    def __init__(self, num_heads, head_size):
        super().__init__()
        self.heads = nn.ModuleList([Head(head_size) for _ in range(num_heads)])
        self.proj = nn.Linear(head_size * num_heads, n_embd)
        self.dropout = nn.Dropout(dropout)

    def forward(self, x):
        out = torch.cat([h(x) for h in self.heads], dim=-1)  # (B, T, n_embd)
        return self.dropout(self.proj(out))


class FeedForward(nn.Module):
    """ per-token computation: widen, ReLU, shrink back """

    def __init__(self, n_embd):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(n_embd, 4 * n_embd),
            nn.ReLU(),
            nn.Linear(4 * n_embd, n_embd),
            nn.Dropout(dropout),
        )

    def forward(self, x):
        return self.net(x)


class Block(nn.Module):
    """ communication (attention) then computation (feed-forward), pre-norm + residual """

    def __init__(self, n_embd, n_head):
        super().__init__()
        head_size = n_embd // n_head
        self.sa = MultiHeadAttention(n_head, head_size)
        self.ffwd = FeedForward(n_embd)
        self.ln1 = nn.LayerNorm(n_embd)
        self.ln2 = nn.LayerNorm(n_embd)

    def forward(self, x):
        x = x + self.sa(self.ln1(x))
        x = x + self.ffwd(self.ln2(x))
        return x


class GPTLanguageModel(nn.Module):

    def __init__(self):
        super().__init__()
        self.token_embedding_table = nn.Embedding(vocab_size, n_embd)
        self.position_embedding_table = nn.Embedding(block_size, n_embd)
        self.blocks = nn.Sequential(*[Block(n_embd, n_head=n_head) for _ in range(n_layer)])
        self.ln_f = nn.LayerNorm(n_embd)
        self.lm_head = nn.Linear(n_embd, vocab_size, bias=False)

        # weight tying (as in GPT-2): input embedding and output layer share one table,
        # saving vocab_size * n_embd = ~38.6M parameters
        self.lm_head.weight = self.token_embedding_table.weight

        self.apply(self._init_weights)

    def _init_weights(self, module):
        if isinstance(module, nn.Linear):
            torch.nn.init.normal_(module.weight, mean=0.0, std=0.02)
            if module.bias is not None:
                torch.nn.init.zeros_(module.bias)
        elif isinstance(module, nn.Embedding):
            torch.nn.init.normal_(module.weight, mean=0.0, std=0.02)

    def forward(self, idx, targets=None):
        B, T = idx.shape
        tok_emb = self.token_embedding_table(idx)                                 # (B, T, C)
        pos_emb = self.position_embedding_table(torch.arange(T, device=idx.device))  # (T, C)
        x = tok_emb + pos_emb
        x = self.blocks(x)
        x = self.ln_f(x)
        logits = self.lm_head(x)                                                  # (B, T, vocab_size)

        if targets is None:
            loss = None
        else:
            B, T, C = logits.shape
            logits = logits.view(B * T, C)
            targets = targets.view(B * T)
            loss = F.cross_entropy(logits, targets)
        return logits, loss

    @torch.no_grad()
    def generate(self, idx, max_new_tokens):
        for _ in range(max_new_tokens):
            idx_cond = idx[:, -block_size:]          # crop to the context window
            logits, _ = self(idx_cond)
            logits = logits[:, -1, :]                # last position only: (B, vocab_size)
            probs = F.softmax(logits, dim=-1)
            idx_next = torch.multinomial(probs, num_samples=1)
            idx = torch.cat((idx, idx_next), dim=1)
        return idx


if __name__ == '__main__':
    model = GPTLanguageModel().to(device)
    print(sum(p.numel() for p in model.parameters()) / 1e6, 'M parameters')
    print(f'{n_train:,} tokens in train.bin, training on {device}')

    optimizer = torch.optim.AdamW(model.parameters(), lr=learning_rate)

    for iter in range(max_iters):
        if iter % eval_interval == 0 or iter == max_iters - 1:
            losses = estimate_loss()
            print(f"step {iter}: train loss {losses['train']:.4f}, val loss {losses['val']:.4f}")

        xb, yb = get_batch('train')
        logits, loss = model(xb, yb)
        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        optimizer.step()

    torch.save(model.state_dict(), 'gpt.pt')   # so you don't have to retrain to generate again

    # start from <|endoftext|>, i.e. "a new document begins"
    context = torch.tensor([[tokenizer.eos_token_id]], dtype=torch.long, device=device)
    print(decode(model.generate(context, max_new_tokens=300)[0].tolist()))
