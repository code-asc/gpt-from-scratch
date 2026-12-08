"""
make_token.py: tokenize dataset.txt once into train.bin and test.bin.

Run once:   python make_token.py
"""
import numpy as np
from transformers import AutoTokenizer

DATASET = "dataset.txt"
TRAIN_BIN = "train.bin"
TEST_BIN = "test.bin"
SEP = "<|endoftext|>"
TEST_EVERY = 10          # every 10th document goes to test (about 10%)


def stream_document(filepath=DATASET, sep=SEP, chunkbyte=16 * 1024 * 1024):
    """Yield one document at a time, reading 16 MB of the file at a time."""
    buffer = ''
    with open(filepath, 'r', encoding='utf-8', errors='ignore') as f:
        while True:
            chunk = f.read(chunkbyte)
            if not chunk:
                break
            buffer += chunk
            parts = buffer.split(sep)
            buffer = parts.pop()               # last piece may be cut off mid-document
            for doc in parts:
                doc = doc.strip()
                if doc:
                    yield doc
        if buffer.strip():
            yield buffer.strip()


def write_batch(tokenizer, docs, eos_id, dtype, out_f):
    """Tokenize a batch of documents, add <|endoftext|> after EACH one, append to file."""
    encoded = tokenizer(docs, add_special_tokens=False)['input_ids']
    flat = []
    for ids in encoded:
        flat.extend(ids)
        flat.append(eos_id)                    # fix: was missing for every full batch
    np.array(flat, dtype=dtype).tofile(out_f)
    return len(flat)


def out_tokens_bin(tokenizer, filepath=DATASET, train_path=TRAIN_BIN, test_path=TEST_BIN,
                   sep=SEP, batch_size=128, test_every=TEST_EVERY):
    eos_id = tokenizer.eos_token_id            # 50256 for GPT-2
    dtype = np.uint16 if len(tokenizer) <= 65535 else np.uint32
    counts = {'train': 0, 'test': 0}
    batches = {'train': [], 'test': []}

    with open(train_path, 'wb') as train_f, open(test_path, 'wb') as test_f:
        files = {'train': train_f, 'test': test_f}
        for i, doc in enumerate(stream_document(filepath, sep)):
            split = 'test' if i % test_every == 0 else 'train'
            batches[split].append(doc)
            if len(batches[split]) == batch_size:
                counts[split] += write_batch(tokenizer, batches[split], eos_id, dtype, files[split])
                batches[split].clear()
                print(f"\r{counts['train']:,} train / {counts['test']:,} test tokens so far", end='')
        for split in ('train', 'test'):        # leftovers
            if batches[split]:
                counts[split] += write_batch(tokenizer, batches[split], eos_id, dtype, files[split])

    size = np.dtype(dtype).itemsize
    for split, path in (('train', train_path), ('test', test_path)):
        print(f"\n{split}: {counts[split]:,} tokens ({counts[split] * size / 1e9:.2f} GB) -> {path}")


def file_to_bin(tokenizer, filepath, outpath, sep=SEP, batch_size=128):
    """Tokenize one already-split text file (e.g. train.txt) into one .bin file."""
    eos_id = tokenizer.eos_token_id
    dtype = np.uint16 if len(tokenizer) <= 65535 else np.uint32
    count = 0
    batch = []
    with open(outpath, 'wb') as out_f:
        for doc in stream_document(filepath, sep):
            batch.append(doc)
            if len(batch) == batch_size:
                count += write_batch(tokenizer, batch, eos_id, dtype, out_f)
                batch.clear()
                print(f"\r{count:,} tokens so far", end='')
        if batch:
            count += write_batch(tokenizer, batch, eos_id, dtype, out_f)
    print(f"\n{count:,} tokens ({count * np.dtype(dtype).itemsize / 1e9:.2f} GB) -> {outpath}")


if __name__ == '__main__':                     # fix: the function was never called
    tok = AutoTokenizer.from_pretrained("openai-community/gpt2")
    tok.model_max_length = 10**9               # silences the "longer than 1024" warning; we
                                               # are only making ids, not feeding the model yet
    out_tokens_bin(tok)