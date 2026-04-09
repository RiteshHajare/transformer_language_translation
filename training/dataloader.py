# training/dataloader.py
#
# Uses threading instead of multiprocessing — works on Windows without
# the if __name__ == '__main__' restriction.
# NumPy releases the GIL during array operations, so threads genuinely
# run in parallel on separate CPU cores for the padding/mask work.

import numpy as np
import threading
from queue import Queue

SOS_token = 2
EOS_token = 3
PAD_token = 0


def _build_batch(batch, input_lang, output_lang, max_seq_len):
    """
    Pure CPU function: tokenise + pad one list of pairs → numpy arrays.
    Runs inside a worker thread — no GPU objects here.
    """
    max_len_src = min(
        max(len(p[0].split()) for p in batch),
        max_seq_len
    )
    max_len_tgt = min(
        max(len(p[1].split()) for p in batch) + 2,   # SOS + EOS
        max_seq_len
    )

    src_batch, tgt_batch = [], []
    src_masks, tgt_masks = [], []

    unk_src = input_lang.word2index.get('UNK', 1)
    unk_tgt = output_lang.word2index.get('UNK', 1)

    for p in batch:
        src_ids = [input_lang.word2index.get(w, unk_src)
                   for w in p[0].split()][:max_len_src]
        tgt_ids = ([SOS_token]
                   + [output_lang.word2index.get(w, unk_tgt)
                      for w in p[1].split()]
                   + [EOS_token])[:max_len_tgt]

        src_pad = src_ids + [PAD_token] * (max_len_src - len(src_ids))
        tgt_pad = tgt_ids + [PAD_token] * (max_len_tgt - len(tgt_ids))

        src_batch.append(src_pad)
        tgt_batch.append(tgt_pad)
        src_masks.append([1]*len(src_ids) + [0]*(max_len_src - len(src_ids)))
        tgt_masks.append([1]*len(tgt_ids) + [0]*(max_len_tgt - len(tgt_ids)))

    src_batch = np.array(src_batch, dtype=np.int32)
    tgt_batch = np.array(tgt_batch, dtype=np.int32)
    src_masks = np.array(src_masks, dtype=np.float32)

    B          = src_batch.shape[0]
    src_mask   = (src_masks == 0)[:, np.newaxis, np.newaxis, :]  # (B,1,1,S)

    dec_input  = tgt_batch[:, :-1]   # (B, T-1)
    labels     = tgt_batch[:, 1:]    # (B, T-1)

    T          = dec_input.shape[1]
    tgt_pad_m  = (dec_input == PAD_token)[:, np.newaxis, np.newaxis, :]
    causal     = np.triu(np.ones((T, T), dtype=bool), k=1)[np.newaxis, np.newaxis]
    causal     = np.broadcast_to(causal, (B, 1, T, T)).copy()
    tgt_mask   = tgt_pad_m | causal  # (B, 1, T, T)

    return {
        'src':       src_batch,
        'dec_input': dec_input,
        'labels':    labels,
        'src_mask':  src_mask,
        'tgt_mask':  tgt_mask,
    }


def _worker(pairs_queue: Queue, out_queue: Queue,
            input_lang, output_lang, max_seq_len):
    """
    Worker thread: pull batch list → build numpy arrays → push to out_queue.
    Sentinel None → exit cleanly.
    """
    while True:
        batch = pairs_queue.get()
        if batch is None:
            break
        result = _build_batch(batch, input_lang, output_lang, max_seq_len)
        out_queue.put(result)


class DataLoader:
    """
    Parallel CPU data loader using threads (Windows-safe).

    Usage:
        loader = DataLoader(pairs, input_lang, output_lang, cfg,
                            num_workers=4, prefetch=8)
        for epoch in range(epochs):
            loader.shuffle()
            for batch in loader:
                # keys: src, dec_input, labels, src_mask, tgt_mask
                ...
        loader.shutdown()
    """

    def __init__(self, pairs, input_lang, output_lang, cfg,
                 num_workers=4, prefetch=8):
        self.pairs       = list(pairs)
        self.input_lang  = input_lang
        self.output_lang = output_lang
        self.batch_size  = cfg.batch_size
        self.max_seq_len = cfg.max_seq_len
        self.num_workers = num_workers
        self.prefetch    = prefetch

        # thread-safe queues (no size limit issues on Windows)
        self._pairs_q  = Queue(maxsize=prefetch * 2)
        self._result_q = Queue(maxsize=prefetch)

        # start daemon threads — they die automatically when main exits
        self._workers = []
        for _ in range(num_workers):
            t = threading.Thread(
                target=_worker,
                args=(self._pairs_q, self._result_q,
                      input_lang, output_lang, cfg.max_seq_len),
                daemon=True,   # no join needed on crash/exit
            )
            t.start()
            self._workers.append(t)

    def shuffle(self):
        idx        = np.random.permutation(len(self.pairs))
        self.pairs = [self.pairs[i] for i in idx]

    def __iter__(self):
        pairs     = self.pairs
        bs        = self.batch_size
        n_batches = (len(pairs) + bs - 1) // bs

        sent = 0
        got  = 0

        # pre-fill pipeline
        while sent < min(self.prefetch, n_batches):
            lo = sent * bs
            self._pairs_q.put(pairs[lo: lo + bs])
            sent += 1

        while got < n_batches:
            batch = self._result_q.get()
            yield batch
            got += 1
            if sent < n_batches:
                lo = sent * bs
                self._pairs_q.put(pairs[lo: lo + bs])
                sent += 1

    def __len__(self):
        return (len(self.pairs) + self.batch_size - 1) // self.batch_size

    def shutdown(self):
        """Send poison pills to stop worker threads cleanly."""
        for _ in self._workers:
            self._pairs_q.put(None)
        for t in self._workers:
            t.join(timeout=3)