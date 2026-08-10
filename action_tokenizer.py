
import numpy as np
import json


class ActionTokenizer:
    def __init__(self, vocab_size, n_bins=128, action_dim=7):
        self.vocab_size = vocab_size
        self.n_bins = n_bins
        self.action_dim = action_dim
        self.action_token_begin_idx = vocab_size - n_bins 
        self.bin_edges = None
        self.low = None
        self.high = None

    def fit(self, actions):
        actions = np.asarray(actions, dtype=np.float64)
        self.low = np.percentile(actions, 1, axis=0)
        self.high = np.percentile(actions, 99, axis=0)
        self.bin_edges = np.stack(
            [np.linspace(self.low[d], self.high[d], self.n_bins + 1) for d in range(self.action_dim)]
        )
        return self

    def encode(self, action):
        action = np.asarray(action, dtype=np.float64)
        bin_idx = np.zeros(self.action_dim, dtype=np.int64)
        for d in range(self.action_dim):
            clipped = np.clip(action[d], self.low[d], self.high[d])
            idx = np.digitize(clipped, self.bin_edges[d, 1:-1])
            bin_idx[d] = np.clip(idx, 0, self.n_bins - 1)
        return self.action_token_begin_idx + bin_idx

    def decode(self, token_ids):
        token_ids = np.asarray(token_ids)
        bin_idx = np.clip(token_ids - self.action_token_begin_idx, 0, self.n_bins - 1)
        action = np.zeros(self.action_dim, dtype=np.float32)
        for d in range(self.action_dim):
            lo, hi = self.bin_edges[d, bin_idx[d]], self.bin_edges[d, bin_idx[d] + 1]
            action[d] = (lo + hi) / 2.0  
        return action

    def save(self, path):
        payload = {
            "vocab_size": self.vocab_size, "n_bins": self.n_bins, "action_dim": self.action_dim,
            "low": self.low.tolist(), "high": self.high.tolist(), "bin_edges": self.bin_edges.tolist(),
        }
        with open(path, "w") as f:
            json.dump(payload, f)

    @classmethod
    def load(cls, path):
        with open(path) as f:
            payload = json.load(f)
        tok = cls(payload["vocab_size"], payload["n_bins"], payload["action_dim"])
        tok.low = np.array(payload["low"])
        tok.high = np.array(payload["high"])
        tok.bin_edges = np.array(payload["bin_edges"])
        return tok
