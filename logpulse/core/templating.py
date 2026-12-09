"""Template mining with Drain3, on the TRAINING period only.

Messages are masked first (core.ingest.mask_message), so Drain3 only sees unique masked keys (fast, deterministic:
keys are fed in descending frequency, ties by text). Every key from every period is then matched against the
mined clusters; keys that match nothing get UNSEEN, which the drift check and the features use.
"""

from __future__ import annotations

import pickle

from drain3 import TemplateMiner
from drain3.template_miner_config import TemplateMinerConfig

UNSEEN = "__unseen__"


def _miner(sim_th=0.4, depth=4):
    cfg = TemplateMinerConfig()
    cfg.drain_sim_th = sim_th
    cfg.drain_depth = depth
    cfg.masking_instructions = []
    cfg.parametrize_numeric_tokens = False
    cfg.profiling_enabled = False
    return TemplateMiner(persistence_handler=None, config=cfg)


class Templater:
    def __init__(self, sim_th=0.4, depth=4):
        self.miner = _miner(sim_th, depth)
        self.key_to_tid = {}

    @staticmethod
    def tid(cluster_id: int) -> str:
        return f"T{cluster_id:04d}"

    def fit(self, train_key_counts: dict):
        for key in sorted(train_key_counts, key=lambda k: (-train_key_counts[k], k)):
            r = self.miner.add_log_message(key)
            self.key_to_tid[key] = self.tid(r["cluster_id"])
        # after all merges, re-resolve every train key to its final cluster
        for key in list(self.key_to_tid):
            c = self.miner.match(key, full_search_strategy="fallback")
            if c is not None:
                self.key_to_tid[key] = self.tid(c.cluster_id)
        return self

    def assign(self, key: str) -> str:
        t = self.key_to_tid.get(key)
        if t is not None:
            return t
        c = self.miner.match(key, full_search_strategy="fallback")
        return self.tid(c.cluster_id) if c is not None else UNSEEN

    def templates(self) -> list[dict]:
        return sorted(
            (
                {
                    "template_id": self.tid(c.cluster_id),
                    "text": c.get_template(),
                    "description": "",
                    "train_cluster_size": int(c.size),
                }
                for c in self.miner.drain.clusters
            ),
            key=lambda r: r["template_id"],
        )

    def save(self, path):
        with open(path, "wb") as f:
            pickle.dump({"miner": self.miner, "key_to_tid": self.key_to_tid}, f)

    @classmethod
    def load(cls, path):
        with open(path, "rb") as f:
            d = pickle.load(f)
        t = cls.__new__(cls)
        t.miner, t.key_to_tid = d["miner"], d["key_to_tid"]
        return t
