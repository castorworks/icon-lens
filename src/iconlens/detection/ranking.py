"""Optional candidate retrieval and close-match policy for unified ONNX bundles."""

import numpy as np


class Ranking:
    def __init__(self, config, names):
        self.names = names
        if type(config["candidates"]) is not int:
            raise ValueError("Candidate count must be an integer")
        self.limit = min(config["candidates"], len(names))
        self.floor = config["min_match"]
        self.rescue = config["strong_match"]
        self.margin = config["margin"]
        if self.limit < 5 or not (
            0 <= self.floor <= self.rescue <= 1 and 0 <= self.margin <= 0.01
        ):
            raise ValueError("Invalid ranking settings")
        ids = {name: i for i, name in enumerate(names)}
        self.parents = {
            ids[a]: ids[b]
            for a, b in config["variants"].items()
            if a in ids and b in ids
        }

    def candidates(self, shapes):
        return np.argpartition(-shapes, self.limit - 1, axis=1)[:, : self.limit]

    def accept(self, shape, score, minimum):
        # Allow minor crop variation only with strong descriptor evidence.
        return score >= self.floor and (
            shape >= minimum or (shape >= minimum - 0.02 and score >= self.rescue)
        )

    def rerank(self, scores, shape, item):
        first = int(scores.argmax())
        parent = self.parents.get(first)
        # Size variants can be ambiguous after normalizing a glyph to 32px.
        if parent is not None and scores[first] - scores[parent] <= self.margin:
            choice = parent
            reason = "semantic"
        else:
            choice = int(shape.argmax())
            # Shape alone must not override a more specific unrelated concept.
            if not self.names[first].startswith(self.names[choice] + "-"):
                return
            reason = "shape"
        if choice != first and scores[first] - scores[choice] <= self.margin:
            item["raw_name"] = str(self.names[first])
            item["reranked_by"] = reason
            item["raw_margin"] = round(float(scores[first] - scores[choice]), 6)
            item["raw_scores"] = [round(float(scores[k]), 6) for k in (first, choice)]
            scores[choice] += self.margin
