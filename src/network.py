import numpy as np
import polars as pl
import torch
from torch import nn

torch.set_num_threads(5)


class Slate:
    def __init__(self, name, part):
        frame = pl.read_parquet(name + "_meta.parquet")
        inputs = np.load(name + ".npy", mmap_mode="r")
        rows = part(frame["day"].to_numpy())
        self.inputs = torch.from_numpy(inputs[rows])
        frame = frame.filter(rows)
        self.category = torch.tensor(frame["category"].to_numpy().astype("int64"))
        self.targets = (
            torch.tensor(frame["target"].to_numpy(), dtype=torch.float32)
            if name == "train"
            else torch.zeros(len(frame))
        )
        self.lengths = (
            frame["search_id"].rle().struct.field("len").to_numpy().astype(int)
        )
        self.starts = np.r_[0, np.cumsum(self.lengths)[:-1]]
        self.order = np.argsort(self.lengths)

    def batches(self, shuffle):
        batches = [self.order[i : i + 192] for i in range(0, len(self.order), 192)]
        if shuffle:
            np.random.shuffle(batches)
        for group in batches:
            lengths = self.lengths[group, None]
            offset = np.arange(lengths.max())
            valid = torch.from_numpy(offset < lengths)
            indices = torch.from_numpy(
                self.starts[group, None] + np.minimum(offset, lengths - 1)
            )
            yield indices, valid


class RankNet(nn.Module):
    def __init__(self, n):
        super().__init__()
        self.category_embedding = nn.Embedding(512, 8)
        self.encode = nn.Sequential(
            nn.Linear(n + 8, 80),
            nn.SiLU(),
            nn.Dropout(0.18),
            nn.Linear(80, 48),
            nn.SiLU(),
        )
        self.score = nn.Sequential(
            nn.Linear(144, 48), nn.SiLU(), nn.Dropout(0.2), nn.Linear(48, 1)
        )

    def forward(self, inputs, category, valid):
        hidden = self.encode(
            torch.cat([inputs, self.category_embedding(category)], dim=-1)
        )
        mask = valid.unsqueeze(-1)
        mean_hidden = (hidden * mask).sum(1, keepdim=True) / mask.sum(1, keepdim=True)
        max_hidden = hidden.masked_fill(~mask, -1e5).amax(1, keepdim=True)
        comparisons = torch.cat(
            [hidden, hidden - mean_hidden, hidden - max_hidden], dim=-1
        )
        return self.score(comparisons).squeeze(-1).masked_fill(~valid, -1e5)


def fit(train, test, seed, epochs, prefix):
    torch.manual_seed(seed)
    np.random.seed(seed)
    model = RankNet(train.inputs.shape[1])
    opt = torch.optim.AdamW(model.parameters(), lr=0.0025, weight_decay=0.025)
    for epoch in range(1, epochs + 1):
        model.train()
        for indices, valid in train.batches(True):
            targets = train.targets[indices] * valid
            discount = torch.arange(targets.size(1)) + 2
            ideal = (
                targets.sort(dim=1, descending=True).values
                * (discount <= 11)
                / discount.log2()
            ).sum(1)
            logits = model(train.inputs[indices], train.category[indices], valid)
            loss = -((logits.log_softmax(1) * targets).sum(1) / ideal).mean()
            opt.zero_grad()
            loss.backward()
            opt.step()
        model.eval()
        with torch.no_grad():
            scores = torch.zeros(len(test.targets))
            for indices, valid in test.batches(False):
                logits = model(test.inputs[indices], test.category[indices], valid)
                scores[indices[valid]] = logits[valid]
            np.save(f"{prefix}_{seed}_{epoch}", scores.numpy())
        print(seed, epoch, flush=True)


if __name__ == "__main__":
    train = Slate("train", lambda day: day < 5)
    test = Slate("test", lambda day: day >= 8)
    for seed in [42, 73]:
        fit(train, test, seed, 9, "test")
