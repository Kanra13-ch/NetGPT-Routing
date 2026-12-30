"""Small in-memory MNIST executor. Node zero holds the global model."""
from copy import deepcopy

import torch
from torch import nn
from torch.utils.data import DataLoader, random_split
from torchvision import datasets, transforms

from utils.actions import AGG, TRAIN
from utils.topology import simulate_star_topology


class MNISTModel(nn.Module):
    def __init__(self):
        super(MNISTModel, self).__init__()
        self.fc = nn.Sequential(
            nn.Flatten(), nn.Linear(28 * 28, 128), nn.ReLU(), nn.Linear(128, 10)
        )

    def forward(self, x):
        return self.fc(x)


class SimpleCNN(nn.Module):
    def __init__(self):
        super(SimpleCNN, self).__init__()
        self.conv = nn.Sequential(
            nn.Conv2d(1, 32, kernel_size=3, stride=1, padding=1),
            nn.ReLU(),
            nn.MaxPool2d(kernel_size=2),
            nn.Conv2d(32, 64, kernel_size=3, stride=1, padding=1),
            nn.ReLU(),
            nn.MaxPool2d(kernel_size=2),
        )
        self.fc = nn.Sequential(
            nn.Flatten(), nn.Linear(64 * 7 * 7, 128), nn.ReLU(), nn.Linear(128, 10)
        )

    def forward(self, x):
        x = self.conv(x)
        x = self.fc(x)
        return x


def bounded(value, low, high):
    if isinstance(value, bool) or not low <= float(value) <= high:
        raise ValueError(f"Expected a number between {low} and {high}")
    return float(value)


def integer(value, low, high):
    n = bounded(value, low, high)
    if not n.is_integer():
        raise ValueError("Expected an integer")
    return int(n)


class Session:
    def __init__(self, root="runs/mnist"):
        self.root = root
        self.model = None
        self.states = []
        self.links = None
        self.device = "cuda" if torch.cuda.is_available() else "cpu"

    def step(self, name, args):
        if name == "initialize_nodes":
            if self.model is not None:
                raise ValueError("Already initialized")
            if args["dataset_name"].upper() != "MNIST":
                raise ValueError("Only MNIST is available")
            count = integer(args["node_count"], 2, 101)
            factory = {
                "MNISTModel": MNISTModel,
                "SimpleCNN": SimpleCNN,
                "MLP": MNISTModel,
                "CNN": SimpleCNN,
            }[args["model_class"]]
            transform = transforms.Compose(
                [transforms.ToTensor(), transforms.Normalize((0.5,), (0.5,))]
            )
            train, self.test = [
                datasets.MNIST(self.root, train=t, download=True, transform=transform)
                for t in (True, False)
            ]
            clients = count - 1
            size, extra = divmod(len(train), clients)
            self.parts = random_split(
                train,
                [size + (i < extra) for i in range(clients)],
                generator=torch.Generator().manual_seed(42),
            )
            self.model = factory().to(self.device)
            return {"clients": clients}
        if self.model is None:
            raise ValueError("Initialize nodes first")
        if name == "simulate_topology":
            count = len(self.parts) + 1
            if int(args["node_count"]) != count:
                raise ValueError("Node count changed")

            def vector(key, minimum):
                x = args[key]
                if not isinstance(x, list):
                    x = [x] * (count - 1)
                if len(x) != count - 1:
                    raise ValueError("Expected one value per client")
                return [bounded(n, minimum, 1e7) for n in x]

            self.links = simulate_star_topology(
                count, vector("bandwidth_limits", 0.001), vector("latencies", 0)
            )
            return self.links["summary"]
        if "secure_agg" in name:
            raise ValueError("Secure aggregation needs a separate backend")
        if name in TRAIN:
            if self.states:
                raise ValueError("Aggregate the pending updates first")
            mu = bounded(args["mu"], 0, 10) if name.endswith("fedprox") else 0
            self.states = [self.train(part, mu, args) for part in self.parts]
            return {"updates": len(self.states)}
        if name in AGG and self.states:
            self.model.load_state_dict(self.aggregate(name, args))
            self.states = []
            self.model.eval()
            correct = 0
            with torch.inference_mode():
                for x, y in DataLoader(self.test, batch_size=256):
                    correct += int(
                        (self.model(x.to(self.device)).argmax(1).cpu() == y).sum()
                    )
            return {"test_accuracy": correct / len(self.test)}
        raise ValueError(f"Unexpected step {name}")

    def train(self, part, mu, args):
        local = deepcopy(self.model).train()
        optimizer = torch.optim.SGD(
            local.parameters(), lr=bounded(args["learning_rate"], 1e-9, 1)
        )
        loader = DataLoader(
            part, batch_size=integer(args["batch_size"], 1, 1024), shuffle=True
        )
        for _ in range(integer(args["epochs"], 1, 20)):
            for x, y in loader:
                optimizer.zero_grad()
                loss = nn.functional.cross_entropy(
                    local(x.to(self.device)), y.to(self.device)
                )
                if mu:
                    loss = loss + mu / 2 * sum(
                        (w - ref.detach()).square().sum()
                        for w, ref in zip(local.parameters(), self.model.parameters())
                    )
                loss.backward()
                optimizer.step()
        return local.cpu().state_dict()

    def aggregate(self, name, args):
        n = len(self.states)
        weights = torch.tensor([len(p) for p in self.parts], dtype=torch.float32)
        if name.endswith("krum"):
            # Multi-Krum with one assumed Byzantine client. Exclude self-distances.
            keep = integer(args["num_selected"], 1, n - 3)
            if n < 5:
                raise ValueError("Krum requires at least five clients")
            vectors = torch.stack(
                [torch.cat([x.flatten() for x in s.values()]) for s in self.states]
            )
            distances = torch.cdist(vectors, vectors).square()
            distances.fill_diagonal_(float("inf"))
            costs = distances.topk(n - 3, largest=False).values.sum(1)
            weights.zero_()
            weights[costs.topk(keep, largest=False).indices] = 1
        elif isinstance(args.get("weights"), list):
            weights = torch.tensor(args["weights"], dtype=torch.float32)
            if (
                weights.shape != (n,)
                or not weights.isfinite().all()
                or weights.min() < 0
                or weights.sum() <= 0
            ):
                raise ValueError("Invalid aggregation weights")
        weights /= weights.sum()
        result = {}
        for key in self.states[0]:
            values = torch.stack([s[key] for s in self.states])
            result[key] = (
                values.median(0).values
                if name.endswith("median")
                else torch.einsum("i,i...->...", weights, values)
            )
        return result
