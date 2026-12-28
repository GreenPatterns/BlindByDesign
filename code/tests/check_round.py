"""One federated round: the fast trainer against the project's trainer, in single or double precision.

python tests/check_round.py <dataset> double|single <clients, comma separated> [users to delete, comma separated]
"""
import sys
import time
from copy import copy
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import fasttrain as ft  # noqa: E402
from world import World, client_snapshots_of  # noqa: E402

import run_corrected  # noqa: E402
from fedlab.aggregator import Aggregators  # noqa: E402
from fedlab.partitioned_edges import PartitionedTrustGraph  # noqa: E402
from fedlab.serialization import SerializationTool  # noqa: E402
from trustmodel.basic_client import SGDSerialClientTrainer  # noqa: E402
from trustmodel.basic_server import SyncServerHandler  # noqa: E402
from trustmodel.local_model import LocalTrustModel  # noqa: E402

torch.set_num_threads(1)
double, clients = sys.argv[2] == "double", [int(c) for c in sys.argv[3].split(",")]
gone = [int(u) for u in sys.argv[4].split(",")] if len(sys.argv) > 4 else []
world, seed = World(sys.argv[1]), 100_123
args = copy(world.args)
args.seed = seed
graph = PartitionedTrustGraph(args=args, wrkr=args.total_client)
for u in gone:
    graph = run_corrected.remove_node(graph, u)
model = LocalTrustModel(torch.device("cpu"), args, exclude_nodes=gone or None)

# world.py against the project: features and starting weights
keep, dtype = world.without(np.array(gone, dtype=int)), torch.float64 if double else torch.float32
features = world.features(keep, seed)
start_model = world.initial_model(seed)
b = ft.Backbone(start_model)
start = b.flatten(start_model.state_dict()).to(dtype)
print(sys.argv[1], "features: max difference %.1e" % (features - model.X).abs().max(),
      "| starting weights equal:", bool((b.flatten(model.state_dict()) == b.flatten(start_model.state_dict())).all()))

if double:  # the original code fixes single precision in a few places
    torch.float, torch.FloatTensor, torch.Tensor.float = torch.float64, torch.DoubleTensor, torch.Tensor.double
    model = model.double()
model.set_features(features.to(dtype))
data = [d for c, d in zip(world.clients, ft.prepare(world, keep, dtype=dtype)) if c in clients]
t = time.time()
ours = ft.train(b, start, features.to(dtype), data, rounds=1, epochs=args.epochs, lr=args.lr, weight_decay=args.weight_decay)
fast = time.time() - t


class Trainer(SGDSerialClientTrainer):
    def test_model(self, *_):
        """Logging only."""


trainer = Trainer(model, 4, cuda=False, device=torch.device("cpu"), args=args)
trainer.setup_optim(args.epochs, args.lr, args.weight_decay)
trainer.setup_dataset(graph)
trainer.set_experimental_setting("Task1")
server = SyncServerHandler(model=model, global_round=1, num_clients=4, sample_ratio=1, cuda=False, device=torch.device("cpu"))
if hasattr(server, "setup_utilities"):
    server.setup_utilities(attack=False, defense=False, args=args)
t = time.time()
trainer.local_process(server.downlink_package, clients)
slow = time.time() - t
SerializationTool.deserialize_model(model, Aggregators.fedavg_aggregate([package[0] for package in trainer.uplink_package]))
theirs = b.flatten(model.state_dict())
d = (ours - theirs).abs()
print(sys.argv[1], "clients", clients, sys.argv[2], "deleted", gone, "max parameter difference %.2e, median %.2e, moved by %.2e; fast %.2fs, original %.2fs"
      % (d.max(), d.median(), (theirs - start).abs().max(), fast, slow), flush=True)
raise SystemExit(int(d.max() > (1e-12 if double else 1e-2)))
