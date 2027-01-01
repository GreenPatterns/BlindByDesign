from copy import deepcopy
from typing import List

import torch

from blindbydesign.models.fedlab.aggregator import Aggregators
from blindbydesign.models.fedlab.base_sampler import FedSampler
from blindbydesign.models.fedlab.handler import ServerHandler
from blindbydesign.models.fedlab.logger import Logger
from blindbydesign.models.fedlab.serialization import SerializationTool
from blindbydesign.models.fedlab.uniform_sampler import RandomSampler


class SyncServerHandler(ServerHandler):
    def __init__(
        self,
        model: torch.nn.Module,
        global_round: int,
        num_clients: int = 0,
        sample_ratio: float = 1,
        cuda: bool = False,
        device: str = None,
        sampler: FedSampler = None,
        logger: Logger = None,
        vis: bool = True,
    ):
        super(SyncServerHandler, self).__init__(model, cuda, device)

        self._LOGGER = Logger() if logger is None else logger
        assert 0.0 <= sample_ratio <= 1.0

        self.num_clients = num_clients
        self.sample_ratio = sample_ratio
        self.sampler = sampler

        self.round_clients = max(1, int(self.sample_ratio * self.num_clients))
        self.client_buffer_cache = []
        self.updates = []
        self.updatesWeighted = []

        self.global_round = global_round
        self.round = 0

    @property
    def downlink_package(self) -> List[torch.Tensor]:
        return [self.model_parameters]

    @property
    def if_stop(self):
        return self.round >= self.global_round

    # for built-in sampler
    @property
    def num_clients_per_round(self):
        return max(1, int(self.sample_ratio * self.num_clients))

    def setup_optim(self, num_clients):
        self.num_clients = num_clients

    def sample_clients(self, num_to_sample=None):
        if self.sampler is None:
            self.sampler = RandomSampler(self.num_clients)

        num_to_sample = self.round_clients if num_to_sample is None else num_to_sample
        sampled = self.sampler.sample(self.round_clients)
        self.round_clients = len(sampled)

        assert self.num_clients_per_round == len(sampled)
        return sorted(sampled)

    def load(self, payload: List[torch.Tensor]) -> bool:
        assert len(payload) > 0
        self.client_buffer_cache.append(deepcopy(payload))
        assert len(self.client_buffer_cache) <= self.num_clients_per_round
        if len(self.client_buffer_cache) == self.num_clients_per_round:
            self.global_update(self.client_buffer_cache)
            self.round += 1
            self.client_buffer_cache = []
            return True
        else:
            return False

    def global_update(self, buffer):
        serialized_parameters = Aggregators.fedavg_aggregate([package[0] for package in buffer])
        SerializationTool.deserialize_model(self._model, serialized_parameters)
