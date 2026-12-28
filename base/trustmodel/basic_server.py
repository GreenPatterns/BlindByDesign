import torch
import numpy as np
from copy import deepcopy
from typing import List
from fedlab.logger import Logger
from fedlab.aggregator import Aggregators
from fedlab.serialization import SerializationTool
from fedlab.handler import ServerHandler
from fedlab.base_sampler import FedSampler
from fedlab.uniform_sampler import RandomSampler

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
        self.updatesWeighted =[]

        self.global_round = global_round
        self.round = 0

    @property
    def downlink_package(self) -> List[torch.Tensor]:
        return [self.model_parameters]

    @property
    def num_clients_per_round(self):
        return self.round_clients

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


class AsyncServerHandler(ServerHandler):
    def __init__(
        self,
        model: torch.nn.Module,
        global_round: int,
        num_clients: int,
        cuda: bool = False,
        device: str = None,
        logger: Logger = None,
    ):
        super(AsyncServerHandler, self).__init__(model, cuda, device)
        self._LOGGER = Logger() if logger is None else logger
        self.num_clients = num_clients
        self.round = 0
        self.global_round = global_round

    @property
    def if_stop(self):
        return self.round >= self.global_round

    @property
    def downlink_package(self):
        return [self.model_parameters, torch.Tensor([self.round])]

    def setup_optim(self, alpha, strategy="constant", a=10, b=4):

        # async aggregation params
        self.alpha = alpha
        self.strategy = strategy  # "constant", "hinge", "polynomial"
        self.a = a
        self.b = b

    def global_update(self, buffer):
        client_model_parameters, model_time = buffer[0], buffer[1].item()
        """ "update global model from client_model_queue"""
        alpha_T = self.adapt_alpha(model_time)
        aggregated_params = Aggregators.fedasync_aggregate(
            self.model_parameters, client_model_parameters, alpha_T
        ) 
        SerializationTool.deserialize_model(self._model, aggregated_params)

    def load(self, payload: List[torch.Tensor]) -> bool:
        self.global_update(payload)
        self.round += 1

    def adapt_alpha(self, receive_model_time):
        """update the alpha according to staleness"""
        staleness = self.round - receive_model_time
        if self.strategy == "constant":
            return torch.mul(self.alpha, 1)
        elif self.strategy == "hinge" and self.b is not None and self.a is not None:
            if staleness <= self.b:
                return torch.mul(self.alpha, 1)
            else:
                return torch.mul(self.alpha, 1 / (self.a * ((staleness - self.b) + 1)))
        elif self.strategy == "polynomial" and self.a is not None:
            return torch.mul(self.alpha, (staleness + 1) ** (-self.a))
        else:
            raise ValueError("Invalid strategy {}".format(self.strategy))
