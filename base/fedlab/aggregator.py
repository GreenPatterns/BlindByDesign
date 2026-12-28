
import torch
class Aggregators(object):
    """Define the algorithm of parameters aggregation"""

    @staticmethod
    def fedavg_aggregate(serialized_params_list, weights=None):
          
        if weights is not None:
            serialized_parameters = torch.sum( torch.stack(serialized_params_list, dim=-1) * weights, dim=-1)
        else:
            weights = torch.ones(len(serialized_params_list))

            if not isinstance(weights, torch.Tensor):
                weights = torch.tensor(weights)

            weights = weights / torch.sum(weights)

            assert torch.all(weights >= 0)
            serialized_parameters = torch.mean(torch.stack(serialized_params_list, dim=-1), dim=-1)

        return serialized_parameters

    
    @staticmethod
    def fedasync_aggregate(server_param, new_param, alpha):
        """FedAsync aggregator
        
        Paper: https://arxiv.org/abs/1903.03934
        """
        serialized_parameters = torch.mul(1 - alpha, server_param) + \
                                torch.mul(alpha, new_param)
        return serialized_parameters

    @staticmethod
    def weighted_fedavg_aggregate(serialized_params_list, weights):
        """Weighted FedAvg for Byzantine-resilient aggregation.

        Args:
            serialized_params_list: List of parameter tensors.
            weights: 1-D tensor of per-client weights (non-negative, will be normalized).

        Returns:
            Weighted average of parameters.
        """
        if not isinstance(weights, torch.Tensor):
            weights = torch.tensor(weights, dtype=torch.float32)
        w = weights / weights.sum()
        stacked = torch.stack(serialized_params_list, dim=-1)
        return (stacked * w).sum(dim=-1)
