"""Example of an unlearning method of your own: it adds random noise to every weight of the model.

    python scripts/rate_method.py noise --plugin examples/noise_method.py

A method gets a request and returns the new weights as one flat vector. The request `r` has the weights before the request (r.base), the nodes to
delete (r.users), the graph and features before and after the deletion (r.before, r.after), the kept edges (r.keep) and a seed (r.seed). `finetune`
and `flip` in src/blindbydesign/unlearning/methods.py are short examples of methods that train.
"""

import torch

from blindbydesign.unlearning.methods import Request, register


@register
def noise(r: Request, scale: float = 0.05) -> dict:
    draw = torch.randn(len(r.base), generator=torch.Generator().manual_seed(r.seed))
    return {"flat": r.base + scale * draw}
