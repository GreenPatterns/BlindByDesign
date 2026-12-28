from easydict import EasyDict as edict
import os

def parameter_parser():
    # Base data path: allow override via environment variable, default to repo-relative
    base_data_path = os.environ.get(
        "GRAPH_DATA_PATH",
        os.path.join(os.path.dirname(os.path.dirname(__file__)), "data", "graphs")
    )
    dataset = os.environ.get("GRAPH_DATASET", "bitcoinalpha")
    
    edge_file = f"{dataset}-rating.txt"
    data_file = f"{dataset}.csv"
    
    args = edict({
        "edge_path": os.path.join(base_data_path, edge_file),
        "data_path": os.path.join(base_data_path, data_file),
        "dataset": dataset, "num_nodes": 3783,
        "attention_head": 16, "single_prediction": True, "train_time_slots": 2,
        "seed": 42, "layers": [32, 64, 32], "lr": 0.005, "weight_decay": 1e-5, "dropout": 0.0,
        "epochs": 2, "com_round": 50, "total_client": 4, "time_slots": 22, "sample_ratio": 1,
        "max_snapshots_inaClient": 0,
    })
    return args
