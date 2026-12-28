# ---------------------------------------------------------
# basic_client.py - Extended client with Task1/Task2 support
# Task1: Observed nodes (default)
# Task2: Unobserved nodes
# ---------------------------------------------------------

import os
import torch
import pickle
import numpy as np
from copy import deepcopy
from fedlab.logger import Logger
from fedlab.serialization import SerializationTool
from fedlab.trainer import ClientTrainer, SerialClientTrainer

from trustmodel.utils import *
import torch.nn.functional as F
import warnings
warnings.filterwarnings('ignore')

class SGDClientTrainer(ClientTrainer):
    def __init__(self, model:torch.nn.Module, cuda:bool=False, device:str=None, logger:Logger=None):
        super(SGDClientTrainer, self).__init__(model, cuda, device)
        self._LOGGER = Logger() if logger is None else logger
        self.criterion = torch.nn.CrossEntropyLoss()

    @property
    def uplink_package(self):
        return [self.model_parameters]

    def setup_dataset(self, dataset):
        self.dataset = dataset

    def setup_optim(self, epochs, batch_size, lr):
        self.epochs = epochs
        self.batch_size = batch_size
        self.lr = lr

    def local_process(self, payload, id): 
        model_parameters = payload[0]
        train_loader = self.dataset.get_dataloader(id, self.batch_size)
        self.train(model_parameters, train_loader)

    def train(self, model_parameters, train_loader) -> None:
        SerializationTool.deserialize_model(self._model, model_parameters)          
        self._LOGGER.info("Local train procedure is running")
        optimizer = torch.optim.SGD(self._model.parameters(), self.lr)
        for epoch in range(self.epochs):
            self._model.train()
            for data, target in train_loader:
                if self.cuda:
                    data, target = data.to(self.device), target.to(self.device)

                outputs = self._model(data)
                loss = self.criterion(outputs, target)

                optimizer.zero_grad()
                loss.backward()
                optimizer.step()

        self._LOGGER.info("Local train procedure is finished")


class SGDSerialClientTrainer(SerialClientTrainer):
    def __init__(self, model, num_clients, cuda=False, device=None, logger=None, personal=False, task="Task1", args=None) -> None:
        super().__init__(model, num_clients, cuda, device, personal)
        self._LOGGER = Logger() if logger is None else logger
        self.cache = []
        self.client_best_performance = []
        self.device = device
        self.experimental_setting = task  # "Task1" = observed, "Task2" = unobserved
        self._args = args
    
    def set_experimental_setting(self, setting):
        """Set experimental setting: 'Task1' for observed nodes, 'Task2' for unobserved nodes."""
        self.experimental_setting = setting
        print(f"Experimental setting set to: {self.experimental_setting}")
                
    def setup_dataset(self, gs):
        self.gs = gs

    def setup_optim(self, epochs, lr, weight_decay):
        self.epochs = epochs
        self.lr = lr
        self.weight_decay = weight_decay

    def _select_eval_edges(self, test_edges, test_labels, train_snapshot_edges, train_time_slots):
        obs_test_edges = []
        obs_test_labels = []
        unobs_test_edges = []
        unobs_test_labels = []

        train_edges = np.concatenate(train_snapshot_edges[:train_time_slots], axis=0)
        train_set = set(list(train_edges.flatten()))

        if self.experimental_setting == "Task2":
            if train_time_slots >= 2:
                train_pre_edges = np.concatenate(train_snapshot_edges[:train_time_slots-1], axis=0)
                train_pre = set(list(train_pre_edges.flatten()))
            else:
                train_pre = set()

            train_last_edges = train_snapshot_edges[train_time_slots-1]
            train_t = set(list(train_last_edges.flatten()))

            for i in range(len(test_edges)):
                tr = test_edges[i][0]
                te = test_edges[i][1]
                if tr in train_t and tr not in train_pre and te not in train_t and te in train_pre:
                    unobs_test_edges.append(test_edges[i])
                    unobs_test_labels.append(test_labels[i])
                elif te in train_t and te not in train_pre and tr not in train_t and tr in train_pre:
                    unobs_test_edges.append(test_edges[i])
                    unobs_test_labels.append(test_labels[i])
                elif tr in train_t and te in train_t and tr not in train_pre and te not in train_pre:
                    unobs_test_edges.append(test_edges[i])
                    unobs_test_labels.append(test_labels[i])

            return np.array(unobs_test_edges), np.array(unobs_test_labels)

        for i in range(len(test_edges)):
            tr = test_edges[i][0]
            te = test_edges[i][1]
            if tr in train_set and te in train_set:
                obs_test_edges.append(test_edges[i])
                obs_test_labels.append(test_labels[i])

        return np.array(obs_test_edges), np.array(obs_test_labels)

    def evaluate_global_model(self, model_parameters):
        self.set_model(model_parameters)
        self.model.eval()

        per_client_scores = []
        for client_id in sorted(self.gs.main_dictionary.keys()):
            cdata_dict = self.gs.get_dataloader(client_id)
            
            eval_data = cdata_dict

            eval_snapshot_edges = eval_data.get('client_edges')
            eval_snapshot_labels = eval_data.get('client_labels')
            if eval_snapshot_edges is None or len(eval_snapshot_edges) <= 2:
                continue

            client_rows = []
            with torch.no_grad():
                for testing_time_slots in range(2, len(eval_snapshot_edges)):
                    test_edges = eval_snapshot_edges[testing_time_slots]
                    test_labels = eval_snapshot_labels[testing_time_slots]
                    filtered_edges, filtered_labels = self._select_eval_edges(
                        test_edges,
                        test_labels,
                        eval_snapshot_edges,
                        testing_time_slots,
                    )

                    if len(filtered_edges) == 0:
                        continue

                    train_z = self.model(eval_snapshot_edges, eval_snapshot_labels, testing_time_slots)
                    score_edges = torch.from_numpy(np.array(filtered_edges, dtype=np.int64).T).type(torch.long).to(self.device)
                    test_z = torch.cat((train_z[score_edges[0, :], :], train_z[score_edges[1, :], :]), 1)

                    weights = self.model.regression_weights.to(self.device)
                    scores = torch.mm(test_z, weights)
                    predictions = F.softmax(scores, dim=1)
                    mcc, auc, acc_balanced, precision, f1_micro, f1_macro = calculate_auc(predictions, filtered_labels)
                    client_rows.append([mcc, auc, acc_balanced, precision, f1_micro, f1_macro, 0.0])

            if client_rows:
                per_client_scores.append(np.nanmean(np.array(client_rows, dtype=np.float64), axis=0))
        if not per_client_scores:
            return np.array([np.nan, np.nan, np.nan, np.nan, np.nan, np.nan, 0.0])
        return np.nanmean(np.array(per_client_scores, dtype=np.float64), axis=0)
        
    
    @property
    def uplink_package(self):
        package = deepcopy(self.cache)
        self.cache = []
        return package

    def local_process(self, payload, id_list):
        model_parameters = payload[0]
        self.client_best_performance = []
        for id in id_list:
            pack, best_epoch = self.train(
                model_parameters,
                self.gs.get_dataloader(id),
                id,
            )
            self.cache.append(pack)
            self.client_best_performance.append(best_epoch)

        if self.client_best_performance:
            analyze = np.array(self.client_best_performance)[:, :].astype(np.float64)
            m = np.nanmean(analyze, axis=0)            
            if np.isnan(m).all():
                m = np.zeros_like(m)     
                          
            return m
        return np.array([])
    
    def train(self, model_parameters, cdata_dict, id):
        self.set_model(model_parameters)
        optimizer = torch.optim.Adam(
            self._model.parameters(), 
            lr=self.lr,     
            weight_decay=self.weight_decay
        )
        
        single_prediction = True
        self.best_epochs = []

        train_data = cdata_dict
        test_data = cdata_dict

        self.train_snapshot_edges   = train_data.get('client_edges')
        self.train_snapshot_labels  = train_data.get('client_labels')
        self.test_snapshot_edges    = test_data.get('client_edges')
        self.test_snapshot_labels   = test_data.get('client_labels')

        avg = np.array([0.0, 0.0, 0.0, 0.0, 0.0, 0.0])

        if single_prediction:   
            for train_time_slots in range(2, len(self.train_snapshot_edges)):   
                self.best_epoch = [0, 0, 0, 0, 0, 0]
                self.obs_test_edges = []  
                self.obs_test_labels = []
                self.unobs_test_edges = []
                self.unobs_test_labels = []
                
                self.train_edges = np.concatenate(self.train_snapshot_edges[:train_time_slots], axis=0)
                self.train_labels = np.concatenate(self.train_snapshot_labels[:train_time_slots], axis=0)
                # train_set = set(list(self.train_edges.flatten()))

                # Label convention (single source of truth for the whole pipeline):
                # file columns 3-4 give labels row [trust, 1-trust]; the class target
                # is column 0, so class 1 = trust and softmax index 1 = P(trust).
                # This must match calculate_auc (scores[:,1] vs labels[:,0]), the
                # unlearning losses (Lb[:,0]), and the attack (probs[1] = trust_prob).
                if self.cuda:
                    self.train_edges  = torch.from_numpy(np.array(self.train_edges, dtype=np.int64).T).type(torch.long).to(self.device)
                    self.train_labels = torch.from_numpy(np.array(self.train_labels, dtype=np.float32)).type(torch.float).to(self.device)
                    col = self.train_labels[:, 0]
                    self.y = col.long().to(self.device)
                else:
                    self.train_edges  = torch.from_numpy(np.array(self.train_edges, dtype=np.int64).T).type(torch.long)
                    self.train_labels = torch.from_numpy(np.array(self.train_labels, dtype=np.float32)).type(torch.float)
                    col = self.train_labels[:, 0]
                    self.y = col.long()

                self.test_edges =  self.test_snapshot_edges[train_time_slots]
                self.test_labels = self.test_snapshot_labels[train_time_slots]
                selected_edges, selected_labels = self._select_eval_edges(
                    self.test_edges,
                    self.test_labels,
                    self.train_snapshot_edges,
                    train_time_slots,
                )

                if self.experimental_setting == "Task2":
                    self.unobs_test_edges = selected_edges
                    self.unobs_test_labels = selected_labels
                else:
                    self.obs_test_edges = selected_edges
                    self.obs_test_labels = selected_labels

                if self.experimental_setting == "Task2":
                    if len(self.unobs_test_edges) == 0:
                        self.best_epoch = [np.nan, np.nan, np.nan, np.nan, np.nan, np.nan]
                else:
                    if len(self.obs_test_edges) == 0:
                        self.best_epoch = [np.nan, np.nan, np.nan, np.nan, np.nan, np.nan]
                
                c_loss = 0.0                
                for epoch in range(self.epochs):
                    self.model.train()                      
                    optimizer.zero_grad()                   
                    z = self.model(self.train_snapshot_edges, self.train_snapshot_labels, train_time_slots)
                    loss = self.compute_loss(z, self.train_edges, self.y)
                    c_loss += loss.item()

                    loss.backward()
                    optimizer.step()                    
                    self.test_model(train_time_slots, epoch, id)

                BEST_EPOCH_METRICS_IDX = [0, 1, 2, 5] # MCC, AUC, ACC_Balanced, F1_Macro
                self.best_epoch.append(c_loss / self.epochs)

                if all(self.best_epoch[i] != 0 for i in BEST_EPOCH_METRICS_IDX):
                    self.best_epochs.append(self.best_epoch)
                
                if len(self.best_epochs) > 0:
                    best_epochs = np.array(self.best_epochs, dtype=float)
                    avg = np.mean(best_epochs, axis=0)
                else:
                    avg = np.array(self.best_epoch)
        else:
            if len(self.best_epochs) > 0:
                best_epochs = np.array(self.best_epochs, dtype=float)
                avg = np.mean(best_epochs, axis=0)
            else:
                avg = np.array([0.0, 0.0, 0.0, 0.0, 0.0, 0.0])

        current_params = self.model_parameters
        uploaded_params = current_params

        return [uploaded_params, self.model_gradients, avg[0], id], avg

    
    def compute_loss(self, z, train_edges, y):
        start_node, end_node = z[train_edges[0], :], z[train_edges[1], :]
        features = torch.cat((start_node, end_node), 1)
        if hasattr(self.model, 'regression_weights'):
            weights = self.model.regression_weights.to(self.device)
        else:
            raise AttributeError("Model is missing 'regression_weights'")
        predictions = torch.mm(features, weights)
        class_weight = torch.FloatTensor(1 / np.maximum(np.bincount(y.cpu(), minlength=2), 1) * features.size(0))
        crossEntropyLoss = torch.nn.CrossEntropyLoss(weight=class_weight).to(self.device)
        loss_term = crossEntropyLoss(predictions, y) 
        return loss_term
    

    def test_model(self, train_time_slots, epoch, id):
        self.model.eval()
        with torch.no_grad():
            train_z = self.model(self.train_snapshot_edges, self.train_snapshot_labels, train_time_slots)
            
            if self.experimental_setting == "Task2":
                # Task2: Test on unobserved nodes
                if len(self.unobs_test_edges) == 0:
                    return 
                score_edges = torch.from_numpy(np.array(self.unobs_test_edges, dtype=np.int64).T).type(torch.long).to(self.device)
                test_labels_curr = self.unobs_test_labels
            else:
                # Task1 (default): Test on observed nodes
                if len(self.obs_test_edges) == 0:
                    return
                score_edges = torch.from_numpy(np.array(self.obs_test_edges, dtype=np.int64).T).type(torch.long).to(self.device)
                test_labels_curr = self.obs_test_labels

            test_z = torch.cat((train_z[score_edges[0, :], :], train_z[score_edges[1, :], :]), 1)
            
            weights = self.model.regression_weights.to(self.device)
            scores = torch.mm(test_z, weights)
            predictions = F.softmax(scores, dim=1)
            mcc, auc, acc_balanced, precision, f1_micro, f1_macro = calculate_auc(predictions, test_labels_curr)
            current_score = float(mcc + auc + acc_balanced + f1_macro)
            
            # Handle NaNs in best_epoch
            if np.isnan(self.best_epoch[0]):
                self.best_epoch = [mcc, auc, acc_balanced, precision, f1_micro, f1_macro]
            else:
                best_score = (self.best_epoch[0] + self.best_epoch[1] + self.best_epoch[2] + self.best_epoch[5])
                if current_score > best_score:
                    self.best_epoch = [mcc, auc, acc_balanced, precision, f1_micro, f1_macro]
        

