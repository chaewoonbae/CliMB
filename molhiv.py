import os
import ast
import argparse
import numpy as np

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader

from torch_geometric.utils import degree

from ogb.graphproppred import PygGraphPropPredDataset, Evaluator
from ogb.graphproppred.mol_encoder import AtomEncoder

from model.mpnn import MPNN
from model.climb import precompute_CliMB, CliMB_Collater



class MolHIVModel(nn.Module):
    def __init__(self, args, deg):
        super().__init__()
        self.atom_encoder = AtomEncoder(emb_dim=args.hidden_dim)
        
        self.mpnn = MPNN(
            model_name=args.model,
            in_channels=args.hidden_dim,
            hidden_channels=args.hidden_dim,
            out_channels=1,
            num_layers=args.num_layers,
            dropout=args.dropout,
            climb=args.climb,
            max_k=args.max_k,
            deg=deg
        )

    def forward(self, batch):
        batch.x = self.atom_encoder(batch.x)
        
        return self.mpnn(batch)
    


def evaluate(loader, model, device, evaluator):
    model.eval()
    with torch.no_grad():
        y_p, y_t = zip(*[(model(b.to(device)), b.y.view(-1, 1)) for b in loader])
        return evaluator.eval({"y_true": torch.cat(y_t).cpu().numpy(), "y_pred": torch.cat(y_p).cpu().numpy()})["rocauc"]



def main(args):
    print(f"Dataset: OGBG-MolHIV | Model: {args.model} | CliMB: {args.climb}")

    dataset = PygGraphPropPredDataset(name = "ogbg-molhiv", root='./data')
    split_idx = dataset.get_idx_split()
    evaluator = Evaluator(name = "ogbg-molhiv")

    processed_datasets = {
        'train': [dataset[i] for i in split_idx['train']],
        'val': [dataset[i] for i in split_idx['valid']],
        'test': [dataset[i] for i in split_idx['test']]
    }

    class DummyProps:
        def __init__(self):
            self.hierarchy = []
            self.mapping = torch.empty(0)
            self.num_cliques = {}

    climb_props_dict = {}
    if args.climb:
        for split, ds_list in processed_datasets.items():
            climb_props_dict[split] = [precompute_CliMB(data, args.max_k) for data in ds_list]

    final_data_lists = {}
    for split in ['train', 'val', 'test']:
        ds_list = processed_datasets[split]
        props_list = climb_props_dict.get(split)
        
        if props_list is not None: final_data_lists[split] = list(zip(ds_list, props_list))
        else: final_data_lists[split] = [(d, DummyProps()) for d in ds_list]

    collater = CliMB_Collater()

    deg = torch.bincount(torch.cat([degree(d.edge_index[0], dtype=torch.long) for d in processed_datasets['train']], dim=0), minlength=10).float().to(args.device)

    loaders = {}
    for split, data_list in final_data_lists.items(): loaders[split] = DataLoader(data_list, batch_size=args.batch_size, shuffle=(split == 'train'), collate_fn=collater)    

    all_val_aucs = np.zeros((10, args.epochs))
    all_test_aucs = np.zeros((10, args.epochs))
    for seed in range(10):
        np.random.seed(seed)
        torch.manual_seed(seed)
        if torch.cuda.is_available(): torch.cuda.manual_seed_all(seed)

        model = MolHIVModel(args, deg).to(args.device)

        optimizer = torch.optim.Adam(model.parameters(), lr=args.lr)
        scheduler = torch.optim.lr_scheduler.StepLR(optimizer, step_size=50, gamma=0.5)

        for epoch in range(args.epochs):
            model.train()
            for batch in loaders['train']:
                batch = batch.to(args.device)

                optimizer.zero_grad()
                out = model(batch)
                loss = F.binary_cross_entropy_with_logits(out, batch.y.float())
                loss.backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
                optimizer.step()

            scheduler.step()
            
            all_val_aucs[seed, epoch] = evaluate(loaders['val'], model, args.device, evaluator)
            all_test_aucs[seed, epoch] = evaluate(loaders['test'], model, args.device, evaluator)

        print(f"Seed {seed+1} Finished.")

    idx = np.argmax(np.mean(all_val_aucs, 0))

    fmt = lambda x: f"{np.mean(x):.4f}±{np.std(x):.4f}"

    msg = (f"MolHIV | {args.model} | {args.climb} | Epoch:{idx+1} | "
           f"Val AUC: {fmt(all_val_aucs[:, idx])} | Test AUC: {fmt(all_test_aucs[:, idx])}\n")
    
    with open(args.log_file, "a") as f: f.write(msg)



if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    
    parser.add_argument('--model', type=str, default='GCN', choices=['GCN','GCN2','SAGE','GIN','GAT','GATv2','PNA'])
    parser.add_argument('--log_file', type=str, default='./result/molhiv.txt')
    parser.add_argument('--device', type=str, default='cuda')

    parser.add_argument('--num_layers', type=int, default=3)
    parser.add_argument('--hidden_dim', type=int, default=128)
    parser.add_argument('--epochs', type=int, default=100)
    parser.add_argument('--lr', type=float, default=0.001)
    parser.add_argument('--dropout', type=float, default=0.5)
    parser.add_argument('--batch_size', type=int, default=128)

    parser.add_argument('--climb', type=ast.literal_eval, default=False)
    parser.add_argument('--max_k', type=int, default=3)
    
    args = parser.parse_args()

    args.device = torch.device(args.device if torch.cuda.is_available() else 'cpu')
    
    main(args)