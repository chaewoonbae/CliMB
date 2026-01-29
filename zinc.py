import os
import ast
import argparse
import numpy as np

import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader

from torch_geometric.datasets import ZINC
from torch_geometric.utils import degree

from model.mpnn import MPNN
from model.climb import precompute_CliMB, CliMB_Collater



def evaluate(loader, model, device):
    model.eval()
    with torch.no_grad():
        return torch.cat([(model(b.to(device)).squeeze() - b.y).abs() for b in loader]).mean().item()



def main(args):
    print(f"Dataset: ZINC | Model: {args.model} | CliMB: {args.climb}")

    path = './data/ZINC'
    train_dataset = ZINC(path, subset=True, split='train')
    val_dataset = ZINC(path, subset=True, split='val')
    test_dataset = ZINC(path, subset=True, split='test')

    max_atom_type = 28 
    
    def transform_feature(data):
        data.x = F.one_hot(data.x.squeeze().long(), num_classes=max_atom_type).float()
        return data

    processed_datasets = {
        'train': [transform_feature(d) for d in train_dataset],
        'val': [transform_feature(d) for d in val_dataset],
        'test': [transform_feature(d) for d in test_dataset]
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

    final_val_maes, final_test_maes = [], []
    for seed in range(10):
        np.random.seed(seed)
        torch.manual_seed(seed)
        if torch.cuda.is_available(): torch.cuda.manual_seed(seed)

        model = MPNN(
            model_name=args.model, 
            in_channels=max_atom_type, 
            hidden_channels=args.hidden_dim, 
            out_channels=1, 
            num_layers=args.num_layers,
            dropout=args.dropout,
            climb=args.climb,
            max_k=args.max_k,
            deg=deg
        ).to(args.device)
        
        optimizer = torch.optim.Adam(model.parameters(), lr=args.lr)
        scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(optimizer, mode='min', factor=0.5, patience=5, min_lr=1e-5)

        current_val_mae, current_test_mae = float('inf'), float('inf')

        for _ in range(1, args.epochs + 1):
            model.train()
            for batch in loaders['train']:
                batch = batch.to(args.device)
                
                optimizer.zero_grad()
                out = model(batch)
                loss = F.l1_loss(out.squeeze(), batch.y)
                loss.backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
                optimizer.step()

            val_mae = evaluate(loaders['val'], model, args.device)
            test_mae = evaluate(loaders['test'], model, args.device)

            scheduler.step(val_mae)
            
            current_val_mae, current_test_mae = val_mae, test_mae

            if optimizer.param_groups[0]['lr'] < 1.01e-5: break

        final_val_maes.append(current_val_mae)
        final_test_maes.append(current_test_mae)

        print(f"Seed {seed+1} Finished.")

    fmt = lambda x: f"{np.mean(x):.4f}±{np.std(x):.4f}"

    msg = (f"ZINC | {args.model} | {args.climb} | Val MAE: {fmt(final_val_maes)} | Test MAE: {fmt(final_test_maes)}\n")
    
    with open(args.log_file, "a") as f: f.write(msg)



if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    
    parser.add_argument('--model', type=str, default='GCN', choices=['GCN','GCN2','SAGE','GIN','GAT','GATv2','PNA'])
    parser.add_argument('--log_file', type=str, default='./result/zinc.txt')
    parser.add_argument('--device', type=str, default='cuda')

    parser.add_argument('--num_layers', type=int, default=4)
    parser.add_argument('--hidden_dim', type=int, default=128)
    parser.add_argument('--epochs', type=int, default=1000)
    parser.add_argument('--lr', type=float, default=0.001)
    parser.add_argument('--dropout', type=float, default=0.0)
    parser.add_argument('--batch_size', type=int, default=128)

    parser.add_argument('--climb', type=ast.literal_eval, default=False)
    parser.add_argument('--max_k', type=int, default=3)
    
    args = parser.parse_args()

    args.device = torch.device(args.device if torch.cuda.is_available() else 'cpu')
    
    main(args)