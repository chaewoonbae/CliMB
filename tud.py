import os
import ast
import argparse
import numpy as np

import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader

import torch_geometric.transforms as T
from torch_geometric.data import Batch
from torch_geometric.datasets import TUDataset
from torch_geometric.utils import degree

from sklearn.model_selection import StratifiedKFold

from model.mpnn import MPNN
from model.climb import precompute_CliMB, CliMB_Collater, ZippedDataset
        


def evaluate(loader, model, device):
    model.eval()
    with torch.no_grad():
        return sum((model(b.to(device)).argmax(dim=1) == b.y).sum().item() for b in loader) / len(loader.dataset)



def main(args):
    print(f"Dataset: {args.dataset} | Model: {args.model} | CliMB: {args.climb}")

    dataset = TUDataset('./data', args.dataset, pre_transform=T.AddSelfLoops())

    if dataset.num_features == 0: dataset.transform = T.Constant(value=1.0, cat=False)

    pyg_data_list = list(dataset)
    climb_props_list = None
    
    if args.climb:
        climb_props_list = [precompute_CliMB(data, args.max_k) for data in pyg_data_list]
        collater = CliMB_Collater()
    else:
        collater = lambda x: Batch.from_data_list(x)

    deg = torch.bincount(torch.cat([degree(d.edge_index[0], dtype=torch.long) for d in pyg_data_list], dim=0), minlength=10).float().to(args.device)

    skf = StratifiedKFold(n_splits=10, shuffle=True, random_state=args.seed)
    labels = [data.y.item() for data in pyg_data_list]

    all_folds_train_acc = np.zeros((10, args.epochs))
    all_folds_test_acc = np.zeros((10, args.epochs))
    for fold, (train_idx, test_idx) in enumerate(skf.split(np.zeros(len(labels)), labels)):
        train_ds = ZippedDataset([pyg_data_list[i] for i in train_idx], 
                                 [climb_props_list[i] for i in train_idx] if climb_props_list else None)
        test_ds = ZippedDataset([pyg_data_list[i] for i in test_idx], 
                                [climb_props_list[i] for i in test_idx] if climb_props_list else None)
        
        train_loader = DataLoader(train_ds, batch_size=args.batch_size, shuffle=True, collate_fn=collater)
        test_loader = DataLoader(test_ds, batch_size=args.batch_size, shuffle=False, collate_fn=collater)
        
        model = MPNN(
            model_name=args.model, 
            in_channels=dataset.num_features, 
            hidden_channels=args.hidden_dim, 
            out_channels=max(labels)+1,
            num_layers=args.num_layers,
            dropout=args.dropout,
            climb=args.climb,
            max_k=args.max_k,
            deg=deg
        ).to(args.device)
        
        optimizer = torch.optim.Adam(model.parameters(), lr=args.lr)
        scheduler = torch.optim.lr_scheduler.StepLR(optimizer, step_size=50, gamma=0.5)
        
        for epoch in range(args.epochs):
            model.train()
            for batch in train_loader:
                batch = batch.to(args.device)

                optimizer.zero_grad()
                out = model(batch)
                loss = F.cross_entropy(out, batch.y)
                loss.backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
                optimizer.step()
            
            scheduler.step()

            all_folds_train_acc[fold, epoch] = evaluate(train_loader, model, args.device)
            all_folds_test_acc[fold, epoch] = evaluate(test_loader, model, args.device)

        print(f"Fold {fold+1} Finished.")

    idx_tr, idx_te = np.argmax(np.mean(all_folds_train_acc, 0)), np.argmax(np.mean(all_folds_test_acc, 0))

    fmt = lambda x: f"{np.mean(x)*100:.2f}±{np.std(x)*100:.1f}"

    msg = (f"{args.dataset} | {args.model} | {args.climb} | {args.lr} | {args.dropout} | "
           f"[TrBest] Ep:{idx_tr+1} Tr:{fmt(all_folds_train_acc[:, idx_tr])} Te:{fmt(all_folds_test_acc[:, idx_tr])} | "
           f"[TeBest] Ep:{idx_te+1} Tr:{fmt(all_folds_train_acc[:, idx_te])} Te:{fmt(all_folds_test_acc[:, idx_te])}\n")

    with open(args.log_file, "a") as f: f.write(msg)



if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    
    parser.add_argument('--dataset', type=str, default='MUTAG')
    parser.add_argument('--model', type=str, default='GCN', choices=['GCN','GCN2','SAGE','GIN','GAT','GATv2','PNA'])
    parser.add_argument('--log_file', type=str, default='./result/tud.txt')
    parser.add_argument('--device', type=str, default='cuda')
    parser.add_argument('--seed', type=int, default=0)

    parser.add_argument('--num_layers', type=int, default=5)
    parser.add_argument('--hidden_dim', type=int, default=64)
    parser.add_argument('--epochs', type=int, default=350)
    parser.add_argument('--lr', type=float, default=0.01)
    parser.add_argument('--dropout', type=float, default=0.0)
    parser.add_argument('--batch_size', type=int, default=128)

    parser.add_argument('--climb', type=ast.literal_eval, default=False)
    parser.add_argument('--max_k', type=int, default=3)
    
    args = parser.parse_args()

    args.device = torch.device(args.device if torch.cuda.is_available() else 'cpu')

    torch.manual_seed(args.seed)
    torch.cuda.manual_seed(args.seed)
    np.random.seed(args.seed)
    
    main(args)