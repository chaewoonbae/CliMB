import os
import ast
import argparse
import numpy as np

import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader

import torch_geometric.transforms as T
from torch_geometric.datasets import ZINC
from torch_geometric.utils import degree

from model.gt import GPS
from model.climb import precompute_CliMB, CliMB_Collater



def evaluate(loader, model, device):
    model.eval()
    with torch.no_grad():
        return torch.cat([(model(b.to(device)).squeeze() - b.y).abs() for b in loader]).mean().item()



def main(args):
    print(f"Dataset: ZINC_GT | Model: GPS + {args.model} | CliMB: {args.climb} | PE: RWPE-20")

    pre_transform = T.AddRandomWalkPE(walk_length=20, attr_name='pe')
    
    path = './data/ZINC_GT'
    train_dataset = ZINC(path, subset=True, split='train', pre_transform=pre_transform)
    val_dataset = ZINC(path, subset=True, split='val', pre_transform=pre_transform)
    test_dataset = ZINC(path, subset=True, split='test', pre_transform=pre_transform)

    def type_cast(data):
        data.x = data.x.long()
        data.edge_attr = data.edge_attr.long()
        return data

    processed_datasets = {
        'train': [type_cast(d) for d in train_dataset],
        'val': [type_cast(d) for d in val_dataset],
        'test': [type_cast(d) for d in test_dataset]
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

    np.random.seed(args.seed)
    torch.manual_seed(args.seed)
    if torch.cuda.is_available(): torch.cuda.manual_seed(args.seed)

    model = GPS(
        model_name=args.model,
        hidden_channels=args.hidden_dim, 
        num_layers=args.num_layers, 
        dropout=args.dropout, 
        climb=args.climb, 
        max_k=args.max_k,
        deg=deg
    ).to(args.device)
    
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=1e-5)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=args.epochs)

    for epoch in range(args.epochs):
        model.train()
        for batch in loaders['train']:
            batch = batch.to(args.device)
            
            optimizer.zero_grad()
            out = model(batch)
            loss = F.l1_loss(out.squeeze(), batch.y)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
            optimizer.step()

        scheduler.step()

        msg = (f"ZINC_GT | GPS + {args.model} | {args.climb} | Seed:{args.seed} | Epoch:{epoch} "
               f"Val MAE: {evaluate(loaders['val'], model, args.device)} | Test MAE: {evaluate(loaders['test'], model, args.device)}\n")
    
        with open(args.log_file, "a") as f: f.write(msg)

    

if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    
    parser.add_argument('--model', type=str, default='GIN', choices=['GIN', 'PNA'])
    parser.add_argument('--log_file', type=str, default='./result/zinc_gt.txt')
    parser.add_argument('--device', type=str, default='cuda')
    parser.add_argument('--seed', type=int, default=0)

    parser.add_argument('--num_layers', type=int, default=10)
    parser.add_argument('--hidden_dim', type=int, default=64)
    parser.add_argument('--epochs', type=int, default=2000)
    parser.add_argument('--lr', type=float, default=0.001)
    parser.add_argument('--dropout', type=float, default=0.0)
    parser.add_argument('--batch_size', type=int, default=128)

    parser.add_argument('--climb', type=ast.literal_eval, default=False)
    parser.add_argument('--max_k', type=int, default=3)

    args = parser.parse_args()
    args.device = torch.device(args.device if torch.cuda.is_available() else 'cpu')
    
    main(args)