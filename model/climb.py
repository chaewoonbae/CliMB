import networkx as nx
from itertools import combinations
from contextvars import ContextVar
from collections import defaultdict, namedtuple

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch_scatter import scatter

from torch_geometric.data import Batch
from torch_geometric.utils import to_networkx

CliMB_context = ContextVar('CliMB_context', default=None)

CliMB_Props = namedtuple('CliMB_Props', ['hierarchy', 'mapping', 'num_cliques'])



def precompute_CliMB(data, max_k):
    G = to_networkx(data, to_undirected=True, remove_self_loops=True)
    
    cliques = {k: [] for k in range(1, max_k + 1)}
    for c in nx.enumerate_all_cliques(G):
        if len(c) > max_k: break
        cliques[len(c)].append(tuple(sorted(c)))

    hierarchy = []
    for k in range(1, max_k):
        idx_map = {c: i for i, c in enumerate(cliques[k])}
        pairs = [(idx_map[sub], big_idx) for big_idx, big_c in enumerate(cliques[k+1]) for sub in combinations(big_c, k)]
        hierarchy.append(torch.tensor(pairs, dtype=torch.long).T if pairs else torch.empty((2, 0), dtype=torch.long))

    edge_map = {c: i for i, c in enumerate(cliques.get(2, []))}
    mapping = [edge_map.get((min(u, v), max(u, v)), -1) if u != v else -1 for u, v in data.edge_index.T.tolist()]

    return CliMB_Props(hierarchy=hierarchy, mapping=torch.tensor(mapping, dtype=torch.long), num_cliques={k: len(cliques[k]) for k in cliques})



class CliMB_Collater:
    def __call__(self, batch_list):
        pyg_data_list = [item[0] for item in batch_list]
        climb_props_list = [item[1] for item in batch_list]
        
        batch = Batch.from_data_list(pyg_data_list)
        
        running_offset = defaultdict(int) 
        batch_mapping = []
        
        if climb_props_list and climb_props_list[0].hierarchy: num_levels = len(climb_props_list[0].hierarchy)
        else: num_levels = 0
            
        batch_hierarchy = [[] for _ in range(num_levels)]
        
        for props in climb_props_list:
            m = props.mapping.clone()
            m[m != -1] += running_offset[2]
            batch_mapping.append(m)
            
            for i, h in enumerate(props.hierarchy):
                offset = torch.tensor([[running_offset[i + 1]], [running_offset[i + 2]]], device=h.device)
                batch_hierarchy[i].append(h + offset)
            
            for k, count in props.num_cliques.items(): 
                running_offset[k] += count
        
        if batch_mapping: batch.mapping = torch.cat(batch_mapping)
        else: batch.mapping = torch.empty(0, dtype=torch.long)

        batch.hierarchy = [torch.cat(h_list, dim=1) if h_list else torch.empty((2,0), dtype=torch.long) for h_list in batch_hierarchy]
        
        return batch
    


class ZippedDataset(torch.utils.data.Dataset):
    def __init__(self, data_list, CliMB_list=None):
        self.data_list = data_list
        self.climb_list = CliMB_list
        
    def __len__(self):
        return len(self.data_list)
    
    def __getitem__(self, idx):
        if self.climb_list: return self.data_list[idx], self.climb_list[idx]
        else: return self.data_list[idx]



class CliMB_Encoder(nn.Module):
    def __init__(self, hidden_dim, max_k):
        super().__init__()
        self.max_k = max_k
        self.k_embeddings = nn.ParameterList([nn.Parameter(torch.randn(hidden_dim)) for _ in range(max_k + 1)])
        self.layernorms_up = nn.ModuleList([nn.LayerNorm(hidden_dim) for _ in range(max_k + 1)])
        self.layernorms_down = nn.ModuleList([nn.LayerNorm(hidden_dim) for _ in range(max_k + 1)])

    def reset_parameters(self):
        for param in self.k_embeddings: nn.init.xavier_uniform_(param)

    def forward(self, x, hierarchy):
        cliques = {1: x}

        for k in range(1, self.max_k):
            if k-1 >= len(hierarchy): break
            
            sub_idx, sup_idx = hierarchy[k-1]
            if sup_idx.numel() == 0: dim_size = 0
            else: dim_size = sup_idx.max().item() + 1
            aggr = scatter(cliques[k][sub_idx], sup_idx, dim=0, dim_size=dim_size, reduce='sum')
            
            cliques[k+1] = self.layernorms_up[k+1](aggr) + self.k_embeddings[k+1]

        for k in range(self.max_k - 1, 1, -1):
            if k-1 >= len(hierarchy): continue
            
            sub_idx, sup_idx = hierarchy[k-1]
            aggr = scatter(cliques[k+1][sup_idx], sub_idx, dim=0, dim_size=cliques[k].size(0), reduce='sum')
            
            cliques[k] = self.layernorms_down[k](cliques[k] + aggr)

        return cliques[2]



class CliMB_Adapter(nn.Module):
    def __init__(self, in_channels, out_channels):
        super().__init__()
        self.gate_proj = nn.Linear(in_channels * 2, out_channels)
        self.context_proj = nn.Linear(in_channels, out_channels)
        self.ln_x = nn.LayerNorm(in_channels)
        self.ln_ctx = nn.LayerNorm(in_channels)

    def reset_parameters(self):
        nn.init.xavier_uniform_(self.gate_proj.weight)
        nn.init.constant_(self.gate_proj.bias, -3.0)
        nn.init.xavier_uniform_(self.context_proj.weight)
        nn.init.constant_(self.context_proj.bias, 0.0)

    def forward(self, x_j):
        ctx = CliMB_context.get()
        if ctx is None: return x_j

        x_norm = self.ln_x(x_j)
        ctx_norm = self.ln_ctx(ctx)
        
        gate = torch.sigmoid(self.gate_proj(torch.cat([x_norm, ctx_norm], dim=-1)))
        context = torch.tanh(self.context_proj(ctx))
        
        return x_j + gate * context