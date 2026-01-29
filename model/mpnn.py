import torch
import torch.nn as nn
import torch.nn.functional as F

from torch_geometric.nn import GCNConv, SAGEConv, GINConv, GATConv, GATv2Conv, GCN2Conv, PNAConv, global_add_pool, global_mean_pool, global_max_pool
from torch_geometric.utils import softmax

from .climb import CliMB_Encoder, CliMB_Adapter, CliMB_context



class CliMB_GCNConv(GCNConv):
    def __init__(self, in_channels, out_channels):
        super().__init__(in_channels, out_channels, add_self_loops=False)
        self.climb_adapter = CliMB_Adapter(out_channels, out_channels)
  
    def message(self, x_j, edge_weight):
        return super().message(self.climb_adapter(x_j), edge_weight)



class CliMB_SAGEConv(SAGEConv):
    def __init__(self, in_channels, out_channels):
        super().__init__(in_channels, out_channels)
        self.climb_adapter = CliMB_Adapter(in_channels, in_channels)
        
    def message(self, x_j): 
        return self.climb_adapter(x_j)



class CliMB_GINConv(GINConv):
    def __init__(self, nn_model, in_channels):
        super().__init__(nn_model, train_eps=True)
        self.climb_adapter = CliMB_Adapter(in_channels, in_channels)
        
    def message(self, x_j): 
        return self.climb_adapter(x_j)



class CliMB_GATConv(GATConv):
    def __init__(self, in_channels, out_channels, heads, dropout):
        super().__init__(in_channels, out_channels, heads=heads, dropout=dropout, add_self_loops=False)
        self.climb_adapter = CliMB_Adapter(out_channels * heads, out_channels * heads)
        
    def message(self, x_j, x_i, index, ptr, size_i):
        x_j = self.climb_adapter((x_j.view(x_j.size(0), -1))).view(x_j.size())

        alpha_src = (x_i * self.att_src).sum(dim=-1)
        alpha_dst = (x_j * self.att_dst).sum(dim=-1)
        alpha = alpha_src + alpha_dst
        alpha = F.leaky_relu(alpha, self.negative_slope)
        alpha = softmax(alpha, index, ptr, size_i)
        alpha = F.dropout(alpha, p=self.dropout, training=self.training)
        
        return x_j * alpha.unsqueeze(-1)



class CliMB_GATv2Conv(GATv2Conv):
    def __init__(self, in_channels, out_channels, heads, dropout):
        super().__init__(in_channels, out_channels, heads=heads, dropout=dropout, add_self_loops=False)
        self.climb_adapter = CliMB_Adapter(out_channels * heads, out_channels * heads)
        
    def message(self, x_j, x_i, index, ptr, size_i):
        x_j = self.climb_adapter((x_j.view(x_j.size(0), -1))).view(x_j.size())
  
        x = x_i + x_j
        x = F.leaky_relu(x, self.negative_slope)
        alpha = (x * self.att).sum(dim=-1)
        alpha = softmax(alpha, index, ptr, size_i)
        alpha = F.dropout(alpha, p=self.dropout, training=self.training)
        
        return x_j * alpha.unsqueeze(-1)



class CliMB_GCN2Conv(GCN2Conv):
    def __init__(self, channels, alpha, theta, layer):
        super().__init__(channels, alpha, theta, layer, add_self_loops=False)
        self.climb_adapter = CliMB_Adapter(channels, channels)
    
    def message(self, x_j, edge_weight): 
        return super().message(self.climb_adapter(x_j), edge_weight)



class CliMB_PNAConv(PNAConv):
    def __init__(self, in_channels, out_channels, aggregators, scalers, deg):
        super().__init__(in_channels, out_channels, aggregators, scalers, deg)
        self.climb_adapter = CliMB_Adapter(in_channels, in_channels)
        
    def message(self, x_j): 
        return self.climb_adapter(x_j.view(x_j.size(0), -1)).view(x_j.size())



class MPNN(nn.Module):
    def __init__(self, model_name, in_channels, hidden_channels, out_channels, num_layers, dropout, climb, max_k, deg):
        super().__init__()
        self.model_name = model_name
        self.climb = climb
        self.dropout = dropout
        self.hidden_channels = hidden_channels
        
        self.input_proj = nn.Linear(in_channels, hidden_channels)
        
        if self.climb: self.climb_encoders = nn.ModuleList([CliMB_Encoder(hidden_channels, max_k=max_k) for _ in range(num_layers)])
        
        self.layers = nn.ModuleList()
        for i in range(num_layers):
            if model_name == 'GCN': l = CliMB_GCNConv(hidden_channels, hidden_channels)
            elif model_name == 'SAGE': l = CliMB_SAGEConv(hidden_channels, hidden_channels)
            elif model_name == 'GIN': l = CliMB_GINConv(nn.Sequential(nn.Linear(hidden_channels, hidden_channels), nn.BatchNorm1d(hidden_channels), nn.ReLU(), nn.Linear(hidden_channels, hidden_channels), nn.BatchNorm1d(hidden_channels)), hidden_channels)
            elif model_name == 'GAT': l = CliMB_GATConv(hidden_channels, hidden_channels // 4, heads=4, dropout=dropout)
            elif model_name == 'GATv2': l = CliMB_GATv2Conv(hidden_channels, hidden_channels // 4, heads=4, dropout=dropout)
            elif model_name == 'GCN2': l = CliMB_GCN2Conv(hidden_channels, alpha=0.1, theta=0.5, layer=i+1)
            elif model_name == 'PNA': l = CliMB_PNAConv(hidden_channels, hidden_channels, aggregators=['sum', 'mean', 'max', 'std'], scalers=['identity', 'amplification', 'attenuation'], deg=deg)
            self.layers.append(l)
        
        self.heads = nn.ModuleList([nn.Linear(in_channels * 3, out_channels)] + [nn.Linear(hidden_channels * 3, out_channels) for _ in range(num_layers+1)])

    def forward(self, batch):
        x, edge_index = batch.x, batch.edge_index
        xs = [x]
        
        hierarchy = getattr(batch, 'hierarchy', None)
        mapping = getattr(batch, 'mapping', None)
        
        if self.climb: hierarchy = [h.to(x.device) for h in hierarchy]

        x = self.input_proj(x)
        xs.append(x)
        x_0 = x
        
        for i, conv in enumerate(self.layers):
            token = None
            
            if self.climb:
                unique_ctx = self.climb_encoders[i](x, hierarchy)
                
                full_ctx = torch.zeros(edge_index.size(1), unique_ctx.size(1), device=x.device)
                
                mask = mapping >= 0
                valid_indices = mapping[mask]
                if valid_indices.numel() > 0: full_ctx[mask] = unique_ctx[valid_indices]
                
                token = CliMB_context.set(full_ctx)

            try:
                if self.model_name == 'GCN2': x = conv(x, x_0, edge_index)
                else: x = conv(x, edge_index)
            finally:
                if token: CliMB_context.reset(token)
            
            xs.append(x)
            x = F.relu(x)

        return sum([F.dropout(head(torch.cat([global_add_pool(h, batch.batch), global_mean_pool(h, batch.batch), global_max_pool(h, batch.batch)], -1)), self.dropout, self.training) for head, h in zip(self.heads, xs)])