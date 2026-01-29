import torch
import torch.nn as nn
from torch_geometric.nn import GPSConv, global_add_pool

from .climb import CliMB_Encoder, CliMB_context
from .mpnn import CliMB_GINConv, CliMB_PNAConv



class GPS(torch.nn.Module):
    def __init__(self, model_name, hidden_channels, num_layers, dropout, climb, max_k, deg):
        super().__init__()
        self.model_name = model_name
        self.climb = climb
        self.dropout = dropout
        self.hidden_channels = hidden_channels

        self.node_emb = nn.Embedding(28, hidden_channels // 2)
        
        self.pe_lin = nn.Linear(20, hidden_channels // 2)
        self.pe_norm = nn.BatchNorm1d(20)

        if self.climb: self.climb_encoders = nn.ModuleList([CliMB_Encoder(hidden_channels, max_k=max_k) for _ in range(num_layers)])

        self.layers = nn.ModuleList()
        for _ in range(num_layers):
            if model_name == 'GIN': l = GPSConv(
                                        channels=hidden_channels,
                                        conv=CliMB_GINConv(nn.Sequential(nn.Linear(hidden_channels, hidden_channels), nn.BatchNorm1d(hidden_channels), nn.ReLU(), nn.Linear(hidden_channels, hidden_channels), nn.BatchNorm1d(hidden_channels)), hidden_channels),
                                        heads=4,
                                        dropout=dropout,
                                        act='relu',
                                        attn_type='multihead', 
                                        norm='batch'
                                    )
            elif model_name == 'PNA': l = GPSConv(
                                        channels=hidden_channels,
                                        conv=CliMB_PNAConv(hidden_channels, hidden_channels, aggregators=['sum', 'mean', 'max', 'std'], scalers=['identity', 'amplification', 'attenuation'], deg=deg), 
                                        heads=4,
                                        dropout=dropout,
                                        act='relu',
                                        attn_type='multihead', 
                                        norm='batch'
                                    )
            self.layers.append(l)
            

        self.out_head = nn.Sequential(
            nn.Linear(hidden_channels, hidden_channels),
            nn.ReLU(),
            nn.Linear(hidden_channels, hidden_channels // 2),
            nn.ReLU(),
            nn.Linear(hidden_channels // 2, 1)
        )

    def forward(self, batch):
        x, edge_index = batch.x, batch.edge_index
        
        pe = getattr(batch, 'pe', None)

        hierarchy = getattr(batch, 'hierarchy', None)
        mapping = getattr(batch, 'mapping', None)

        if self.climb: hierarchy = [h.to(x.device) for h in hierarchy]

        x = self.node_emb(x.squeeze())
        pe = self.pe_lin(self.pe_norm(pe))
        x = torch.cat([x, pe], dim=-1)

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
                x = conv(x, edge_index)
            finally:
                if token: CliMB_context.reset(token)

        return self.out_head(global_add_pool(x, batch.batch))