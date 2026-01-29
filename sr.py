import os
import shutil
import pandas as pd
import seaborn as sns
import networkx as nx
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
from collections import defaultdict

import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader

from torch_geometric.data import InMemoryDataset, download_url, Data, Batch
from torch_geometric.utils import from_networkx, degree

from model.mpnn import MPNN
from model.climb import precompute_CliMB, ZippedDataset



class SRCollater:
    def __call__(self, batch):
        if isinstance(batch[0], (Data, Batch)): return Batch.from_data_list(batch)
        data_list, props_list = zip(*batch)
        batch_data = Batch.from_data_list(list(data_list))
        
        if props_list and props_list[0]:
            mapping, hierarchy = [], [[] for _ in range(len(props_list[0].hierarchy))]
            
            offset = defaultdict(int)
            for p in props_list:
                m = p.mapping.clone()
                m[m != -1] += offset[2]
                mapping.append(m)

                for i, h in enumerate(p.hierarchy): hierarchy[i].append(h + torch.tensor([[offset[i+1]], [offset[i+2]]], device=h.device))
                for k, c in p.num_cliques.items(): offset[k] += c

            batch_data.mapping = torch.cat(mapping) if mapping else torch.empty(0, dtype=torch.long)
            batch_data.hierarchy = [torch.cat(h, 1) for h in hierarchy]
        
        return batch_data



class SRDataset(InMemoryDataset):
    targets = ['sr251256.g6', 'sr261034.g6', 'sr281264.g6', 'sr291467.g6', 'sr351668.g6', 'sr351899.g6']
    url = 'https://users.cecs.anu.edu.au/~bdm/data/'
    
    def __init__(self, root):
        super().__init__(root)
        self.data, self.slices = torch.load(self.processed_paths[0])

    @property
    def raw_file_names(self): return self.targets
    
    @property
    def processed_file_names(self): return ['data_sr.pt']
    
    def download(self):
        for f in self.targets:
            try: download_url(self.url + f, self.raw_dir)
            except: pass
    
    def process(self):
        data_list = []
        for idx, name in enumerate(self.targets):
            path = os.path.join(self.raw_dir, name)
            if not os.path.exists(path): continue

            graphs = nx.read_graph6(path)
            if not isinstance(graphs, list): graphs = [graphs]
            
            for G in graphs:
                d = from_networkx(G)
                d.x, d.y = torch.ones(G.number_of_nodes(), 1, dtype=torch.float64), torch.tensor([idx])
                d.n_nodes = torch.tensor([G.number_of_nodes()])
                data_list.append(d)

        torch.save(self.collate(data_list), self.processed_paths[0])



@torch.no_grad()
def get_failure_rate(loader, model, device):
    model.eval()
    out = [(model(b.to(device)), b.y) for b in loader]

    E, Y = map(torch.cat, zip(*out))
    mask = (Y.view(-1, 1) == Y.view(1, -1)) & ~torch.eye(len(Y), device=device).bool()
    
    return ((torch.cdist(E, E) < 1e-2) & mask).sum().item() / mask.sum().item() if mask.sum() > 0 else 0.0



def main(device):
    models_list = ['GCN','GCN2','SAGE','GIN','GAT','GATv2','PNA']

    if os.path.exists('./result/sr.txt'): df = pd.read_csv('./result/sr.txt')
    else:
        path = './data/SR'
        try:
            ds = SRDataset(path)
            if ds[0].x.dtype != torch.float64 or ds[-1].y.item() >= len(ds.targets): raise ValueError
        except:
            if os.path.exists(path): shutil.rmtree(path)
            ds = SRDataset(path)
        
        deg = torch.bincount(torch.cat([degree(d.edge_index[0], dtype=torch.long) for d in ds]), minlength=10).float().to(device)
        configs = [('Vanilla', False, 3), ('3-CliMB', True, 3), ('4-CliMB', True, 4), ('5-CliMB', True, 5)]

        results = []
        for m_name in models_list:
            for c_name, climb, k in configs:
                print(f"Running {m_name} ({c_name})...")
                props = [precompute_CliMB(d, k) for d in ds] if climb else None
                loader = DataLoader(ZippedDataset(list(ds), props), batch_size=64, shuffle=False, collate_fn=SRCollater())

                best_fail = 1.0
                for seed in range(10):
                    torch.manual_seed(seed)
                    if torch.cuda.is_available(): torch.cuda.manual_seed(seed)
                    
                    model = MPNN(
                        model_name=m_name,
                        in_channels=1,
                        hidden_channels=64,
                        out_channels=64,
                        num_layers=2,
                        dropout=0.0,
                        climb=climb,
                        max_k=k,
                        deg=deg
                    ).to(device)
                    
                    fail = get_failure_rate(loader, model, device)
                    if fail < best_fail: best_fail = fail
                
                results.append({'Model': m_name, 'Config': c_name, 'Rate': best_fail})
                print(f"  -> Best Rate (over 10 seeds): {best_fail}")

        results.append({'Model': '1-WL', 'Config': 'Theoretical', 'Rate': 1.0})
        results.append({'Model': '3-WL', 'Config': 'Theoretical', 'Rate': 1.0})

        df = pd.DataFrame(results)
        df.to_csv('./result/sr.txt', index=False)  

    plt.figure(figsize=(12, 7)) 

    df_gnn = df[df['Config'] != 'Theoretical']
    df_theory = df[df['Config'] == 'Theoretical']

    unique_configs = df_gnn['Config'].unique()
    palette = sns.color_palette("tab10", len(unique_configs))

    full_order = models_list + ['1-WL', '3-WL']

    LABEL_SIZE = 24
    TICK_SIZE = 24
    LEGEND_SIZE = 19

    ax = sns.barplot(
        data=df_gnn, 
        x='Model', 
        y='Rate', 
        hue='Config', 
        palette=palette, 
        edgecolor=None, 
        linewidth=1,
        order=full_order
    )

    sns.barplot(
        data=df_theory,
        x='Model',
        y='Rate',
        color='#663399',
        edgecolor=None,
        linewidth=1,
        order=full_order,
        width=0.18,
        ax=ax
    )

    ax.set_yscale('log')
    ax.set_ylim(1e-6, 1.5)
    ax.set_xlabel('')
    ax.set_ylabel('Failure Rate', fontsize=LABEL_SIZE)

    yticks = [10**(-i) for i in range(7)]
    yticklabels = [f'$10^{{-{i}}}$' if i > 0 else '$10^0$' for i in range(7)]

    ax.set_yticks(yticks)
    ax.set_yticklabels(yticklabels, fontsize=TICK_SIZE)

    ax.tick_params(axis='x', labelsize=TICK_SIZE)

    handles, labels = ax.get_legend_handles_labels()
    purple_patch = mpatches.Patch(color='#663399', label='Theoretical')

    real_handles = handles[:len(unique_configs)]
    real_labels = labels[:len(unique_configs)]

    plt.legend(
        handles=real_handles + [purple_patch], 
        labels=real_labels + ['Theoretical'], 
        loc='lower center',
        bbox_to_anchor=(0.5, 1.02),
        ncol=5,
        title=None,
        frameon=True, 
        fancybox=True,
        fontsize=LEGEND_SIZE
    )

    plt.tight_layout()
    plt.savefig('./result/sr.pdf', dpi=1000)



if __name__ == "__main__":
    torch.set_default_dtype(torch.float64)
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')

    main(device)