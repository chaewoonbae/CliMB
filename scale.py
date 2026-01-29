import os
import time
import pandas as pd
import seaborn as sns
import matplotlib.pyplot as plt

import torch
import torch.nn.functional as F

from torch_geometric.datasets import TUDataset

from model.mpnn import MPNN
from model.climb import precompute_CliMB, CliMB_Collater



def measure_total_step(model, data, k, collater, optimizer, device):
    torch.cuda.synchronize()
    start_total = time.time()
    
    props = precompute_CliMB(data, k)
    
    batch = collater([(data, props)]).to(device)
    model.train()

    optimizer.zero_grad()
    out = model(batch)
    loss = F.cross_entropy(out, batch.y.long() if batch.y.dim()==1 else batch.y.argmax(1))
    loss.backward()
    optimizer.step()
    
    torch.cuda.synchronize()
    return time.time() - start_total



def main(device):
    dataset_name = 'REDDIT-MULTI-5K'

    if os.path.exists('./result/scale.txt'): df = pd.read_csv('./result/scale.txt')
    else:
        dataset = TUDataset(root='./data', name=dataset_name)

        in_channels = max(dataset.num_features, 1)

        collater = CliMB_Collater()

        dataset_list = []
        for d in dataset:
            if dataset.num_features == 0: d.x = torch.ones(d.num_nodes, 1)
            dataset_list.append(d)

        dummy_data = dataset_list[0]
        for wk in [3, 4, 5]:
            dummy_model = MPNN(
                model_name='GCN',
                in_channels=in_channels,
                hidden_channels=64,
                out_channels=dataset.num_classes,
                num_layers=4,
                dropout=0.0,
                climb=True,
                max_k=wk,
                deg=torch.ones(10)
            ).to(device)

            dummy_opt = torch.optim.Adam(dummy_model.parameters(), lr=0.01)

            for _ in range(10): measure_total_step(dummy_model, dummy_data, wk, collater, dummy_opt, device)
            
            del dummy_model; torch.cuda.empty_cache()
        
        results = []
        for k in [3, 4, 5]:
            print(f"--- Benchmarking Full Pipeline: k={k} ---")

            model = MPNN(
                model_name='GCN',
                in_channels=in_channels,
                hidden_channels=64,
                out_channels=dataset.num_classes,
                num_layers=4,
                dropout=0.0,
                climb=True,
                max_k=k,
                deg=torch.ones(10)
            ).to(device)

            optimizer = torch.optim.Adam(model.parameters(), lr=0.01)

            for i, data in enumerate(dataset):
                if dataset.num_features == 0: data.x = torch.ones(data.num_nodes, 1)
                
                avg_total_time = min([measure_total_step(model, data, k, collater, optimizer, device) for _ in range(5)])
                
                results.append({
                    'Nodes': data.num_nodes,
                    'K': f'k={k}',
                    'Total_Time_ms': avg_total_time * 1000
                })
                
                if (i+1) % 100 == 0: print(f"  Processed {i+1}/{len(dataset)} graphs...")
            
            del model; torch.cuda.empty_cache()

        df = pd.DataFrame(results)
        df.to_csv('./result/scale.txt', index=False)  

    plt.figure(figsize=(10, 7))
    sns.set_style("whitegrid")
    
    palette = {"k=3": "tab:blue", "k=4": "tab:orange", "k=5": "tab:green"}
    
    for k_val in ["k=3", "k=4", "k=5"]:
        subset = df[df['K'] == k_val]
        sns.regplot(
            data=subset,
            x='Nodes',
            y='Total_Time_ms', 
            label=k_val,
            color=palette[k_val],
            scatter_kws={'alpha':0.1, 's':10},
            line_kws={'lw':2}
        )

    plt.title(f'Total Execution Time (Preprocess + Train) - {dataset_name}', fontsize=15)
    plt.xlabel('Number of Nodes', fontsize=12)
    plt.ylabel('Total Time (ms)', fontsize=12)
    plt.legend()
    
    plt.tight_layout()
    plt.savefig(f'./result/scale.pdf', dpi=1000)    



if __name__ == "__main__":
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')

    main(device)