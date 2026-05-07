# Official code implementation of CliMB

This repository is the official implementation of CliMB: Clique-Contextualized Message Blocks for Message Passing Neural Networks.

## Requirements

Dependencies are listed in `environment.yml`. To install the environment:

```bash
conda env create -f environment.yml
conda activate climb
```

## Evaluation
We provide scripts for each experiment reported in the paper. Most scripts allow you to toggle the proposed method using the --climb True flag.

To evaluate CliMB, run:
```eval
python sr.py
python tud.py
python zinc.py
python molhiv.py
python scale.py
python zinc_gt.py
```
