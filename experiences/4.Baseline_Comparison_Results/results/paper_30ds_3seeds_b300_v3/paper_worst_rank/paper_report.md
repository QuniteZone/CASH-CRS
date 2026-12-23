# Paper-standard aggregation

- experiment: `paper_30ds_3seeds_b300_v3`
- policy: `worst_rank`
- expected seed cells: 582
- observed seed cells: 496
- missing seed cells: 86

## classification

- k=7, N=14, Friedman p=5.831168331381001e-07, CD=2.407848417155864

| method | n_datasets | mean_rank | mean_metric | top1 | missing |
| --- | ---: | ---: | ---: | ---: | ---: |
| LB-MCTS | 14 | 2.7857 | 0.879719 | 4 | 0 |
| LLM-CASH | 14 | 2.8929 | 0.881562 | 3 | 0 |
| AMG | 14 | 3.2857 | 0.880069 | 2 | 0 |
| BO | 14 | 3.3571 | 0.879967 | 4 | 0 |
| RS | 14 | 4.0000 | 0.879093 | 0 | 0 |
| AC | 14 | 4.6786 | 0.875036 | 0 | 0 |
| CASH-CRS-KAMG-v9 | 0 | 7.0000 | nan | 0 | 14 |

## regression

- k=6, N=16, Friedman p=1.8550306593375345e-05, CD=1.8850978091335209

| method | n_datasets | mean_rank | mean_metric | top1 | missing |
| --- | ---: | ---: | ---: | ---: | ---: |
| LLM-CASH | 16 | 2.4375 | 0.759589 | 5 | 0 |
| AMG | 13 | 2.8750 | 0.769767 | 5 | 3 |
| BO | 16 | 3.2500 | 0.745708 | 2 | 0 |
| LB-MCTS | 12 | 3.2500 | 0.798192 | 3 | 4 |
| RS | 15 | 4.2500 | 0.748416 | 0 | 1 |
| CASH-CRS-KAMG-v9 | 1 | 5.6875 | 0.886016 | 1 | 15 |

