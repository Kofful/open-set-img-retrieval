# Open-set image retrieval on CUB-200-2011
- Vladyslav Cherniuk


# Appendix A. AI usage

### B1

I used AI to consult me on joining the backbone and a new head. I didn't figure out myself how to save just the backbone and not the whole model. It turned out that `nn.Sequential()` receives references and updates the passed objects, so I could just use `backbone` and `head` later.

### E1

I used AI to consult me on implementing losses for SimCLR and SimSiam. I implemented them with mathematical errors.

### E2

I used AI to implement the miner and two losses I chose: pair (contrastive) and ArcFace.

### E3

I used AI to implement running experiments with different seeds and label fractions and for plotting label efficiency.

### E4

I used AI to implement SVD for visualizing the noise and to implement HNSW Flat index.

### E5

I used AI to implement t-SNE for visualizing class distribution, to plot failures and to re-run the SSL with frozen batch normalization.

# Appendix B
TBD compute_log.csv