# Open-set image retrieval on CUB-200-2011
- Vladyslav Cherniuk


# Appendix A

### B1

I used AI to consult me on joining the backbone and a new head. I didn't figure out myself how to save just the backbone and not the whole model. It turned out that `nn.Sequential()` receives references and updates the passed objects, so I could just use `backbone` and `head` later.

### E1

I used AI to consult me on implementing losses for SimCLR and SimSiam. I implemented them with mathematical errors.

# Appendix B
TBD compute_log.csv