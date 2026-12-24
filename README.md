# Open-set image retrieval on CUB-200-2011
- Vladyslav Cherniuk

Gitub repo: https://github.com/Kofful/open-set-img-retrieval

## Setup

I ran all the experiments locally on my laptop with 32GB RAM and RTX 5070 Mobile with 8GB VRAM.

## Data and augmentation

I visualized the available data and augmentations. There was resized crop and color jittering.

![SAMPLE IMAGES FROM CUB-200-2011](FIGURES/DATA.PNG)

![TWO SSL VIEWS AND THE TRAINING BATCH](FIGURES/AUGMENTATION.PNG)

## B1. Supervised cross-entropy

I used two different optimizers with separate learning rates for the backbone and the linear layer. Having the same LR resulted in huge mAP@R decrease because the backbone was fitting very fast to the training data. So I experimented with factors for the linear layer LR (`0.01` originally) and stopped on `5e-3` (so the backbone LR is `1e-2 * 5e-4 = 5e-5`).

Some tries resulted in better mAP@R on both validation and test, but it was unstable throughout training (jumping form 0.2 to 0.5), I tried making such training pipeline that mAP@R would be somewhat stable. The final mAP@R has improved a bit, and I couldn't improve it more, so I kept the params of the best model with stable mAP@R.

| Trailing loss | Validation mAP@R |
| --- | --- |
| ![TRAINING LOSS BY EPOCH](FIGURES/B1-LOSS.PNG) | ![VALIDATION MAP@R BY EPOCH](FIGURES/B1-MAP.PNG) |

## E1. Self-supervised pretraining

I implemented SimCLR and SimSiam as we mostly discussed them during lectures. I chose 50 epochs because after that the model did not improve much on train loss, so it was easier to run experiments. For SSL in general, it's useful to run training for as long as possible to make the model learn features better.

The model always showed worse results on validation mAP@R after training, no matter what augmentations were applied and what LR was selected. Expecting heavier augmentations to improve SSL training, I tried increasing color jitter to 0.8, but the metrics have worsened more. As I need to select the best model on validation, it always was just epoch 0. Even though the mAP@R was worsening, the model did not have any collapse according to results, so I kept the training as is with lower LR and without changing any augmentations.

Also, I didn't save the model with best mAP@R, but just the latest one instead. Because the best model was always at epoch 0 in any experiment, which was not so appropriate for comparison in the latter parts.

| SimCLR | SimSiam |
| --- | --- |
| ![SIMCLR VALIDATION MAP@R BY EPOCH](FIGURES/E1-SIMCLR.PNG) | ![SIMSIAM VALIDATION MAP@R BY EPOCH](FIGURES/E1-SIMSIAM.PNG) |

## E2. Metric learning

I have implemented a miner that retrieves up to 16 classes with maximum 4 images per class and trained with two losses: pair (contrastive) - because of its fast retrieval (`O(K^2)`) and ArcFaces that we discussed during the lectures. Both improved the mAP@R, but ArcFace achieved better result, so I'll select it for the next parts.

### Pair (contrastive) loss

| Initialization | Seed 0 | Seed 1 | Seed 2 |
| --- | --- | --- | --- |
| ImageNet | ![CONTRASTIVE VALIDATION MAP@R WITH IMAGENET INITIALIZATION, SEED 0](FIGURES/E2-CONTRASTIVE-IMAGENET-S0.PNG) | ![CONTRASTIVE VALIDATION MAP@R WITH IMAGENET INITIALIZATION, SEED 1](FIGURES/E2-CONTRASTIVE-IMAGENET-S1.PNG) | ![CONTRASTIVE VALIDATION MAP@R WITH IMAGENET INITIALIZATION, SEED 2](FIGURES/E2-CONTRASTIVE-IMAGENET-S2.PNG) |
| SimCLR | ![CONTRASTIVE VALIDATION MAP@R WITH SIMCLR INITIALIZATION, SEED 0](FIGURES/E2-CONTRASTIVE-SIMCLR-S0.PNG) | ![CONTRASTIVE VALIDATION MAP@R WITH SIMCLR INITIALIZATION, SEED 1](FIGURES/E2-CONTRASTIVE-SIMCLR-S1.PNG) | ![CONTRASTIVE VALIDATION MAP@R WITH SIMCLR INITIALIZATION, SEED 2](FIGURES/E2-CONTRASTIVE-SIMCLR-S2.PNG) |

### ArcFace loss

| Initialization | Seed 0 | Seed 1 | Seed 2 |
| --- | --- | --- | --- |
| ImageNet | ![ARCFACE VALIDATION MAP@R WITH IMAGENET INITIALIZATION, SEED 0](FIGURES/E2-ARCFACE-IMAGENET-S0.PNG) | ![ARCFACE VALIDATION MAP@R WITH IMAGENET INITIALIZATION, SEED 1](FIGURES/E2-ARCFACE-IMAGENET-S1.PNG) | ![ARCFACE VALIDATION MAP@R WITH IMAGENET INITIALIZATION, SEED 2](FIGURES/E2-ARCFACE-IMAGENET-S2.PNG) |
| SimCLR | ![ARCFACE VALIDATION MAP@R WITH SIMCLR INITIALIZATION, SEED 0](FIGURES/E2-ARCFACE-SIMCLR-S0.PNG) | ![ARCFACE VALIDATION MAP@R WITH SIMCLR INITIALIZATION, SEED 1](FIGURES/E2-ARCFACE-SIMCLR-S1.PNG) | ![ARCFACE VALIDATION MAP@R WITH SIMCLR INITIALIZATION, SEED 2](FIGURES/E2-ARCFACE-SIMCLR-S2.PNG) |

## E3. Label efficiency

I've added training with label fractions 0.1 and 1.0. I also increased the number of epochs for metric training so that the models would achieve some plateau. As expected, having label fraction 1.0 gives better search results with both backbones after metric training. However, the difference between ImageNet and SimCLR tends to decrease because the ArcFace loss (in my case) is the main reason for improvement. But they don't achieve the same mAP@R. I think it's because they have different starting points and just would need more training time to achieve close metric value.

### ImageNet initialization

| Labels | Seed 0 | Seed 1 | Seed 2 |
| --- | --- | --- | --- |
| 10% | ![ARCFACE VALIDATION MAP@R WITH IMAGENET INITIALIZATION, 10% LABELS, SEED 0](FIGURES/E3-IMAGENET-10-S0.PNG) | ![ARCFACE VALIDATION MAP@R WITH IMAGENET INITIALIZATION, 10% LABELS, SEED 1](FIGURES/E3-IMAGENET-10-S1.PNG) | ![ARCFACE VALIDATION MAP@R WITH IMAGENET INITIALIZATION, 10% LABELS, SEED 2](FIGURES/E3-IMAGENET-10-S2.PNG) |
| 100% | ![ARCFACE VALIDATION MAP@R WITH IMAGENET INITIALIZATION, 100% LABELS, SEED 0](FIGURES/E3-IMAGENET-100-S0.PNG) | ![ARCFACE VALIDATION MAP@R WITH IMAGENET INITIALIZATION, 100% LABELS, SEED 1](FIGURES/E3-IMAGENET-100-S1.PNG) | ![ARCFACE VALIDATION MAP@R WITH IMAGENET INITIALIZATION, 100% LABELS, SEED 2](FIGURES/E3-IMAGENET-100-S2.PNG) |

### SimCLR initialization

| Labels | Seed 0 | Seed 1 | Seed 2 |
| --- | --- | --- | --- |
| 10% | ![ARCFACE VALIDATION MAP@R WITH SIMCLR INITIALIZATION, 10% LABELS, SEED 0](FIGURES/E3-SIMCLR-10-S0.PNG) | ![ARCFACE VALIDATION MAP@R WITH SIMCLR INITIALIZATION, 10% LABELS, SEED 1](FIGURES/E3-SIMCLR-10-S1.PNG) | ![ARCFACE VALIDATION MAP@R WITH SIMCLR INITIALIZATION, 10% LABELS, SEED 2](FIGURES/E3-SIMCLR-10-S2.PNG) |
| 100% | ![ARCFACE VALIDATION MAP@R WITH SIMCLR INITIALIZATION, 100% LABELS, SEED 0](FIGURES/E3-SIMCLR-100-S0.PNG) | ![ARCFACE VALIDATION MAP@R WITH SIMCLR INITIALIZATION, 100% LABELS, SEED 1](FIGURES/E3-SIMCLR-100-S1.PNG) | ![ARCFACE VALIDATION MAP@R WITH SIMCLR INITIALIZATION, 100% LABELS, SEED 2](FIGURES/E3-SIMCLR-100-S2.PNG) |

![ARCFACE LABEL EFFICIENCY FOR IMAGENET AND SIMCLR](FIGURES/E3-LABEL-EFFICIENCY.PNG)

## E4. Retrieval at scale

To choose noise, I've selected some random close samples and checked their cosine similarity - it was around 0.8. So I wanted to generate such noise that would have expected cosine 0.8. From the formula $\epsilon = 1 / sqrt(1 + noise^2)$, to achieve such expectation I would need $noise = \sqrt{\frac{1}{0.8}^2 - 1}$, which is 0.75.

Then I've implemented FAISS FlatIP and HNSWFlat indexes. I chose HNSWFlat because both IVF methods are more suitable for larger datasets 1M+ samples. I have just 200k, so I think HNSWFlat suits best. I wanted to experiment on graph connectivity M, so I've selected 5 values (8, 16, 32, 64, 128) and run comparisons.

The biggest graph with connectivity 128 already showed quite good performance compared to FlatIP, but taking much time to build. Starting from connectivity 16, the search results were already precise, so I think the best parameter here would be 32, that has almost the same query time, little larger building time but higher accuracy of more than 99%.

![ORIGINAL EMBEDDINGS AND THEIR NOISY COPIES](FIGURES/E4-NOISE.PNG)

| index | build_s | ms_per_query_b1 | ms_per_query_b1000 | overlap@10 | size_mb |
| --- | ---: | ---: | ---: | ---: | ---: |
| FlatIP (exact) | 0.181753 | 8.691836 | 0.195930 | 1.000000 | 390.625043 |
| HNSW M=8 | 3.641885 | 0.041090 | 0.004336 | 0.783288 | 405.995775 |
| HNSW M=16 | 7.594785 | 0.059085 | 0.007729 | 0.961226 | 418.147394 |
| HNSW M=32 | 11.847127 | 0.074574 | 0.014549 | 0.994868 | 442.531710 |
| HNSW M=64 | 25.154685 | 0.158257 | 0.038270 | 0.999105 | 491.332968 |
| HNSW M=128 | 31.195770 | 0.206279 | 0.056244 | 0.999747 | 588.980429 |

![TOP-10 OVERLAP AND QUERY LATENCY FOR FLATIP AND HNSWFLAT](FIGURES/E4-LATENCY.PNG)

## E5. Analysis

I've run t-SNE of the test embeddings for B1, best SSL and best fine-tuned model. It shows that B1 and SimCLR with ArcFace are much better than just SimCLR. SimCLR has most of the classes mixed with its neighbors, so they can't be differentiated. SimCLR + ArcFace pushes classes further from each other, so they are more easily differentiated. White necked raven is much further from the Black and white warbler.

![T-SNE OF TEST EMBEDDINGS FOR B1, SIMCLR AND SIMCLR WITH ARCFACE](FIGURES/E5-EMBEDDINGS.PNG)

Also, I've displayed the failure cases for SimCLR + ArcFace - and each failure has quite similar findings to the query, even though they belong to different classes. I can't differentiate them visually. It looks to me like the biggest issue is not having the class representations for training in each case. The model just didn't learn differentiating the features as expected before fine-tuning with ArcFace.

![RETRIEVAL FAILURES FOR SIMCLR WITH ARCFACE](FIGURES/E5-FAILURES.PNG)

I was still curious about SimCLR degrading on validation instead of learning. So I wanted to run an additional experiment that could change that. I wanted to check whether freezing batch normalization weights while training SSL improves the training. For that I've updated train_ssl a little to accept one more parameter. After training a new model I've found out that it led to even worse result by metrics and also mixed classes instead of pushing them further from each other.

![SIMCLR VALIDATION MAP@R WITH FROZEN BATCH NORMALIZATION](FIGURES/E5-FROZEN-BN.PNG)

| MODEL | R@1 | R@2 | R@4 | R@8 | mAP@R |
| --- | ---: | ---: | ---: | ---: | ---: |
| B1 Supervised | 0.9002 | 0.9362 | 0.9698 | 0.9857 | 0.5185 |
| SimCLR with Standard BN | 0.7936 | 0.8700 | 0.9220 | 0.9614 | 0.3143 |
| SimCLR with Frozen BN | 0.7383 | 0.8272 | 0.8993 | 0.9463 | 0.2512 |

![T-SNE OF TEST EMBEDDINGS FOR B1 AND SIMCLR WITH STANDARD AND FROZEN BATCH NORMALIZATION](FIGURES/E5-BATCH-NORMALIZATION.PNG)

## Limitations

- Cognitive abilities;
- Time;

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

### Report

I used AI to copy my comments from the notebook, copy notebook outputs like images and tables and copy compute_log contents to the report. Nothing was written or added by AI.

# Appendix B

[compute_log.csv](compute_log.csv)

| run_name | purpose | gpu | minutes |
| --- | --- | --- | ---: |
| B1_supervised | baseline B1 | NVIDIA GeForce RTX 5070 Laptop GPU | 0.007 |
| B1_supervised | baseline B1 | NVIDIA GeForce RTX 5070 Laptop GPU | 1.451 |
| B1_supervised | baseline B1 | NVIDIA GeForce RTX 5070 Laptop GPU | 4.191 |
| B1_supervised | baseline B1 | NVIDIA GeForce RTX 5070 Laptop GPU | 3.985 |
| B1_supervised | baseline B1 | NVIDIA GeForce RTX 5070 Laptop GPU | 1.447 |
| B1_supervised | baseline B1 | NVIDIA GeForce RTX 5070 Laptop GPU | 4.005 |
| B1_supervised | baseline B1 | NVIDIA GeForce RTX 5070 Laptop GPU | 3.935 |
| B1_supervised | baseline B1 | NVIDIA GeForce RTX 5070 Laptop GPU | 5.407 |
| ssl_simclr | E1 pretraining | NVIDIA GeForce RTX 5070 Laptop GPU | 0.000 |
| B1_supervised | baseline B1 | NVIDIA GeForce RTX 5070 Laptop GPU | 5.043 |
| B1_supervised | baseline B1 | NVIDIA GeForce RTX 5070 Laptop GPU | 5.529 |
| B1_supervised | baseline B1 | NVIDIA GeForce RTX 5070 Laptop GPU | 4.899 |
| ssl_simclr | E1 pretraining | NVIDIA GeForce RTX 5070 Laptop GPU | 0.001 |
| ssl_simclr | E1 pretraining | NVIDIA GeForce RTX 5070 Laptop GPU | 0.029 |
| ssl_simclr | E1 pretraining | NVIDIA GeForce RTX 5070 Laptop GPU | 1.211 |
| ssl_simclr | E1 pretraining | NVIDIA GeForce RTX 5070 Laptop GPU | 2.489 |
| ssl_simclr | E1 pretraining | NVIDIA GeForce RTX 5070 Laptop GPU | 0.146 |
| ssl_simclr | E1 pretraining | NVIDIA GeForce RTX 5070 Laptop GPU | 0.651 |
| ssl_simclr | E1 pretraining | NVIDIA GeForce RTX 5070 Laptop GPU | 2.444 |
| B1_supervised | baseline B1 | NVIDIA GeForce RTX 5070 Laptop GPU | 4.212 |
| ssl_simclr | E1 pretraining | NVIDIA GeForce RTX 5070 Laptop GPU | 33.091 |
| ssl_simsiam | E1 pretraining | NVIDIA GeForce RTX 5070 Laptop GPU | 34.305 |
| ssl_simclr | E1 pretraining | NVIDIA GeForce RTX 5070 Laptop GPU | 35.214 |
| ssl_simsiam | E1 pretraining | NVIDIA GeForce RTX 5070 Laptop GPU | 34.041 |
| ssl_simclr | E1 pretraining | NVIDIA GeForce RTX 5070 Laptop GPU | 0.027 |
| ssl_simclr | E1 pretraining | NVIDIA GeForce RTX 5070 Laptop GPU | 0.027 |
| ssl_simsiam | E1 pretraining | NVIDIA GeForce RTX 5070 Laptop GPU | 0.035 |
| ssl_simclr | E1 pretraining | NVIDIA GeForce RTX 5070 Laptop GPU | 5.018 |
| ssl_simclr | E1 pretraining | NVIDIA GeForce RTX 5070 Laptop GPU | 0.033 |
| ssl_simsiam | E1 pretraining | NVIDIA GeForce RTX 5070 Laptop GPU | 0.872 |
| ssl_simclr | E1 pretraining | NVIDIA GeForce RTX 5070 Laptop GPU | 4.979 |
| ssl_simclr | E1 pretraining | NVIDIA GeForce RTX 5070 Laptop GPU | 1.021 |
| ssl_simclr | E1 pretraining | NVIDIA GeForce RTX 5070 Laptop GPU | 0.015 |
| ssl_simclr | E1 pretraining | NVIDIA GeForce RTX 5070 Laptop GPU | 5.001 |
| ssl_simsiam | E1 pretraining | NVIDIA GeForce RTX 5070 Laptop GPU | 1.222 |
| ssl_simclr | E1 pretraining | NVIDIA GeForce RTX 5070 Laptop GPU | 28.144 |
| ssl_simsiam | E1 pretraining | NVIDIA GeForce RTX 5070 Laptop GPU | 36.992 |
| ssl_simclr | E1 pretraining | NVIDIA GeForce RTX 5070 Laptop GPU | 0.010 |
| ssl_simclr | E1 pretraining | NVIDIA GeForce RTX 5070 Laptop GPU | 0.049 |
| ssl_simclr | E1 pretraining | NVIDIA GeForce RTX 5070 Laptop GPU | 0.069 |
| ssl_simclr | E1 pretraining | NVIDIA GeForce RTX 5070 Laptop GPU | 0.036 |
| ssl_simclr | E1 pretraining | NVIDIA GeForce RTX 5070 Laptop GPU | 0.004 |
| ssl_simclr | E1 pretraining | NVIDIA GeForce RTX 5070 Laptop GPU | 0.004 |
| B1_supervised | baseline B1 | NVIDIA GeForce RTX 5070 Laptop GPU | 4.373 |
| ssl_simclr | E1 pretraining | NVIDIA GeForce RTX 5070 Laptop GPU | 37.381 |
| ssl_simclr | E1 pretraining | NVIDIA GeForce RTX 5070 Laptop GPU | 0.020 |
| ssl_simsiam | E1 pretraining | NVIDIA GeForce RTX 5070 Laptop GPU | 0.626 |
| ssl_simclr | E1 pretraining | NVIDIA GeForce RTX 5070 Laptop GPU | 0.291 |
| B1_supervised | baseline B1 | NVIDIA GeForce RTX 5070 Laptop GPU | 4.282 |
| ssl_simclr | E1 pretraining | NVIDIA GeForce RTX 5070 Laptop GPU | 18.912 |
| ssl_simsiam | E1 pretraining | NVIDIA GeForce RTX 5070 Laptop GPU | 1.284 |
| ssl_simclr | E1 pretraining | NVIDIA GeForce RTX 5070 Laptop GPU | 0.019 |
| ssl_simsiam | E1 pretraining | NVIDIA GeForce RTX 5070 Laptop GPU | 0.002 |
| ssl_simclr | E1 pretraining | NVIDIA GeForce RTX 5070 Laptop GPU | 25.282 |
| ssl_simsiam | E1 pretraining | NVIDIA GeForce RTX 5070 Laptop GPU | 11.007 |
| ssl_simclr | E1 pretraining | NVIDIA GeForce RTX 5070 Laptop GPU | 0.018 |
| ssl_simsiam | E1 pretraining | NVIDIA GeForce RTX 5070 Laptop GPU | 0.366 |
| ssl_simclr | E1 pretraining | NVIDIA GeForce RTX 5070 Laptop GPU | 0.019 |
| ssl_simsiam | E1 pretraining | NVIDIA GeForce RTX 5070 Laptop GPU | 6.661 |
| ssl_simclr | E1 pretraining | NVIDIA GeForce RTX 5070 Laptop GPU | 32.820 |
| ssl_simsiam | E1 pretraining | NVIDIA GeForce RTX 5070 Laptop GPU | 32.556 |
| ssl_simclr | E1 pretraining | NVIDIA GeForce RTX 5070 Laptop GPU | 0.038 |
| ssl_simclr | E1 pretraining | NVIDIA GeForce RTX 5070 Laptop GPU | 7.215 |
| ssl_simclr | E1 pretraining | NVIDIA GeForce RTX 5070 Laptop GPU | 3.589 |
| ssl_simclr | E1 pretraining | NVIDIA GeForce RTX 5070 Laptop GPU | 3.782 |
| ssl_simclr | E1 pretraining | NVIDIA GeForce RTX 5070 Laptop GPU | 0.018 |
| ssl_simsiam | E1 pretraining | NVIDIA GeForce RTX 5070 Laptop GPU | 0.762 |
| ssl_simclr | E1 pretraining | NVIDIA GeForce RTX 5070 Laptop GPU | 7.304 |
| ssl_simsiam | E1 pretraining | NVIDIA GeForce RTX 5070 Laptop GPU | 2.691 |
| ssl_simclr | E1 pretraining | NVIDIA GeForce RTX 5070 Laptop GPU | 7.475 |
| ssl_simclr | E1 pretraining | NVIDIA GeForce RTX 5070 Laptop GPU | 0.037 |
| ssl_simclr | E1 pretraining | NVIDIA GeForce RTX 5070 Laptop GPU | 0.054 |
| ssl_simclr | E1 pretraining | NVIDIA GeForce RTX 5070 Laptop GPU | 0.049 |
| ssl_simclr | E1 pretraining | NVIDIA GeForce RTX 5070 Laptop GPU | 0.004 |
| ssl_simclr | E1 pretraining | NVIDIA GeForce RTX 5070 Laptop GPU | 0.004 |
| ssl_simclr | E1 pretraining | NVIDIA GeForce RTX 5070 Laptop GPU | 0.068 |
| B1_supervised | baseline B1 | NVIDIA GeForce RTX 5070 Laptop GPU | 4.230 |
| ssl_simclr | E1 pretraining | NVIDIA GeForce RTX 5070 Laptop GPU | 0.049 |
| ssl_simclr | E1 pretraining | NVIDIA GeForce RTX 5070 Laptop GPU | 0.002 |
| ssl_simclr | E1 pretraining | NVIDIA GeForce RTX 5070 Laptop GPU | 7.352 |
| ssl_simclr | E1 pretraining | NVIDIA GeForce RTX 5070 Laptop GPU | 0.024 |
| ssl_simclr | E1 pretraining | NVIDIA GeForce RTX 5070 Laptop GPU | 7.301 |
| ssl_simsiam | E1 pretraining | NVIDIA GeForce RTX 5070 Laptop GPU | 0.793 |
| ssl_simclr | E1 pretraining | NVIDIA GeForce RTX 5070 Laptop GPU | 18.834 |
| ssl_simsiam | E1 pretraining | NVIDIA GeForce RTX 5070 Laptop GPU | 18.871 |
| E2_contrastive_imagenet_s0 | E2 metric learning | NVIDIA GeForce RTX 5070 Laptop GPU | 3.622 |
| E2_contrastive_imagenet_s1 | E2 metric learning | NVIDIA GeForce RTX 5070 Laptop GPU | 3.512 |
| E2_contrastive_imagenet_s2 | E2 metric learning | NVIDIA GeForce RTX 5070 Laptop GPU | 3.514 |
| E2_contrastive_ssl:simclr_s0 | E2 metric learning | NVIDIA GeForce RTX 5070 Laptop GPU | 3.509 |
| E2_contrastive_ssl:simclr_s1 | E2 metric learning | NVIDIA GeForce RTX 5070 Laptop GPU | 3.525 |
| E2_contrastive_ssl:simclr_s2 | E2 metric learning | NVIDIA GeForce RTX 5070 Laptop GPU | 3.502 |
| E2_arcface_imagenet_s0 | E2 metric learning | NVIDIA GeForce RTX 5070 Laptop GPU | 2.741 |
| E2_arcface_imagenet_s1 | E2 metric learning | NVIDIA GeForce RTX 5070 Laptop GPU | 2.409 |
| E2_arcface_imagenet_s2 | E2 metric learning | NVIDIA GeForce RTX 5070 Laptop GPU | 2.419 |
| E2_arcface_ssl:simclr_s0 | E2 metric learning | NVIDIA GeForce RTX 5070 Laptop GPU | 2.678 |
| E2_arcface_ssl:simclr_s1 | E2 metric learning | NVIDIA GeForce RTX 5070 Laptop GPU | 2.314 |
| E2_arcface_ssl:simclr_s2 | E2 metric learning | NVIDIA GeForce RTX 5070 Laptop GPU | 2.529 |
| E2_contrastive_imagenet_s0 | E2 metric learning | NVIDIA GeForce RTX 5070 Laptop GPU | 0.086 |
| E2_contrastive_imagenet_s0 | E2 metric learning | NVIDIA GeForce RTX 5070 Laptop GPU | 0.907 |
| E2_contrastive_imagenet_s1 | E2 metric learning | NVIDIA GeForce RTX 5070 Laptop GPU | 0.217 |
| E3_arcface_imagenet_f0.1_s0 | E3 label efficiency | NVIDIA GeForce RTX 5070 Laptop GPU | 0.733 |
| E3_arcface_imagenet_f0.1_s1 | E3 label efficiency | NVIDIA GeForce RTX 5070 Laptop GPU | 0.315 |
| E3_arcface_imagenet_f0.1_s2 | E3 label efficiency | NVIDIA GeForce RTX 5070 Laptop GPU | 0.252 |
| E3_arcface_ssl:simclr_f0.1_s0_98db2f575db3 | E3 label efficiency | NVIDIA GeForce RTX 5070 Laptop GPU | 0.293 |
| E3_arcface_ssl:simclr_f0.1_s1_98db2f575db3 | E3 label efficiency | NVIDIA GeForce RTX 5070 Laptop GPU | 0.364 |
| E3_arcface_ssl:simclr_f0.1_s2_98db2f575db3 | E3 label efficiency | NVIDIA GeForce RTX 5070 Laptop GPU | 0.341 |
| E3_arcface_ssl:simclr_f0.1_s0 | E3 label efficiency | NVIDIA GeForce RTX 5070 Laptop GPU | 0.247 |
| E3_arcface_ssl:simclr_f0.1_s1 | E3 label efficiency | NVIDIA GeForce RTX 5070 Laptop GPU | 0.244 |
| E3_arcface_ssl:simclr_f0.1_s2 | E3 label efficiency | NVIDIA GeForce RTX 5070 Laptop GPU | 0.248 |
| ssl_simclr | E1 pretraining | NVIDIA GeForce RTX 5070 Laptop GPU | 33.967 |
| ssl_simsiam | E1 pretraining | NVIDIA GeForce RTX 5070 Laptop GPU | 32.933 |
| E2_contrastive_imagenet_s0 | E2 metric learning | NVIDIA GeForce RTX 5070 Laptop GPU | 3.695 |
| E2_contrastive_imagenet_s1 | E2 metric learning | NVIDIA GeForce RTX 5070 Laptop GPU | 3.601 |
| E2_contrastive_imagenet_s2 | E2 metric learning | NVIDIA GeForce RTX 5070 Laptop GPU | 3.649 |
| E2_contrastive_ssl:simclr_s0 | E2 metric learning | NVIDIA GeForce RTX 5070 Laptop GPU | 3.585 |
| E2_contrastive_ssl:simclr_s1 | E2 metric learning | NVIDIA GeForce RTX 5070 Laptop GPU | 3.596 |
| E2_contrastive_ssl:simclr_s2 | E2 metric learning | NVIDIA GeForce RTX 5070 Laptop GPU | 3.597 |
| E2_arcface_imagenet_s0 | E2 metric learning | NVIDIA GeForce RTX 5070 Laptop GPU | 2.734 |
| E2_arcface_imagenet_s1 | E2 metric learning | NVIDIA GeForce RTX 5070 Laptop GPU | 2.281 |
| E2_arcface_imagenet_s2 | E2 metric learning | NVIDIA GeForce RTX 5070 Laptop GPU | 2.350 |
| E2_arcface_ssl:simclr_s0 | E2 metric learning | NVIDIA GeForce RTX 5070 Laptop GPU | 2.700 |
| E2_arcface_ssl:simclr_s1 | E2 metric learning | NVIDIA GeForce RTX 5070 Laptop GPU | 2.431 |
| E2_arcface_ssl:simclr_s2 | E2 metric learning | NVIDIA GeForce RTX 5070 Laptop GPU | 2.343 |
| E3_arcface_ssl:simclr_f1.0_s0 | E3 label efficiency | NVIDIA GeForce RTX 5070 Laptop GPU | 2.720 |
| E3_arcface_ssl:simclr_f1.0_s1 | E3 label efficiency | NVIDIA GeForce RTX 5070 Laptop GPU | 2.448 |
| E3_arcface_ssl:simclr_f1.0_s2 | E3 label efficiency | NVIDIA GeForce RTX 5070 Laptop GPU | 2.350 |
| E3_arcface_imagenet_f0.1_s0 | E3 label efficiency | NVIDIA GeForce RTX 5070 Laptop GPU | 0.217 |
| E3_arcface_imagenet_f0.1_s1 | E3 label efficiency | NVIDIA GeForce RTX 5070 Laptop GPU | 0.277 |
| E3_arcface_imagenet_f0.1_s2 | E3 label efficiency | NVIDIA GeForce RTX 5070 Laptop GPU | 0.304 |
| E3_arcface_imagenet_f1.0_s0 | E3 label efficiency | NVIDIA GeForce RTX 5070 Laptop GPU | 1.279 |
| E3_arcface_imagenet_f0.1_s0 | E3 label efficiency | NVIDIA GeForce RTX 5070 Laptop GPU | 1.048 |
| E3_arcface_imagenet_f0.1_s1 | E3 label efficiency | NVIDIA GeForce RTX 5070 Laptop GPU | 1.075 |
| E3_arcface_imagenet_f0.1_s2 | E3 label efficiency | NVIDIA GeForce RTX 5070 Laptop GPU | 1.065 |
| E3_arcface_imagenet_f1.0_s0 | E3 label efficiency | NVIDIA GeForce RTX 5070 Laptop GPU | 0.281 |
| E3_arcface_imagenet_f0.1_s0 | E3 label efficiency | NVIDIA GeForce RTX 5070 Laptop GPU | 0.108 |
| E3_arcface_imagenet_f0.1_s0 | E3 label efficiency | NVIDIA GeForce RTX 5070 Laptop GPU | 2.245 |
| E3_arcface_imagenet_f0.1_s1 | E3 label efficiency | NVIDIA GeForce RTX 5070 Laptop GPU | 2.056 |
| E3_arcface_imagenet_f0.1_s2 | E3 label efficiency | NVIDIA GeForce RTX 5070 Laptop GPU | 2.104 |
| E3_arcface_imagenet_f1.0_s0 | E3 label efficiency | NVIDIA GeForce RTX 5070 Laptop GPU | 3.797 |
| E3_arcface_imagenet_f1.0_s1 | E3 label efficiency | NVIDIA GeForce RTX 5070 Laptop GPU | 3.368 |
| E3_arcface_imagenet_f1.0_s2 | E3 label efficiency | NVIDIA GeForce RTX 5070 Laptop GPU | 3.464 |
| E3_arcface_ssl:simclr_f0.1_s0 | E3 label efficiency | NVIDIA GeForce RTX 5070 Laptop GPU | 2.364 |
| E3_arcface_ssl:simclr_f0.1_s1 | E3 label efficiency | NVIDIA GeForce RTX 5070 Laptop GPU | 2.428 |
| E3_arcface_ssl:simclr_f0.1_s2 | E3 label efficiency | NVIDIA GeForce RTX 5070 Laptop GPU | 2.361 |
| E3_arcface_ssl:simclr_f1.0_s0 | E3 label efficiency | NVIDIA GeForce RTX 5070 Laptop GPU | 3.820 |
| E3_arcface_ssl:simclr_f1.0_s1 | E3 label efficiency | NVIDIA GeForce RTX 5070 Laptop GPU | 3.548 |
| E3_arcface_ssl:simclr_f1.0_s2 | E3 label efficiency | NVIDIA GeForce RTX 5070 Laptop GPU | 3.687 |
| E5_simclr_frozen_bn_e100_s0 | E5 frozen BatchNorm | NVIDIA GeForce RTX 5070 Laptop GPU | 0.020 |
| E5_simclr_frozen_bn_e100_s0 | E5 frozen BatchNorm | NVIDIA GeForce RTX 5070 Laptop GPU | 0.135 |
| E5_simclr_frozen_bn_e100_s0 | E5 frozen BatchNorm | NVIDIA GeForce RTX 5070 Laptop GPU | 4.141 |
| E5_simclr_frozen_bn_e20_s0 | E5 frozen BatchNorm | NVIDIA GeForce RTX 5070 Laptop GPU | 7.333 |
| B1_supervised | baseline B1 | NVIDIA GeForce RTX 5070 Laptop GPU | 4.470 |
| ssl_simclr | E1 pretraining | NVIDIA GeForce RTX 5070 Laptop GPU | 33.378 |
| ssl_simsiam | E1 pretraining | NVIDIA GeForce RTX 5070 Laptop GPU | 33.309 |
| E2_contrastive_imagenet_s0 | E2 metric learning | NVIDIA GeForce RTX 5070 Laptop GPU | 3.657 |
| E2_contrastive_imagenet_s1 | E2 metric learning | NVIDIA GeForce RTX 5070 Laptop GPU | 3.702 |
| E2_contrastive_imagenet_s2 | E2 metric learning | NVIDIA GeForce RTX 5070 Laptop GPU | 3.594 |
| E2_contrastive_ssl:simclr_s0 | E2 metric learning | NVIDIA GeForce RTX 5070 Laptop GPU | 3.591 |
| E2_contrastive_ssl:simclr_s1 | E2 metric learning | NVIDIA GeForce RTX 5070 Laptop GPU | 3.643 |
| E2_contrastive_ssl:simclr_s2 | E2 metric learning | NVIDIA GeForce RTX 5070 Laptop GPU | 3.644 |
| E2_arcface_imagenet_s0 | E2 metric learning | NVIDIA GeForce RTX 5070 Laptop GPU | 3.591 |
| E2_arcface_imagenet_s1 | E2 metric learning | NVIDIA GeForce RTX 5070 Laptop GPU | 3.430 |
| E2_arcface_imagenet_s2 | E2 metric learning | NVIDIA GeForce RTX 5070 Laptop GPU | 3.518 |
| E2_arcface_ssl:simclr_s0 | E2 metric learning | NVIDIA GeForce RTX 5070 Laptop GPU | 3.634 |
| E2_arcface_ssl:simclr_s1 | E2 metric learning | NVIDIA GeForce RTX 5070 Laptop GPU | 3.594 |
| E2_arcface_ssl:simclr_s2 | E2 metric learning | NVIDIA GeForce RTX 5070 Laptop GPU | 3.483 |
| E3_arcface_imagenet_f0.1_s0 | E3 label efficiency | NVIDIA GeForce RTX 5070 Laptop GPU | 1.804 |
| E3_arcface_imagenet_f0.1_s1 | E3 label efficiency | NVIDIA GeForce RTX 5070 Laptop GPU | 2.068 |
| E3_arcface_imagenet_f0.1_s2 | E3 label efficiency | NVIDIA GeForce RTX 5070 Laptop GPU | 2.137 |
| E3_arcface_imagenet_f1.0_s0 | E3 label efficiency | NVIDIA GeForce RTX 5070 Laptop GPU | 3.855 |
| E3_arcface_imagenet_f1.0_s1 | E3 label efficiency | NVIDIA GeForce RTX 5070 Laptop GPU | 3.399 |
| E3_arcface_imagenet_f1.0_s2 | E3 label efficiency | NVIDIA GeForce RTX 5070 Laptop GPU | 3.495 |
| E3_arcface_ssl:simclr_f0.1_s0 | E3 label efficiency | NVIDIA GeForce RTX 5070 Laptop GPU | 2.359 |
| E3_arcface_ssl:simclr_f0.1_s1 | E3 label efficiency | NVIDIA GeForce RTX 5070 Laptop GPU | 2.372 |
| E3_arcface_ssl:simclr_f0.1_s2 | E3 label efficiency | NVIDIA GeForce RTX 5070 Laptop GPU | 2.374 |
| E3_arcface_ssl:simclr_f1.0_s0 | E3 label efficiency | NVIDIA GeForce RTX 5070 Laptop GPU | 3.888 |
| E3_arcface_ssl:simclr_f1.0_s1 | E3 label efficiency | NVIDIA GeForce RTX 5070 Laptop GPU | 3.598 |
| E3_arcface_ssl:simclr_f1.0_s2 | E3 label efficiency | NVIDIA GeForce RTX 5070 Laptop GPU | 3.487 |
| E5_simclr_frozen_bn_e100_s0 | E5 frozen BatchNorm | NVIDIA GeForce RTX 5070 Laptop GPU | 32.889 |
