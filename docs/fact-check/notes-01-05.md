# Fact-check log: notes 01–05

"Huyen" = Huyen, *Designing Machine Learning Systems* (2022), checked against the slide text where the book itself was not available. "Recomputed" = arithmetic redone by hand.

## 01-overview-of-ai-systems.md (22 claims)

| Claim | Verdict | Source |
|---|---|---|
| Samuel 1959 definition, not verbatim in paper | OK | common attribution; note already caveats |
| Mitchell 1997 definition (quote wording) | fixed (quote now verbatim) | https://www.d.umn.edu/~rmaclin/cs5751/notes/Chapter01-1PerPage.pdf |
| Mitchell book 1997, McGraw-Hill | OK | same |
| Huyen's definition of ML | OK | slide text (Week 1) / Huyen ch. 1 |
| App model 2008 vs 2020 | OK | slide text (Huyen) |
| 5,000 tickets × 2 min = 10,000 min ≈ 167 h ≈ 20 people; 20 tickets ≈ 40 min | OK (recomputed) | — |
| $86.61 per in-app purchaser, as of 2019 | OK as Huyen-reported (exact figure not found; Liftoff 2019 iOS figure is $86.72) | https://statista.com/statistics/185736/mobile-app-average-user-acquisition-cost |
| Lyft $158 per rider | softened (outside analyst estimate, Forbes May 2019, based on 2018 figures) | https://oreil.ly/VeSt4 (redirects to Forbes, Henriksen 2019) |
| Acquisition 5–25× retention cost | OK | slide text; HBR (Gallo 2014) |
| Five research-vs-production dimensions | OK | Huyen ch. 1 |
| Hinton 2020 surgeon question (90% vs 80%) | OK (per Huyen/slide; tweet not retrieved) | slide text |
| Throughput 50 → 100 qps; latency 20 → ≥100 ms | OK (recomputed) | — |
| 1B params × 4 B ≈ 4 GB | OK (recomputed) | — |
| BERT 2018; BERT-large ≈340M params ≈1.35 GB | OK | https://arxiv.org/abs/1810.04805 |
| BERT used on almost every English Google query within ~2 years (Oct 2020) | OK | https://searchengineland.com/google-bert-used-on-almost-every-english-query-342193 |
| Sculley et al. 2015 figure components | OK | NeurIPS 2015 paper (scratchpad copy) |
| CACE expansion | OK | same |
| Glue code, pipeline jungles, undeclared consumers, feedback loops, config debt | OK | same |
| Sculley et al. NeurIPS 28, pp. 2503–2511 | OK | same |
| Systems thinking definition | OK | slide text |
| Devlin et al. NAACL 2019, 4171–4186 | OK | https://aclanthology.org/N19-1423/ |
| Amershi et al. ICSE-SEIP 2019, 291–300 | OK | ICSE-SEIP proceedings |

## 02-objectives-framing-and-data.md (26 claims)

| Claim | Verdict | Source |
|---|---|---|
| 94% → 94.2% example | OK | slide text (Huyen) |
| Algorithmia 2020: ~75% of companies with models in production >5 years deploy in <30 days | OK as Huyen-reported (primary PDF not retrievable); note already hedges | slide text; https://www.sfmagazine.com/articles/2020/february/machine-learning-to-boom-in-2020 |
| Four requirements (reliability, scalability, maintainability, adaptability) | OK | Huyen ch. 2 |
| Six-stage iterative cycle | OK | Huyen ch. 2 |
| Bank example, four departments | OK | slide text |
| App-prediction framing (multiclass vs regression) | OK | slide text |
| RMSE / MAE / log loss / CE formulas | OK | standard |
| RMSE vs MAE example: MAE 22.5, RMSE √975 ≈ 31.2 | OK (recomputed) | — |
| −ln 0.9 ≈ 0.105, −ln 0.1 ≈ 2.303 (≈22×), −ln 0.7 ≈ 0.357 | OK (recomputed) | — |
| Combined-score example (0.60/0.60, 0.72/0.52, 0.48/0.68) | OK (recomputed) | — |
| Norvig quote and roles (director of search quality, then research) | OK (already "widely quoted"; exact primary source not found) | https://en.wikipedia.org/wiki/Peter_Norvig |
| Pearl "data is profoundly dumb" | OK | *The Book of Why* (2018); slide text |
| Pearl prediction | fixed (now the 2020 tweet: data-centric researchers outdated in 3–5 years, as Huyen quotes it) | slide text; Huyen ch. 2 |
| Manning on compute + data + simple algorithm | OK | slide text |
| Sutton, Bitter Lesson, 70 years, March 13 2019 | OK | http://www.incompleteideas.net/IncIdeas/BitterLesson.html |
| Rogati's AI hierarchy of needs | OK | https://hackernoon.com/the-ai-hierarchy-of-needs-18f111fcc007 |
| One Billion Word Benchmark 2013, ≈0.8B tokens | OK | https://arxiv.org/abs/1312.3005 |
| GPT-2 ≈10B tokens | softened (40 GB WebText; token count is Huyen's estimate) | https://cdn.openai.com/better-language-models/language_models_are_unsupervised_multitask_learners.pdf |
| GPT-3 dataset ≈500B tokens, trained on 300B | OK | https://arxiv.org/abs/2005.14165 |
| TIME 2023 charts; data runs out ~2026 | fixed (attributed to Epoch; added Epoch 2024 update: 2026–2032) | https://time.com/6300942/ai-progress-charts/ ; https://arxiv.org/abs/2211.04325 |
| 8 GB table, 32 MB for 4 columns = 0.4% | OK (recomputed) | — |
| "1000000" 7 bytes as text, 4 as int32 | OK | — |
| First/second/third-party data definitions | OK | Huyen ch. 3 |
| Brown et al. NeurIPS 2020 | OK | arXiv 2005.14165 |
| Chelba et al. 2013 author list | OK | arXiv 1312.3005 |
| Kleppmann 2017 chapters on data models/formats | fixed (chapters 2–4: data models, storage, encoding) | https://dataintensive.net/ |

## 03-data-engineering-and-training-data.md (27 claims)

| Claim | Verdict | Source |
|---|---|---|
| ACID definitions (isolation as reworded in README) | OK | standard |
| BigQuery/Snowflake separate storage and compute | OK | vendor docs |
| Delta Lake adds ACID to a data lake | OK | https://delta.io |
| N(N−1)/2 pairwise links | OK (recomputed) | — |
| Flink: batch is a special case of streaming | OK | https://flink.apache.org |
| Reservoir sampling attributed to "Vitter 1985, Algorithm R" | fixed (Vitter describes Algorithm R and credits it to Alan Waterman) | https://en.wikipedia.org/wiki/Reservoir_sampling ; Vitter 1985 |
| Reservoir proof and k=4 example (4/5, 4/6, expected count 4) | OK (recomputed; matches README correction) | — |
| Vitter TOMS 11(1), 37–57 | OK | https://www.bibsonomy.org/bibtex/2f84bfb9fa8054f24e45dc2d4eb06cb70/ytyoun |
| Importance sampling identity and support condition | OK | standard |
| Importance-sampling example (weights 0.3/0.9/1.8; both = 1.6) | OK (recomputed) | — |
| Weighted sampling: 25/75 → weight red 3× blue | OK (recomputed) | — |
| Dunnmon et al. 2020: one radiologist ~8 h ≈ almost a year of hand labels | softened (paper: several hours of clinician time, within a few ROC-AUC points of physician-years, beats physician-months; 8 h kept as Huyen's figure) | https://arxiv.org/abs/1903.11101 ; https://pmc.ncbi.nlm.nih.gov/articles/PMC7413132 |
| SimCLR, Chen et al. 2020 | OK | https://arxiv.org/abs/2002.05709 |
| Precision/recall/F1 definitions | OK | standard |
| Accuracy example: 99%, 98.6%, P 0.40, R 0.80, F1 ≈ 0.53 | OK (recomputed) | — |
| FPR 120/9,900 ≈ 0.012; 60% of alarms false | OK (recomputed) | — |
| AUC interpretation, 0.5 random | OK | standard |
| SMOTE, Chawla et al. 2002, JAIR 16, 321–357 | OK | https://www.jair.org/index.php/jair/article/view/10302 |
| Tomek links definition | OK | standard |
| Cost-sensitive learning, Elkan 2001 | OK (note uses its own consistent index convention) | IJCAI 2001 |
| Cui et al. effective number formula and limits | OK | https://arxiv.org/abs/1901.05555 |
| Effective-number example: ≈1,000, ≈95.2, ratio ≈10.5 | OK (recomputed) | — |
| Cui et al. CVPR 2019, 9268–9277 | OK | same |
| Focal loss formula, γ=2, α=0.25 | OK | https://arxiv.org/abs/1708.02002 |
| Focal-loss example (0.00105, 1.865, 19%, 22×, ≈1,770×) | OK (recomputed: 1,770.2) | — |
| Li et al. 2018 loss-landscape plots | OK | https://arxiv.org/abs/1712.09913 |
| Snorkel, PVLDB 11(3), 269–282 | OK | https://arxiv.org/abs/1711.10160 |

## 04-feature-engineering.md (24 claims)

| Claim | Verdict | Source |
|---|---|---|
| MNAR / MAR / MCAR definitions and examples | OK | Huyen ch. 5 |
| Min-max examples (0.25, 0.25, −0.5) | OK (recomputed) | — |
| Standardization example (mean 5, σ 2, z = 2) | OK (recomputed) | — |
| log1p of 9, 99, 9,999 ≈ 2.30, 4.61, 9.21 | OK (recomputed) | — |
| Box-Cox formula; λ=0.5 maps 1, 4, 9 → 0, 2, 4 | OK (recomputed) | standard |
| Yeo-Johnson formulas | OK | Yeo & Johnson 2000 |
| scikit-learn PowerTransformer defaults to Yeo-Johnson | OK | https://scikit-learn.org/stable/modules/generated/sklearn.preprocessing.PowerTransformer.html |
| 2^18 = 262,144 buckets | OK (recomputed) | — |
| Expected collisions k(k−1)/(2m) ≈ 1.9 for 1,000 in 2^18 | OK (recomputed) | — |
| Feature cross 3 × 4 = 12 | OK | — |
| Sinusoidal PE formula, n = 10,000 | OK | https://arxiv.org/abs/1706.03762 |
| PE(1) for d=4 ≈ (0.841, 0.540, 0.010, 1.000); PE(0) = (0,1,0,1) | OK (recomputed) | — |
| BERT learned positional embeddings | OK | arXiv 1810.04805 |
| BERT pretraining: 2.5B words Wikipedia, 800M BooksCorpus; Google 2018 | OK | arXiv 1810.04805 |
| Rolling 13 vs expanding 12.2 | OK (recomputed) | — |
| Six leakage causes incl. CT scan machine / hospital B | OK | slide text (Week 4) / Huyen ch. 5 |
| Start/end date reveal tenure | OK | — |
| SHAP on UCI Adult: Relationship largest | OK (SHAP docs: Relationship has more total impact than Capital Gain; deck states it is top) | https://shap.readthedocs.io/en/latest/example_notebooks/tabular_examples/tree_based_models/Census%20income%20classification%20with%20XGBoost.html |
| Coverage 1% / 99% positive example | OK | Huyen ch. 5 |
| Feature-engine transformer names | OK | https://feature-engine.trainindata.com |
| MACD definition | fixed (exponential moving averages, 12 and 26 periods) | https://www.investopedia.com/terms/m/macd.asp |
| Yeo & Johnson 2000, Biometrika 87(4), 954–959 | OK | Biometrika |
| Kaufman et al. 2012, TKDD 6(4), Article 15 | OK | https://dl.acm.org/doi/10.1145/2382577.2382579 |
| Zheng & Casari 2018; Vaswani et al. 2017 | OK | — |

## 05-model-development-and-evaluation.md (27 claims)

| Claim | Verdict | Source |
|---|---|---|
| BERT-vs-GBDT 5% story | OK | slide text (Week 5) |
| Collaborative filtering vs neural net story | OK | slide text |
| Ensemble 0.343 + 0.441 = 0.784 | OK (recomputed) | — |
| Bagging reduces variance; can slightly hurt kNN | OK | Breiman 1996 |
| Gradient boosting fits trees to the gradient | fixed ("negative gradient") | Friedman 2001 |
| DVC uses checksums | OK | https://dvc.org/doc |
| Checkpointing O(√n), ~one extra forward pass, n=100 → ≈20 units, ≈+33% compute | OK (recomputed) | arXiv 1604.06174 |
| Chen et al.: 1,000-layer ResNet, 48 GB → 7 GB, +30% time | OK | https://arxiv.org/abs/1604.06174 |
| OpenAI package: >10× larger models, ~20% more compute | OK (matches README correction) | https://github.com/cybertronai/gradient-checkpointing |
| torch.utils.checkpoint | OK | PyTorch docs |
| Hogwild! idea | OK | https://arxiv.org/abs/1106.5730 |
| 1,000 × 1,000 = 10^6; 100,000 vs 100 steps per epoch | OK (recomputed) | — |
| Goyal linear scaling: 0.1 × 32 = 3.2; 5-epoch warmup; 8,192 batch, 256 GPUs, 1 hour | OK | https://arxiv.org/abs/1706.02677 |
| DDP 25 MB buckets, reverse order, overlap | OK | https://arxiv.org/abs/2006.15704 |
| DDP near-linear scaling on 256 GPUs | OK | same |
| GPipe bubble (p−1)/(m+p−1): 3/7 ≈ 43%, 3/19 ≈ 16% | OK (recomputed) | https://arxiv.org/abs/1811.06965 |
| auto-sklearn separate library | OK (matches README) | https://automl.github.io/auto-sklearn |
| EfficientNet base from NAS | OK | https://arxiv.org/abs/1905.11946 |
| Baseline F1: 0.90 random, 0.947 always-positive | OK (recomputed) | — |
| Bartlett et al. 1.3M creditworthy Black and Latino applicants rejected 2008–2015 | softened (press summary figure; working paper gives 0.74–1.3M, 2009–2015) | https://news.berkeley.edu/2018/11/13/mortgage-algorithms-perpetuate-racial-bias-in-lending-study-finds/ ; https://www.nber.org/papers/w25943 |
| Ad CTR 10% vs 5%: 100,000 vs 50,000 clicks | OK (recomputed) | — |
| Guo et al. 2017 overconfidence | OK | https://arxiv.org/abs/1706.04599 |
| Platt scaling; CalibratedClassifierCV sigmoid/isotonic | OK | scikit-learn docs |
| Slice table: 96.2% overall | OK (recomputed) | — |
| Charig et al. 1986 kidney-stone numbers (81/87, 192/263, 234/270, 55/80) | OK | https://en.wikipedia.org/wiki/Simpson%27s_paradox ; BMJ 1986 |
| Hard-case shares 75% and 23% | OK (recomputed) | — |
| Reference list (Chen, Li, Goyal, Guo author lists) | OK | arXiv pages above |
