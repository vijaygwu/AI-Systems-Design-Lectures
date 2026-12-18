# Fact-check log: notes 06–10 (checked 2026-12-18)

Book = Huyen, *Designing ML Systems* (2022). Where the book itself could not be fetched (O'Reilly 403), claims were checked against Huyen's blog posts that the chapters grew out of, or against the primary source she cites.

## 08 Continual learning and testing in production (highest risk)

| Claim | Verdict | Source |
|---|---|---|
| Micro-batches of 512/1,024; catastrophic forgetting | OK | https://huyenchip.com/2020/12/27/real-time-machine-learning.html |
| Stateless vs stateful definitions; 90x data per run arithmetic | OK | https://huyenchip.com/2022/01/02/real-time-machine-learning-challenges-and-solutions.html |
| Grubhub stateless→stateful daily training: "cut compute sharply, improved purchase-through rate" | fixed: now 45× compute cut, +20% purchase-through rate (not revenue), credited to faster drift response | https://arxiv.org/abs/2107.07106 (Egg, RecSys '21: Table 1 daily retraining +20.3% PTR vs no retraining, weekly +2.5%; Sec 5 A/B "+20% increase over baseline PTR and 45x cost decrease") |
| Data iteration vs model iteration; architecture change needs retrain | OK | Huyen blog 2022 |
| Chinese e-commerce sites early adopters for Singles' Day | softened: Huyen says CL more common in China; Alibaba bought data Artisans (Flink) Jan 2019 | https://techcrunch.com/2019/01/08/alibaba-data-artisans ; Huyen 2020 blog |
| TikTok adapts "within minutes" | softened to "learns preferences quickly, within a session" | Huyen 2020 blog ("learn your preferences quickly") |
| Tay (2016) offensive within a day | OK | widely reported (taken down ~16 h after 23 Mar 2016 launch) |
| Fraud eval arithmetic 10,000/2,000 = 5 h | OK | recomputed |
| Hoeffding trees; StandardScaler.partial_fit | OK | scikit-learn docs |
| Four stages (names) | OK | Huyen 2022 blog |
| Stage 2 model store; "many companies stop here" | OK | Huyen 2022 blog ("most companies with somewhat mature ML infra are in this stage") |
| Stage 3 lineage | OK | Huyen 2022 blog |
| Four triggers incl. volume-based | OK (book lists four; the 2022 blog lists three without volume) — not re-verified against book text | Huyen 2022 blog; book from memory |
| Freshness table arithmetic 5%, 1% | OK (labelled made-up) | recomputed |
| He et al. 2014 Facebook freshness | fixed/sharpened: daily vs weekly training cut NE ~1%; concluded daily retraining worth it | https://quinonero.net/Publications/predicting-clicks-facebook.pdf (Sec 3.2) |
| Model vs data iteration arithmetic 156, 33 | OK | recomputed |
| Backtests; five test-in-production methods | OK | Huyen |
| A/B sample size formula and n ≈ 31,200 | OK | recomputed: 7.84 × 0.099475 / 0.000025 = 31,195 |
| Canary steps; name origin | OK | general |
| Team-draft interleaving description | OK | Netflix blog; Radlinski et al. 2008 |
| Netflix "about two orders of magnitude" | fixed: ">100× fewer users than their most sensitive A/B metric to reach 95% power, in simulations" | https://netflixtechblog.com/interleaving-in-online-experiments-at-netflix-a04ee392ec55 (Parks, Aurisset, Ramm, 29 Nov 2017) |
| ε-greedy arithmetic 0.95/0.05, 5.475% vs 5.25% | OK | recomputed |
| Bandits stateful; contextual bandits | OK | Huyen 2022 blog |
| Refs: Kohavi/Tang/Xu 2020; Li et al. WWW 2010; He et al. ADKDD'14; chapter title | OK | — |

Claims checked: 26

## 06 Deployment and prediction service

| Claim | Verdict | Source |
|---|---|---|
| Uber thousands of models; Booking.com ~150 (2019) | OK | Bernardi et al., KDD 2019 "150 Successful ML Models" |
| Algorithmia 2021: 41% of large companies >100 models | OK | Huyen ch. 7 citing Algorithmia 2021 |
| 2015 Etsy 50/day, Netflix 1000s/day, Amazon "roughly every 11 seconds" | fixed to "about every 11.7 seconds" | https://www.infoq.com/news/2014/03/etsy-deploy-50-times-a-day ; Huyen ch. 7 |
| Weibo 10-minute updates; Alibaba/ByteDance similar | OK | Huyen 2020 blog / ch. 7 |
| 2019 Stack Overflow survey >half at ≥100-employee companies | OK | Huyen ch. 7 |
| Grubhub 2020: 31M users, 622k daily orders, ~2% | OK | recomputed (2.006%) |
| Uber/Weibo Flink unification | OK | Huyen ch. 7 |
| 168 compression projects (Apr 2022) | OK (as slide/book) | slide |
| Low-rank arithmetic 131,072, 8× | OK | recomputed |
| SqueezeNet 50× fewer params | OK | Iandola et al. 2016 |
| MobileNets cost formulas, 115,605,504 / 13,296,640 ≈ 8.7; params 589,824 → 67,840 | OK | recomputed; Howard et al. 2017 |
| DistilBERT 40% smaller, 60% faster, 97% | OK | arXiv:1910.01108 |
| Distillation "three reasons" (only two listed) | fixed to "two reasons" | slide text / Huyen |
| Magnitude pruning example | OK | recomputed |
| Liu et al. 2019; Zhu & Gupta 2017; Hooker et al. 2019 | OK | — |
| Quantization size table | OK | recomputed |
| Xnor.ai–Apple 2020 ~$200M (reported) | OK | GeekWire, Jan 2020 |
| Affine int8 worked example (s=0.01, z=100, q=142, err 0.0037) | OK | recomputed |
| Mixed precision, bfloat16 | OK | — |
| TPU TF-first, PyTorch later; scalar/vector/tensor primitives | OK | Huyen ch. 7 |
| autoTVM cost model; cuDNN benchmark only convs | OK | Chen et al. 2018 |
| WASM 45% (Firefox) / 55% (Chrome) slower | OK | Jangda et al., USENIX ATC 2019 |
| Reference list | OK | — |

Claims checked: 23

## 07 Distribution shifts and monitoring

| Claim | Verdict | Source |
|---|---|---|
| Papasian & Underwood: "96 ML pipeline failures at Google over 15 years", 60 not ML | fixed wording: 96 failures of one large ML pipeline over nearly 15 years | https://www.usenix.org/conference/opml20/presentation/papasian |
| Chia et al. 2021 popularity buckets; toy table 18/2 = 9× | OK | recomputed |
| TikTok random pool; Schnabel et al. | OK | Huyen ch. 8 |
| Covariate/label/concept definitions and table | OK | — |
| Importance weights 0.571, 2.0, 0.40 | OK | recomputed |
| Label-shift prior-odds correction 0.474 → 0.32 | OK | recomputed |
| SF apartment $2M → $1.5M; credit score 300–850 → 250–900 | OK | Huyen ch. 8 examples |
| BBSE Lipton et al. ICML 2018 | OK | — |
| TFDV summary statistics as of Oct 2021 | OK | Huyen ch. 8 |
| KS table, D=0.4, threshold 0.86; n=10,000 threshold 0.019 | OK | recomputed |
| 100 tests: 5 false alarms, 0.994, 120/day, Bonferroni 0.0005 | OK | recomputed |
| Uptime 4.32 / 4.38 / 43.2 min; EC2 region vs instance SLA | OK | recomputed |
| Badoo 20B events/day (2019); log market $2.3B (2021) → $4.1B (2026) | OK | Huyen ch. 8 (MarketsandMarkets) |
| Telemetry etymology | OK | — |
| Cinà et al. 2023 ACM CSUR 55(13s) 1–39 | OK | — |
| Other refs | OK | — |

Claims checked: 16

## 09 Infrastructure and MLOps

| Claim | Verdict | Source |
|---|---|---|
| Utilization arithmetic 30% | OK | recomputed |
| AWS vCPU ≈ hyperthread | OK | AWS docs |
| X1e 128 vCPU, ~4 TB | OK | slide/book; AWS |
| Synergy 2020: cloud +35%, data centers −6% | OK | Synergy Research, Mar 2021 |
| Gartner 2019: 81% multicloud | OK | Gartner 2019 |
| Netflix Papermill/Commuter; nbdev | OK | Netflix tech blog 2018 |
| Dev-cost arithmetic $360 / $88 | OK | recomputed |
| SLURM --time = wall-clock limit, --begin for start, 16,384 MB | OK | sbatch man page |
| "error copied from the textbook" (SLURM comment) | removed attribution (could not verify the book's text online) | — |
| Airflow released 2014; config as code | OK | — |
| Airflow imports (bash, docker provider) | OK | Airflow docs |
| "Newer Airflow versions rename schedule_interval" | fixed: renamed in 2.4, removed in 3.0 (22 Apr 2025) | https://airflow.apache.org/docs/apache-airflow/3.0.0/release_notes.html |
| "describes Airflow 1.x as of 2021–2022" (Airflow 2.0 shipped Dec 2020) | fixed: "reflects Airflow as of about 2021–2022" | Airflow release notes |
| Airflow 2.3 (2022) dynamic task mapping | OK | Airflow docs |
| Argo coin-flip YAML; step semantics | OK | Argo Workflows examples |
| Prefect founder early Airflow contributor | OK | — |
| Metaflow from Netflix; @conda/@pypi/@batch/@kubernetes; merge_artifacts(exclude=); --environment=conda | OK | https://docs.metaflow.org/ |
| "NumPy 0.9.8 does not exist" | fixed: it is a 2006 pre-1.0 release, unusable with modern Python | https://www.python.org/pipermail/python-list/2006-May/381336.html |
| Model store contents; MLflow; Stitch Fix | OK | Huyen ch. 10; Stitch Fix blog 2022 |
| Amundsen (Lyft), DataHub (LinkedIn), Feast, Tecton | OK | — |
| Krawczyk ex-Stitch Fix | OK | — |
| Build vs buy arithmetic 600k vs 500k; "year of delay" vs six-month build | fixed to "six months of delay" | recomputed |
| Burns et al. 2016 ACM Queue 14(1) | OK | — |

Claims checked: 23

## 10 Ethics and responsible AI

| Claim | Verdict | Source |
|---|---|---|
| Booking.com 2020 filters case, ~200 filters | OK | Huyen ch. 11 |
| Backup worked example 220 ms | OK | recomputed |
| Brooks paraphrase; grumpy unicorns; Netflix full-cycle developers | OK (as slide/book; hedged in text) | slide; Netflix tech blog 2018 |
| Strava Nov 2017, 1B activities, 2015–Sep 2017, 27B km; Jan 2018 exposure | OK | README corrections; Strava 2017 |
| Mitchell et al. FAT* 2019 220–229; quote; sections | OK | arXiv:1810.03993 |
| FGSM arithmetic 1.0; Goodfellow 2015; GANs 2014 | OK | recomputed |
| Bing market-value figure | OK (already flagged unchecked in text) | — |
| MD3 Sethi & Kantardzic 2017 | OK | — |
| Alibaba Cloud attack counts (Iansiti & Lakhani) | OK (as book) | slide |
| Equifax: Sept 2017, 147.9M, ~$1.8M exec sales, Smith CEO 2005, retired | OK | slide; FTC/GAO |
| Balkin information fiduciaries; preemption | OK | Balkin & Zittrain, The Atlantic 2016 |
| Blueprint Oct 2022, non-binding, withdrawn Jan 2025 | OK | README |
| EO 13960 nine principles | OK | 85 FR 78939 |
| EO 14110 revoked 2025-01-20; EO 14179 2025-01-23 | OK | given as verified |
| New: EO 14365 (11 Dec 2025) on state AI laws, after July 2025 AI Action Plan | added | https://www.federalregister.gov/documents/2025/12/16/2025-23092/ensuring-a-national-policy-framework-for-artificial-intelligence |
| NIST AI RMF 1.0 Jan 2023, four functions; SP 1270 | OK | NIST |
| AI Act Reg 2024/1689, in force Aug 2024; four tiers; vehicles via type-approval | OK | EUR-Lex |
| Art. 99 fines €35M/7%, €15M/3%, €7.5M/1%; SME lower | OK; added SMC extension from Omnibus | Reg 2024/1689; Reg 2026/1744 Art 99(6a) |
| Fine worked example €140M, €1.4M | OK | recomputed |
| Timeline + "Digital Omnibus proposed" | fixed: Reg (EU) 2026/1744 in force 27 Jul 2026; Annex III from 2 Dec 2027, Annex I from 2 Aug 2028; new bans from 2 Dec 2026; AI-literacy softened | https://artificialintelligenceact.eu/ai-act-explorer/digital-omnibus/ |
| China algorithm registry, deep synthesis, 2023 GenAI measures quote | OK | CAC 2023 interim measures Art 7 |
| "China has added rules since" | added example: AI-content labeling from 1 Sep 2025 | https://www.chinalawtranslate.com/en/ai-labeling/ |
| Tamkin et al.: 70 scenarios, 9×3×5×70 = 9,450, baseline 60-yo white male, Claude 2.0 results | OK | arXiv:2312.03689 |
| Logistic 0.73 | OK | recomputed |
| Constitutional AI phases | OK | arXiv:2212.08073 |
| Summary "phasing in 2025 to 2027" | fixed to 2025–2028 | as above |

Claims checked: 26
