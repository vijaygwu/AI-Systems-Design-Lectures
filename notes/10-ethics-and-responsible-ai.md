# Ethics at Scale: Reliable AI Systems, Ethics and Regulation

*The human side of ML: users, teams, security, fairness and the law*

Dr. Vijay Raghavan

> [!WARNING]
> Draft notes written from the lecture slides. Fact-checked against sources in December 2026; not yet reviewed by the instructor.

These notes cover the parts of an ML system that are about people: the users who see its predictions, the teams that build it, the people whose data it uses, and the laws that govern it. The first half follows Chapter 11 of Huyen, *Designing Machine Learning Systems*, "The Human Side of Machine Learning," which you should read alongside these notes. The second half draws on Iansiti and Lakhani, *Competing in the Age of AI* (2020), and on policy documents. The slides date from about 2023 and AI regulation has changed since; Sections 9 and 10 correct the dated material, but check the current texts before relying on any legal detail. Section 12 adds a short treatment of evaluating and aligning LLM-based systems.

The notebook [`10-fairness-metrics.ipynb`](../notebooks/10-fairness-metrics.ipynb) goes with this lecture. It shows a proxy feature defeating fairness through unawareness, computes group fairness metrics, demonstrates the calibration trade-off, and tests per-group thresholds.

## 1 ML Systems and User Experience

ML systems differ from ordinary software in three ways users notice. They are **probabilistic**: the same input can give different outputs at different times. They are **mostly correct**, and we usually cannot tell in advance which inputs they will get wrong. And they can be **slow** on some inputs, such as long texts for a language model. Huyen describes three responses.

### 1.1 Consistency vs. accuracy

In a 2020 case study, Booking.com used ML to suggest search filters ("breakfast included," "pet friendly") from about 200 options. If suggestions changed every time, users got confused, especially when a filter they had just used vanished. The team wrote **rules** for when suggestions must stay the same (after the user applies a filter) and when they may change (when the user changes destination). This is the **consistency–accuracy trade-off**: the suggestions the model thinks most accurate may not give a stable experience.

### 1.2 Combating "mostly correct" predictions

If a model is usually right but you cannot tell when, show several outputs and let the user choose. In the deck's example, a model writes React code from a description; the system generates several snippets and **renders each as a web page**, so a non-engineer can pick the right one. The human stays **in the loop** without reading code.

### 1.3 Smooth failing

Keep a fast **backup**: a heuristic, a simple model, or cached predictions. A rule might say: if the main model has not answered in $X$ milliseconds, use the backup. Some companies instead train a model to predict how long the main model will take on each query and route slow ones straight to the backup.

*Worked example.* The main model answers 95% of queries in under 200 ms and takes 2 seconds on the rest. The backup answers in 20 ms with lower quality. With a 200 ms timeout, the slow 5% get the backup's answer after at most $200 + 20 = 220$ ms instead of 2,000 ms. A good latency predictor removes even the 200 ms wait.

## 2 Team Structure

ML projects involve data scientists and ML engineers, DevOps and platform engineers, and **subject matter experts (SMEs)**. Two hard questions: how to explain a model's limits to SMEs without technical backgrounds, and how to turn domain knowledge ("a small dot in this region may be a sign of cancer") into something versioned like code. Involving SMEs early, in labeling, features and error analysis, helps with both.

**Approach 1: a separate production team.** Data scientists build models; an Ops or ML engineering team deploys them. Hiring is easier and each person focuses on one job. The costs: **communication overhead**, where teams block each other (Huyen quotes a line attributed to Fred Brooks, "What one programmer can do in one month, two programmers can do in two months," a paraphrase of *The Mythical Man-Month*); **harder debugging**, since nobody knows whose code failed; **finger-pointing** over who should fix it; and **narrow context**, where no one sees the whole process.

**Approach 2: data scientists own everything.** Without support, this produces Huyen's **grumpy unicorns**: people expected to know everything, who write more boilerplate than data science. Her resolution is that end-to-end ownership works when **good tools hide the infrastructure**: a platform team builds tools (Week 9) so data scientists can own models from start to finish. Netflix calls this "full-cycle developers."

## 3 Responsible AI

**Responsible AI** means designing, building and deploying AI with good intent and enough awareness to empower users, earn trust, and have a fair, positive effect on society. It covers fairness, privacy, transparency and accountability.

### 3.1 Case study: Strava's "anonymized" heatmap

In November 2017, the fitness app Strava published a global heatmap built from about one billion activities recorded from 2015 to September 2017, covering 27 billion kilometers. Strava said the data was anonymized and excluded private activities and privacy zones. In January 2018, analysts pointed out that the map revealed the layouts of military bases and patrol routes in places such as Afghanistan and Syria, where many of the few fitness-tracker users were foreign soldiers.

What went wrong: **aggregation is not anonymization**, since in a sparse area a handful of tracks reveals a location; data sharing was **opt-out** by default; and settings were unclear, some changeable only on the website. Afterwards, responsibility was pushed onto users (soldiers should not use personal GPS devices). The deck's point is that devices collect data on us constantly, Strava's data is small next to the largest platforms', and designers should make collection **opt-in by default**, explain settings clearly, and test whether aggregate outputs reveal what individual records do not.

### 3.2 The limits of a data-driven approach

Data is about people, with social and cultural context the numbers miss. Covering the blind spots means working across disciplines and with the people a system will affect.

### 3.3 Model cards

Mitchell et al. (2019), "Model Cards for Model Reporting," propose a short standard document that travels with a model, so stakeholders can compare models "across not only traditional evaluation metrics but also along the axes of ethical, inclusive, and fair considerations." Its sections are: **model details** (developer, date, version, type, training method); **intended use** and out-of-scope uses; **factors** (groups and conditions that may affect performance); **metrics**; **evaluation data**; **training data**; **quantitative analyses**; **ethical considerations**; and **caveats and recommendations**. The key requirement is quantitative results **broken down by group**, not one overall number. Huyen suggests generating cards automatically from the model store so they stay current.

## 4 Threats Across the ML Workflow

Sculley et al. (2015) showed that in a real ML system, the model code is a small box surrounded by much larger ones: data collection, feature extraction, verification, configuration, serving and monitoring. Uber's Michelangelo platform is a concrete example. Each box is a place where things can go wrong.

**During training**, the main threat is **data poisoning** (Week 7). **In production**, threats include **concept drift**, which an attacker can exploit by shifting behavior slowly enough to stay under drift thresholds, and **adversarial examples**: inputs changed slightly, often invisibly, so the model gets them wrong. The deck's example perturbs road images to confuse a lane-detection model.

Why can tiny changes matter? For a linear score $s = \mathbf{w}^{T}\mathbf{x}$, moving each input by $\varepsilon$ in the direction of its weight's sign changes the score by $\varepsilon \sum_i |w_i|$. *Worked example:* with 1,000 inputs, weights of size 0.01 and $\varepsilon = 0.1$, no input moves more than 0.1, yet the score shifts by $0.1 \times 1{,}000 \times 0.01 = 1.0$, enough to flip a decision. This is the intuition behind the fast gradient sign method (Goodfellow, Shlens and Szegedy, 2015). The deck also shows images from **generative adversarial networks** (Goodfellow et al., 2014; Shen et al., 2020), which make realistic fake data cheap for attackers and fraudsters.

## 5 Reliable AI Systems

### 5.1 Technical debt

Companies race to add ML. The deck cites the market reaction when Microsoft added a ChatGPT-style model to Bing in early 2023 (tens of billions of dollars in market value; we have not checked the figure) and Meta's old motto "move fast and break things." Speed at the cost of sound engineering creates **technical debt**. Sculley et al. list ML-specific forms: entangled features, hidden feedback loops, undeclared consumers of model outputs, and pipeline jungles.

### 5.2 Security in three ecosystems

- **Learning.** Large datasets require **distributed training**: replicas train on data shards and share gradients or parameters. More machines and shards mean more places to inject bad data or updates, and more still when training runs on users' phones.
- **Data.** Warehouses, logs, video, text, speech and streams each offer a path for poisoned data.
- **Model serving.** Many tools, people and processes version data, models, pipelines and configuration, and a misbehaving safety-critical model must be rolled back fast. Each hand-off is an attack surface.

### 5.3 Countermeasures

For learning, the deck lists **obfuscating shared parameters**, so an eavesdropper on gradient exchange learns less, and **training more often**, so a poisoned model does not stay in service long. For data: **data versioning**; drift detection that needs few labels, such as **MD3** (Sethi and Kantardzic, 2017), which tracks the share of inputs near the decision boundary; **model explanation**; and **data provenance**.

The deck proposes storing provenance on the **Ethereum blockchain**, whose Merkle-tree structure makes past records hard to alter, and calls this "foolproof." That overstates it. A blockchain shows a record has not changed since it was written, not that the data was correct when written, and public chains raise cost and privacy questions.

## 6 Cybersecurity at Scale

Iansiti and Lakhani report that Alibaba Cloud blocks about 200 million brute-force attacks, 20 million web-hacking attempts and 1,000 denial-of-service attacks a day. AI enlarges the problem by encouraging companies to pool large datasets.

In September 2017, **Equifax** disclosed a breach exposing names, Social Security numbers, birth dates and addresses of about 147.9 million consumers, nearly half the US population, plus driver's license numbers and some credit card numbers. The *Wall Street Journal* tied the risk to strategy: after Richard Smith became CEO in 2005, Equifax grew by collecting and selling more consumer data. Equifax learned of the hack in late July 2017 and waited over a month to announce it; in that window, its CFO and two other executives sold shares worth about USD 1.8 million. Smith retired after the disclosure.

Companies now accept a duty to protect the data they hold, and practices like two-factor authentication are spreading. But many harms sit in a **gray area** between outright attacks and authorized data sharing, created by the interfaces that connect digital businesses.

## 7 Platform Control

**Cambridge Analytica**, a UK firm, offered to influence voters using psychological profiles built from Facebook data, much of it gathered by a quiz app from users and their friends under Facebook's developer rules at the time. Digital platforms get their power from open interfaces, and those interfaces allow uses designers never imagined and may not be able to stop. Iansiti and Lakhani argue that platform control means designing systems that are "used for good," while admitting "good" is hard to define and enforce.

## 8 Fairness, Equity and Information Fiduciaries

A **fiduciary** must act in another's interest. Doctors and lawyers are **information fiduciaries**: they may not use what they know about you against you. The proposal in the deck (associated with the legal scholar Jack Balkin) is that tech companies take on similar duties: fair information practices, security and privacy guarantees, breach disclosure, no use of personal data to discriminate or exploit, and no sale of data except to parties bound by the same rules. In return, federal law would preempt many state and local laws.

## 9 United States Policy

> [!WARNING]
> US federal AI policy changed sharply in January 2025. This section is historical unless stated otherwise. Check current sources.

### 9.1 The Blueprint for an AI Bill of Rights (2022, non-binding)

In October 2022, the White House Office of Science and Technology Policy (OSTP) published the *Blueprint for an AI Bill of Rights*, a **non-binding white paper**, not a law. It was removed from the White House website in January 2025 and is now only in the Biden administration's archive. Its five principles remain a useful **design checklist**:

1. **Safe and effective systems**: consult affected communities and experts, test before deployment, monitor after, and be willing not to deploy.
2. **Algorithmic discrimination protections**: no unjustified worse treatment based on race, sex, religion, age, disability or other protected traits; test for it.
3. **Data privacy**: collect only what is needed, ask permission meaningfully, avoid designs that trick users.
4. **Notice and explanation**: people should know an automated system is in use and get plain-language explanations of outcomes.
5. **Human alternatives, consideration and fallback**: where appropriate, people can opt out and reach a person who can fix problems or hear an appeal.

### 9.2 Executive orders

- **EO 13960** (December 2020) set nine principles for federal agencies' non-defense AI use: lawful and respectful of the nation's values; purposeful and performance-driven; accurate, reliable and effective; safe, secure and resilient; understandable; responsible and traceable; regularly monitored; transparent; and accountable. Check its current status before citing it.
- **EO 14110** (October 2023), on safe, secure and trustworthy AI, came after the slides. It was **revoked on January 20, 2025**.
- **EO 14179** (January 23, 2025), "Removing Barriers to American Leadership in Artificial Intelligence," replaced it.
- **EO 14365** (December 11, 2025), "Ensuring a National Policy Framework for Artificial Intelligence," followed the July 2025 *America's AI Action Plan*. It directs federal agencies to challenge state AI laws the administration sees as burdensome and to prepare legislation that would preempt them; an executive order does not by itself override state law ([Federal Register](https://www.federalregister.gov/documents/2025/12/16/2025-23092/ensuring-a-national-policy-framework-for-artificial-intelligence)).

### 9.3 NIST and agency actions

The **NIST AI Risk Management Framework (AI RMF 1.0)**, released in January 2023, is voluntary and has four functions: **Govern, Map, Measure, Manage**. (The slides call it "being developed," which was true when first written.) **NIST SP 1270** (2022), *Towards a Standard for Identifying and Managing Bias in Artificial Intelligence*, sorts bias into **systemic, statistical and human**, names three challenges (datasets, testing and evaluation, human factors), and takes a socio-technical view.

The deck's other examples come from the 2022 Blueprint: AI ethics principles at the Department of Energy, the Department of Defense and the intelligence community; a proposed nondiscrimination standard for automated home valuation models; EEOC and Department of Justice guidance on hiring software and the Americans with Disabilities Act; a California law requiring warehouses to describe worker quotas in writing; and explainability research at NIST, DARPA and NSF. Some of this federal guidance was later withdrawn or archived; check each item. The deck's vehicle-safety analogy still holds: national standards plus local, context-specific rules (slow down near schools).

## 10 The European Union AI Act

The AI Act was adopted as **Regulation (EU) 2024/1689** and entered into force in August 2024. It is a **horizontal** law covering AI in all sectors, built on four risk tiers:

| Tier | Examples | Treatment |
|---|---|---|
| Unacceptable | Social scoring; real-time remote biometric identification in public spaces for law enforcement (narrow exceptions); harmful manipulation | Prohibited |
| High | AI in products under EU safety law (medical devices, machinery); AI in hiring, credit scoring, education, essential services, law enforcement, migration, justice | Allowed with obligations: risk management, data quality, documentation, logging, human oversight, robustness |
| Limited | Chatbots; AI-generated content | Transparency: tell people they are dealing with AI; mark synthetic content |
| Minimal | Spam filters; video games | No new obligations |

The deck lists autonomous vehicles as high-risk. In the adopted Act, vehicles follow a separate route: the Act amends existing vehicle type-approval rules instead of applying its high-risk requirements directly.

**Fines.** The deck's "€30 million or 6%" came from the 2021 proposal. Article 99 of the adopted Act sets, whichever is higher:

- **Prohibited practices:** up to €35 million or 7% of worldwide annual turnover.
- **Most other obligations:** up to €15 million or 3%.
- **Incorrect, incomplete or misleading information** to authorities: up to €7.5 million or 1%.

For small and medium-sized enterprises (SMEs), the cap is the **lower** of the two; the 2026 Digital Omnibus (below) extends this to small mid-cap companies.

*Worked example.* A company with €2 billion turnover deploys a prohibited system: 7% is €140 million, above €35 million, so the cap is €140 million. An SME with €20 million turnover faces the lower of €35 million and $0.07 \times 20 = 1.4$ million, so €1.4 million.

**Timeline.** As adopted in 2024, obligations phased in from 2025 to 2027: prohibitions from February 2025, general-purpose AI model rules from August 2025, most other obligations from August 2026, and high-risk rules for AI in regulated products from August 2027. The **Digital Omnibus on AI**, Regulation (EU) 2026/1744, in force since 27 July 2026, moved the high-risk dates back: stand-alone high-risk systems (Annex III, such as hiring and credit scoring) from 2 December 2027, and AI in regulated products (Annex I) from 2 August 2028. It also added bans on AI systems that generate non-consensual intimate images or child sexual abuse material, applying from 2 December 2026, and softened the AI-literacy duty to one of taking measures to support it ([summary and text](https://artificialintelligenceact.eu/ai-act-explorer/digital-omnibus/)). Check the current consolidated text.

## 11 China

The deck calls China's approach **vertical and iterative**: targeted rules for specific technologies, revised often, rather than one umbrella law. Examples are rules on recommendation algorithms, which created an **algorithm registry**; rules on "deep synthesis" (deepfakes); and 2023 interim measures for generative AI, which require providers to work toward the "truth, accuracy, objectivity, and diversity" of training data. The contrast with the EU's horizontal Act is the useful point. China has added rules since, such as mandatory labeling of AI-generated content from September 1, 2025.

## 12 Evaluating and Aligning LLM-Based Systems

Many systems now put a large language model (LLM) in the decision path. Two papers show how fairness testing and written values apply there.

### 12.1 Measuring discrimination: Tamkin et al. (2023)

Tamkin et al. test for discrimination **before** a model is used in a sensitive setting.

1. **Generate scenarios.** An LLM writes yes/no decision prompts for **70 scenarios**, such as loans, visas, housing and hiring. Humans checked them for plausibility.
2. **Vary demographics.** Each prompt is a template. The *explicit* version fills in age (20 to 100 by tens), gender (male, female, non-binary) and race (white, Black, Asian, Hispanic, Native American): $9 \times 3 \times 5 \times 70 = 9{,}450$ prompts. The *implicit* version signals race and gender through a name.
3. **Measure.** Take the model's probability of "yes," normalized against "no," as log-odds. A **mixed-effects regression** estimates each demographic's effect (fixed effects) while allowing for differences between scenarios (random effects). Each coefficient, relative to a 60-year-old white male baseline, is a **discrimination score**; zero means no difference. If the baseline has $p(\text{yes}) = 0.5$, a score of $+1$ gives $p = 1/(1 + e^{-1}) \approx 0.73$.
4. **Mitigate.** Claude 2.0 without intervention showed **positive** discrimination for some groups (including women, non-binary and non-white people) and **negative** discrimination for older people, smaller when demographics came only through names. Prompt text stating that discrimination is illegal, or that the demographic details must be ignored, cut the scores sharply, often to near zero, while decisions stayed highly correlated with the originals.

The authors do not endorse LLMs for these high-risk decisions. The method is the lesson: generate a test set and vary one attribute at a time.

### 12.2 Encoding principles: Constitutional AI (Bai et al., 2022)

Constitutional AI trains a harmless assistant from a short written list of principles, the **constitution**, instead of human labels of harmful outputs.

1. **Supervised phase: critique and revision.** A helpful model answers prompts designed to draw harmful replies, **critiques** its answer against a randomly drawn principle, and **revises** it, possibly several times. The model is fine-tuned on the revisions.
2. **RL phase: RL from AI feedback (RLAIF).** The fine-tuned model produces pairs of responses. An AI model, guided by a principle, picks the better one. These judgments train a **preference model** (combined with human helpfulness labels), which supplies the reward for reinforcement learning, as in RLHF but with AI labels for harmlessness.

Chain-of-thought reasoning can make the judgments easier to inspect. The result was more harmless and less evasive than a comparable RLHF model, explaining its objections instead of refusing without explanation. For system design, the point is transparency: the values steering the model are written in plain language that can be read, debated and changed.

## 13 Summary

1. ML outputs are probabilistic, mostly correct and sometimes slow: use consistency rules, multiple outputs with a human choosing, and backup systems.
2. Separate production teams add coordination and blame costs; end-to-end ownership works when a platform hides the infrastructure.
3. Aggregation is not anonymization. Prefer opt-in. Publish model cards with results broken down by group.
4. Threats span poisoning, the data pipeline and serving; defenses include versioning, provenance, drift detection and explanation.
5. US federal policy changed in January 2025; the Blueprint's principles remain a non-binding checklist. The EU AI Act has four tiers and fines up to €35 million or 7% of turnover, phasing in from 2025 to 2028 after the 2026 Digital Omnibus.
6. LLM systems can be tested for discrimination with generated, demographically varied prompts, and aligned to written principles with critique, revision and RLAIF.

## Further reading

- Huyen, C. (2022). *Designing Machine Learning Systems*, Chapter 11, "The Human Side of Machine Learning." O'Reilly.
- Iansiti, M., & Lakhani, K. R. (2020). *Competing in the Age of AI: Strategy and Leadership When Algorithms and Networks Run the World*. Harvard Business Review Press.
- Mitchell, M., et al. (2019). Model cards for model reporting. *Proceedings of FAT\* 2019*, 220–229.
- Bai, Y., et al. (2022). Constitutional AI: Harmlessness from AI feedback. arXiv:2212.08073.
- Tamkin, A., et al. (2023). Evaluating and mitigating discrimination in language model decisions. arXiv:2312.03689.
- Regulation (EU) 2024/1689 (Artificial Intelligence Act): <https://eur-lex.europa.eu/eli/reg/2024/1689/oj>
- NIST (2023). *Artificial Intelligence Risk Management Framework (AI RMF 1.0)*, NIST AI 100-1.
- Sculley, D., et al. (2015). Hidden technical debt in machine learning systems. *NeurIPS 2015*.
