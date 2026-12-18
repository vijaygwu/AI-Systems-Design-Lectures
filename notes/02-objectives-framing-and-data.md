# Objectives, Problem Framing, and Data Fundamentals

*From business goals to loss functions, and from data sources to data models*

Dr. Vijay Raghavan

> [!WARNING]
> Draft notes written from the lecture slides. Fact-checked against sources in December 2026; not yet reviewed by the instructor.

These notes cover the second week. We start with the gap between what a business wants and what a data scientist measures, then list the requirements a production ML system must meet. Next we look at how to frame a problem as an ML task and how to choose and combine objective functions. We then weigh the "algorithms versus data" debate, and finish with the basics of data engineering: where data comes from, how it is stored, and how it is modeled. Read Chapter 2 of Huyen's *Designing Machine Learning Systems* alongside these notes, plus the first half of Chapter 3 (data sources, formats and models).

The notebook [`02-objectives-and-framing.ipynb`](../notebooks/02-objectives-and-framing.ipynb) goes with this lecture. It frames one problem as regression and as classification, compares multiclass with pair scoring when a new class appears, and sweeps the weight between two decoupled objectives.

## 1 Business Objectives and ML Objectives

### 1.1 Two ways of keeping score

Data scientists care about **ML metrics** such as accuracy, F1 score and latency, and may spend weeks raising accuracy from 94% to 94.2%. Most businesses do not care unless that moves a **business metric**, such as ad revenue or monthly active users. So tie each project to a business metric from the start: which number should it move, and by how much?

### 1.2 Linking the two

Huyen's e-commerce example shows how the link is made. Suppose your site cares about purchase-through rate, and you want to move your recommender from batch prediction (recommendations computed in advance, say nightly) to online prediction (computed when the user arrives). The argument goes:

1. Online prediction uses what the user is doing now, so its recommendations should be more relevant.
2. An experiment shows that online prediction raises the recommender's predictive accuracy by some amount, X%.
3. Historically on your site, each percentage point of recommender accuracy has come with a known increase in purchase-through rate.

Steps 2 and 3 together let you estimate the business value of the change before you build it.

Some links are easy: every extra ad click earns money and every fraud stopped saves money, which helps explain why click-through prediction and fraud detection are so common. Others are not. A model that helps customers more personally can make them spend more because they are happier, or less because their problems are solved faster.

### 1.3 Experiments decide

When reasoning cannot settle the question, run an experiment. In an **A/B test**, users are split at random into groups; each group sees a different model, and you compare a business metric between them. Many companies deploy the model that wins on the business metric, even if it loses on ML metrics.

### 1.4 Maturity

Returns grow with maturity: mature teams have faster pipelines and lower costs per model. The deck cites Algorithmia's 2020 survey: among companies that had models in production for more than five years, almost 75% could deploy a model in under 30 days. The survey is from 2020 and the numbers are illustrative; the point is that maturity makes each new model cheaper.

## 2 Requirements for ML Systems

Huyen lists four properties a production ML system should have.

### 2.1 Reliability

The system should keep doing the right thing at the right level of performance despite hardware faults, software faults and human error. For ML, "the right thing" is hard to check. The code can call `model.predict()` without error and still return wrong predictions. Without ground-truth labels, you may not know.

Traditional software usually fails loudly: a crash, a runtime error, a 404 page. ML systems can **fail silently**. Users keep using a system that is quietly wrong. If you translate a sentence into a language you do not read, you cannot tell whether the translation is wrong.

### 2.2 Scalability

An ML system can grow in **model size** (from 1 GB to 16 GB of memory), **traffic volume** (from thousands of predictions a day to millions) and **model count** (from one model to hundreds, perhaps one per region). Scaling brings two practical problems: **elastic compute**, scaling resources up at peaks and down afterwards, and **artifact management**, tracking versions of models, data and pipelines, which is easy by hand for one model and impossible for hundreds.

### 2.3 Maintainability

Document the code; version code, data and artifacts; and make models reproducible so others can build on them after the authors leave. When something breaks, people should fix it together without finger-pointing.

### 2.4 Adaptability

Data distributions and business requirements shift. The system should be able to find where it can improve and accept updates without interrupting service. Because ML systems are part code and part data, and data changes quickly, they must be able to change quickly too.

## 3 ML Development Is Iterative

The deck walks through a realistic project. You choose a metric, collect data and labels, engineer features and train models. Error analysis shows problems, so you train again. The model goes stale before release, so you retrain on new data. You deploy. The model seems to perform well, yet revenue falls. You go back to step 1 and question the metric itself.

The process is a cycle, not a line. Huyen draws it as six stages: project scoping, data engineering, ML model development, deployment, monitoring and continual learning, and business analysis, with arrows back to earlier stages at every step. Expect to loop many times.

## 4 Framing ML Problems

### 4.1 Three ingredients

An ML problem is defined by three things:

- **Inputs**: the data the model receives.
- **Outputs**: what the model produces, such as a class, a number or a ranking.
- **Objective function**: the quantity the learning process minimizes (also called the loss function or cost function). It measures how far the model's outputs are from the desired ones.

In the deck's bank example, customer requests must be routed to one of four departments: Accounting, Inventory, HR and IT. The input is the request text. The output is the department. The objective is to make the predicted department match the actual one. This is a classification problem with four classes.

### 4.2 Classification and regression

**Classification** assigns each input to one of a set of categories, such as spam or not spam. **Regression** outputs a continuous number, such as a house price.

Each can be turned into the other. Bucket house prices into ranges (under 100k dollars, 100k to 200k, 200k to 500k, and so on) and price prediction becomes classification. Have a spam model output a score between 0 and 1, then pick a threshold, and spam detection becomes regression followed by a decision.

### 4.3 Kinds of classification

- **Binary**: two classes.
- **Multiclass**: more than two classes, with each example in exactly one.
- **High-cardinality multiclass**: thousands of classes, such as diseases or product categories. **Hierarchical classification** can help: one classifier picks a broad group, and a second classifier, specific to that group, picks the subclass.
- **Multilabel**: an example can belong to several classes at once. An article can be about both tech and finance.

There are two common ways to handle multilabel problems. The first treats it like multiclass but allows several ones in the label vector. With classes [tech, entertainment, finance, politics], a multiclass label for an entertainment article is $[0, 1, 0, 0]$; a multilabel label for an entertainment-and-finance article is $[0, 1, 1, 0]$. The second trains one binary classifier per class: four models, each answering "is this article about topic $c$?".

### 4.4 Framing changes difficulty

How you frame a problem can make it much easier or much harder. Huyen's example is predicting which app a phone user will open next.

The naive framing is multiclass classification. The input is features of the user and the context (demographics, time, location, recent apps). The output is a probability for each of the $N$ apps on the phone. The trouble comes when a new app is installed. The output layer has one unit per app, so its size depends on $N$, and adding an app means retraining at least that part of the model.

A better framing is regression. The input is features of the user, the context **and one app**. The output is a single score between 0 and 1: how likely the user is to open this app now. For one user at one moment you make $N$ predictions, one per app, and rank the apps by score. A new app needs no retraining; you just feed in its features.

> [!NOTE]
> **Key idea**
>
> If the set of possible outputs changes over time, move the outputs into the inputs. Score each (context, candidate) pair instead of predicting one of a fixed list.

## 5 Objective Functions

### 5.1 Common losses

To learn, a model needs an objective function that says how bad its predictions are. In supervised learning, the loss compares the model's outputs with the true labels. The deck's formula slide is an image; the standard definitions are below. In each, $n$ is the number of examples, $y_i$ is the true value and $\hat{y}_i$ or $p_i$ is the prediction.

**Root mean squared error** (RMSE), for regression:

$$
\text{RMSE} = \sqrt{\frac{1}{n}\sum_{i=1}^{n}\left(y_i - \hat{y}_i\right)^{2}}
$$

**Mean absolute error** (MAE), for regression:

$$
\text{MAE} = \frac{1}{n}\sum_{i=1}^{n}\left|y_i - \hat{y}_i\right|
$$

**Binary log loss** (binary cross-entropy), where $y_i \in \{0, 1\}$ and $p_i$ is the predicted probability that $y_i = 1$:

$$
\text{LogLoss} = -\frac{1}{n}\sum_{i=1}^{n}\left[y_i \log p_i + (1 - y_i)\log(1 - p_i)\right]
$$

**Multiclass cross-entropy**, with $C$ classes, $y_{i,c} = 1$ if example $i$ is in class $c$ (and 0 otherwise), and $p_{i,c}$ the predicted probability of class $c$:

$$
\text{CE} = -\frac{1}{n}\sum_{i=1}^{n}\sum_{c=1}^{C} y_{i,c}\log p_{i,c}
$$

Because only the true class has $y_{i,c} = 1$, each example contributes $-\log$ of the probability the model gave to the right answer. Logs are natural logs here.

### 5.2 Worked examples

> [!NOTE]
> **Worked example: RMSE vs. MAE**
>
> Four houses have true prices (in thousands of dollars) 200, 300, 250 and 400. A model predicts 210, 290, 260 and 340. The errors $y_i - \hat{y}_i$ are $-10$, $10$, $-10$ and $60$.
>
> MAE $= (10 + 10 + 10 + 60)/4 = 22.5$.
>
> The squared errors are 100, 100, 100 and 3,600, with mean $3{,}900/4 = 975$, so RMSE $= \sqrt{975} \approx 31.2$.
>
> The single large error dominates RMSE because it is squared. Choose RMSE when large errors are especially bad; choose MAE when you want a loss that is less sensitive to outliers.

> [!NOTE]
> **Worked example: log loss and cross-entropy**
>
> A spam email ($y = 1$). If the model gives $p = 0.9$, the loss is $-\ln 0.9 \approx 0.105$. If it gives $p = 0.1$, the loss is $-\ln 0.1 \approx 2.303$, about 22 times larger. Log loss punishes confident mistakes heavily.
>
> In the bank example, a request truly belongs to Accounting and the model predicts (Accounting, Inventory, HR, IT) $= (0.7, 0.1, 0.1, 0.1)$. The cross-entropy for this example is $-\ln 0.7 \approx 0.357$. The probabilities on the wrong classes do not appear directly; they matter only through the fact that they reduce the probability left for the right one.

### 5.3 Decoupling multiple objectives

Real products often have several goals at once. The deck's example is a newsfeed ranker whose goal is to maximize engagement. You pursue it through three objectives: filter out spam, filter out unsafe content, and rank posts by how likely the user is to click.

Optimizing engagement alone leads somewhere you may not want. Extreme posts get more engagement, so the ranker learns to promote extreme content. You add a new goal: maximize engagement while limiting extreme views and misinformation. That brings two more objectives: filter out misinformation, and rank by quality. Quality and engagement can conflict. Should an engaging but low-quality post rank high or low?

**Approach 1: one model, combined loss.** Predict quality and engagement with one model trained on

$$
L = \alpha \, L_{\text{quality}} + \beta \, L_{\text{engagement}} ,
$$

where $L_{\text{quality}}$ measures the gap between predicted and true quality, and $L_{\text{engagement}}$ the gap between predicted and actual clicks. You can search over $\alpha$ and $\beta$, or use **Pareto optimization**, which studies the set of solutions where no objective can improve without another getting worse. The problem: every time you want a different balance, you must **retrain**.

**Approach 2: two models, combined scores.** Train a quality model that minimizes $L_{\text{quality}}$ and an engagement model that minimizes $L_{\text{engagement}}$. Rank posts by

$$
\text{score} = \alpha \, s_{\text{quality}} + \beta \, s_{\text{engagement}} .
$$

Now you can change $\alpha$ and $\beta$ at serving time **without retraining**. Each model can also be updated on its own schedule; spam patterns change faster than notions of quality.

> [!NOTE]
> **Worked example: tuning without retraining**
>
> Two posts, with scores scaled to $[0, 1]$. Post A has quality 0.9 and engagement 0.3. Post B has quality 0.4 and engagement 0.8.
>
> With $\alpha = \beta = 0.5$: A scores $0.45 + 0.15 = 0.60$ and B scores $0.20 + 0.40 = 0.60$, a tie.
>
> With $\alpha = 0.7, \beta = 0.3$: A scores $0.63 + 0.09 = 0.72$ and B scores $0.28 + 0.24 = 0.52$, so A ranks first.
>
> With $\alpha = 0.3, \beta = 0.7$: A scores $0.27 + 0.21 = 0.48$ and B scores $0.12 + 0.56 = 0.68$, so B ranks first.
>
> All three rankings came from the same two trained models.

> [!WARNING]
> **Pitfall**
>
> Combining scores only makes sense if they are on comparable scales. Raw predicted clicks may run into the thousands while quality is between 0 and 1. Normalize each score (for example to $[0, 1]$, or to percentiles) before weighting them, or the weights will not mean what you think.

## 6 Algorithms ("Mind") vs. Data

### 6.1 The debate

Over the past decade, ML success has depended heavily on training data. Peter Norvig, who led search quality and later research at Google, is widely quoted as saying of Google's success: "We don't have better algorithms. We just have more data."

The deck sets out two camps.

**Mind over data.** Judea Pearl, known for causal inference and Bayesian networks, has written that "data is profoundly dumb", and predicted in a 2020 tweet that ML researchers who keep to the current data-centric paradigm will find themselves outdated within three to five years. Christopher Manning of Stanford has argued that huge compute and data with a simple learning algorithm produce poor learners, and that built-in structure lets systems learn more from less data.

**Data over mind.** Richard Sutton, a founder of modern reinforcement learning, argued in his 2019 essay "The Bitter Lesson" that over 70 years of AI research, general methods that make use of more computation have won, by a large margin, over methods built on human knowledge of a domain. Norvig's quote fits here too.

### 6.2 The hierarchy of needs

The deck shows a pyramid image that we do not reproduce. The idea, which Huyen credits to Monica Rogati's "AI hierarchy of needs", is that ML sits at the top of a pyramid whose lower levels are about data: collecting it, moving and storing it reliably, cleaning and exploring it, and labeling it. You cannot do useful ML until the levels below are in place, much as Maslow argued that higher human needs wait on basic ones.

### 6.3 Scale of data

Datasets have grown fast. The One Billion Word Benchmark for language modeling (2013) had about 0.8 billion tokens. GPT-2 (2019) was trained on about 40 GB of web text, roughly 10 billion tokens by Huyen's estimate (OpenAI did not report a token count). GPT-3's (2020) dataset held about 500 billion tokens, but Brown et al. (2020) report that the model was trained on 300 billion tokens, sampled from that dataset with some sources weighted more than others. (The original classroom slide gave the dataset size as if it were the training size; the deck here is corrected.)

The deck's charts from a 2023 TIME article show growth in compute, data and algorithmic efficiency, with Epoch AI's forecast that high-quality language data could run out by 2026. Read them as a 2023 snapshot: Epoch's 2024 update estimates that the stock of public human-written text will be used up between 2026 and 2032 ([Villalobos et al. 2024](https://arxiv.org/abs/2211.04325)).

### 6.4 A caveat

More data does not always help. Data that is outdated or wrongly labeled can make a model worse. Quantity matters, but so does quality.

> [!TIP]
> **Discussion prompt**
>
> Where do large language models fit: mind or data? Consider that the transformer is a fairly general architecture, that scaling laws reward more data and compute, and that much of the recent gain has come from data curation, instruction tuning and human feedback, which put human judgment back into the data.

## 7 Data Sources

The rest of the lecture begins the data engineering material in Huyen's Chapter 3. An ML system draws on several kinds of data.

- **User input**: text, images, video, files. It is often malformed, so check and process it.
- **System-generated data**: logs (memory use, instances, services called, package versions) and outputs such as the model's own predictions. Logs grow fast and are mostly used for debugging.
- **Internal databases**: inventory, customer relationships, user accounts. A recommender may use one to drop out-of-stock items.
- **First-, second- and third-party data**: what a company collects about its own customers; another company's data about its customers, usually sold to you; and data that vendors collect about the public and sell. Privacy rules, such as limits on advertiser IDs, are shrinking third-party data.

## 8 Data Formats

### 8.1 Questions to ask

How do you store a sample that mixes images and text? Where can data be cheap but fast to read? How do you store a model so it runs on different hardware?

### 8.2 JSON

**JSON** (JavaScript Object Notation) is the most common format for exchanging data. It came from JavaScript but is supported by most languages. It is human-readable and built from key-value pairs, which can nest. The same information can be stored with structure:

```json
{
  "firstName": "Boatie",
  "lastName": "McBoatFace",
  "age": 12,
  "address": {"streetAddress": "12 Ocean Drive", "city": "Port Royal"}
}
```

or as an unstructured blob of text inside a single field:

```json
{"text": "Boatie McBoatFace, aged 12, at 12 Ocean Drive, Port Royal"}
```

### 8.3 Row-major vs. column-major

**Row-major** formats such as CSV store each row's values together. **Column-major** formats such as Parquet store each column's values together. The choice decides which reads are fast.

Row-major is better when you write many new records, or read whole records, such as "everything about ride 12345". Column-major is better when you read a few columns across many rows, which is typical of feature extraction and analytics.

> [!NOTE]
> **Worked example: reading 4 columns out of 1,000**
>
> A ride-sharing table has 1 million rows and 1,000 features, each an 8-byte number, so it holds $10^{6} \times 1{,}000 \times 8 = 8 \times 10^{9}$ bytes, or 8 GB. You need only time, location, distance and price. In a column-major file you read just those columns: $10^{6} \times 4 \times 8 = 3.2 \times 10^{7}$ bytes, or 32 MB, which is 0.4% of the file. In a row-major file the four values are scattered through every row, so you end up scanning most of the 8 GB.

The same idea explains a common surprise in pandas. A DataFrame is stored by column, so operations on a column are fast while looping over rows is slow.

### 8.4 Text vs. binary

CSV and JSON are **text** formats: plain characters a person can read. Parquet is a **binary** format: anything that is not plain text. Binary formats are more compact: as text, 1000000 takes 7 bytes; as a 32-bit integer, 4.

## 9 Data Models

A **data model** describes how data is represented and how its parts relate.

### 9.1 The relational model

In the **relational model**, data is organized into **relations**, each a set of **tuples**. A table is the usual picture of a relation, with each row a tuple. A relation is a set, so its rows and columns have no inherent order. Relational data is usually stored in formats like CSV or Parquet, or in a relational database queried with SQL.

For some uses a fixed schema is too restrictive, which led to **NoSQL** models.

### 9.2 Document model

A **document** is a self-contained record, encoded as JSON, XML or BSON (binary JSON), with a unique key. A collection is like a table and a document like a row, but documents need not share a schema. The cost moves to the reader, whose code must handle missing or renamed fields.

### 9.3 Graph model

A **graph** has **nodes** and **edges** (relationships). Document databases put content first; graph databases put relationships first. "Find everyone born in the same city as Alice's friends" is one traversal in a graph but several joins in SQL.

### 9.4 Structured vs. unstructured data

**Structured** data follows a predefined schema, so it is easy to query, but the schema constrains you when needs change or sources are outside your control. **Unstructured** data, such as a log file, has no predefined schema: easy to write, hard to use. Week 3 covers how both are stored: warehouses, lakes and hybrids.

## 10 Summary

1. **Tie ML metrics to business metrics**, and use A/B tests when the link is unclear.
2. **Production systems** must be reliable, scalable, maintainable and adaptable, and can fail silently. Development is a loop.
3. **Framing** (inputs, outputs, objective) can make a problem much easier, as in scoring each app instead of choosing from a list.
4. **Losses**: RMSE and MAE for regression, log loss and cross-entropy for classification. **Decouple objectives** to rebalance without retraining.
5. **Data matters**, but low-quality data can hurt. GPT-3's dataset was about 500B tokens; it was trained on 300B.
6. **Match storage to reads**: row- or column-major formats; relational, document or graph models.

## Further reading

- Huyen, C. (2022). *Designing Machine Learning Systems*. O'Reilly. Chapter 2, "Introduction to Machine Learning Systems Design", and Chapter 3, "Data Engineering Fundamentals" (sections on data sources, formats and models).
- Brown, T. B., et al. (2020). Language models are few-shot learners. *Advances in Neural Information Processing Systems 33* (NeurIPS 2020). [arXiv:2005.14165](https://arxiv.org/abs/2005.14165)
- Sutton, R. (2019). The bitter lesson. Essay, March 13, 2019.
- Chelba, C., Mikolov, T., Schuster, M., Ge, Q., Brants, T., Koehn, P., & Robinson, T. (2013). One billion word benchmark for measuring progress in statistical language modeling. [arXiv:1312.3005](https://arxiv.org/abs/1312.3005)
- Kleppmann, M. (2017). *Designing Data-Intensive Applications*. O'Reilly. Chapters 2 to 4 cover data models, storage engines and encoding formats in depth.
