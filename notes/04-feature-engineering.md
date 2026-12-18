# Feature Engineering

*Turning Raw Data into Inputs a Model Can Use, Without Fooling Yourself*

Dr. Vijay Raghavan

> [!WARNING]
> Draft notes written from the lecture slides. Fact-checked against sources in December 2026; not yet reviewed by the instructor.

These notes cover the common feature engineering operations: handling missing values, scaling and power transforms, discretization, encoding categorical data, feature crosses, embeddings and positional encodings, and time-series windows. They then turn to data leakage, the most common way that feature work goes wrong, and close with how to judge whether a feature is worth keeping. Read Chapter 5 of Chip Huyen's *Designing Machine Learning Systems* alongside them.

The notebook [`04-data-leakage.ipynb`](../notebooks/04-data-leakage.ipynb) goes with this lecture. It shows how scaling before splitting, random splits of time-ordered data and duplicates across splits each inflate offline scores.

## 1 What a Feature Is

A **feature** is a number (or a vector of numbers) that describes one aspect of the raw data. A model never sees a customer, an email or an image directly. It sees the numbers we choose to compute from them. **Feature engineering** is the work of choosing and computing those numbers so that they suit the model.

Good features often matter more than clever algorithms: a state-of-the-art architecture fed poor features will still do poorly. But more features are not always better. The **curse of dimensionality** is the name for the problems that appear as the number of features grows: the data becomes sparse in the feature space, computation grows, and real patterns become harder to separate from chance ones. And every transform used in training must run again at inference time, which is the root of many production bugs (Week 6).

## 2 Handling Missing Values

### 2.1 Three kinds of missingness

Not all missing values are alike. The reason a value is missing tells you how to handle it.

- **Missing not at random (MNAR).** The value is missing *because of the value itself*. In an income survey, people with high incomes may be less likely to report them. The gap carries information about the answer.
- **Missing at random (MAR).** The value is missing because of *another observed variable*, not because of its own value. If respondents of one gender often skip the age question, age is missing in a way that depends on gender, which we can see.
- **Missing completely at random (MCAR).** There is no pattern. Someone simply forgot to fill in the field. This is rarer than people assume. Before you treat data as MCAR, look for a reason.

> [!NOTE]
> **Key idea**
>
> The type of missingness decides what is safe. Deleting MCAR rows mostly costs data. Deleting MNAR or MAR rows biases the data, because the rows you drop are systematically different from the rows you keep.

### 2.2 Deletion

**Column deletion** drops a variable with many missing values, which may discard a useful feature, especially an MNAR one. **Row deletion** drops samples with missing values. It is safe when few rows are affected and values are MCAR; with MNAR or MAR data it removes a non-random slice of the population.

### 2.3 Imputation

**Imputation** fills in missing values. Common choices are a default value (an empty string for a missing text field, for example), or the mean, median or mode of the column. Filling a missing income with the mean tells the model the person is average, which is false for MNAR data. A common remedy is to add a binary "was missing" indicator next to the imputed value, so the model can still learn from the fact of absence.

Imputation is also a leakage risk, covered in Section 10: the mean must come from the training split only.

## 3 Scaling

### 3.1 Why scale

Suppose age ranges from 20 to 40 and annual income from 10,000 to 150,000. To many models these are just numbers. Distance-based methods (k-nearest neighbors, k-means) and gradient-based training will be dominated by income simply because its numbers are larger, not because it is more useful. **Feature scaling** puts features into comparable ranges. Tree-based models are mostly insensitive to scaling.

### 3.2 Min-max scaling

To map a feature into $[0, 1]$:

$$
x' = \frac{x - \min x}{\max x - \min x}
$$

If $x$ is the maximum, $x' = 1$; if it is the minimum, $x' = 0$. For age, $x = 25$ gives $x' = (25 - 20)/(40 - 20) = 0.25$. For income, $x = 45{,}000$ gives $x' = 35{,}000/140{,}000 = 0.25$. Both features now live on the same scale.

To map into an arbitrary range $[a, b]$:

$$
x' = a + \frac{(x - \min x)(b - a)}{\max x - \min x}
$$

With $[a, b] = [-1, 1]$, the age of 25 becomes $-1 + 0.25 \times 2 = -0.5$. Range scaling makes no assumption about the distribution's shape.

### 3.3 Standardization

If a feature is roughly normal, it is often useful to give it zero mean and unit variance:

$$
x' = \frac{x - \bar{x}}{\sigma}
$$

where $\bar{x}$ is the mean and $\sigma$ the standard deviation. For the values 2, 4, 4, 4, 5, 5, 7, 9 the mean is 5 and the (population) standard deviation is 2, so the value 9 becomes $(9 - 5)/2 = 2$: two standard deviations above the mean.

### 3.4 Log transform

Many features, such as review counts, are **skewed**: most values are small and a few are huge. A log transform compresses the long tail. For counts, which can be zero, use $\log(1 + x)$ so that $x = 0$ maps to 0. With natural logs, counts of 9, 99 and 9,999 become about 2.30, 4.61 and 9.21. A thousandfold range shrinks to a fourfold one.

It does not always help, so test it.

> [!WARNING]
> Scaling needs global statistics: a min, max, mean or standard deviation. Compute them on the training split only and reuse them on validation, test and production data. Computing them on all the data is a classic leak. And if production data drifts far from training data, the stored statistics stop making sense, so they need monitoring and periodic refresh.

## 4 Power Transforms: Box-Cox and Yeo-Johnson

The log transform is one member of a larger family. **Power transforms** use a parameter $\lambda$ that is chosen (usually by maximum likelihood) to make the transformed data as close to normal as possible.

### 4.1 Box-Cox

For strictly positive data $y > 0$:

$$
y^{(\lambda)} = \frac{y^{\lambda} - 1}{\lambda} \quad (\lambda \ne 0), \qquad y^{(\lambda)} = \log y \quad (\lambda = 0)
$$

The $\lambda = 0$ case is the limit of the first formula as $\lambda \to 0$, so the family is continuous. $\lambda = 1$ just shifts the data; $\lambda = 0.5$ behaves like a square root. For example, with $\lambda = 0.5$ the values 1, 4 and 9 map to 0, 2 and 4. Box-Cox fails on zero or negative values, because $\log y$ and fractional powers are undefined there.

### 4.2 Yeo-Johnson

Yeo-Johnson extends the idea to any real $y$, including zero and negatives:

$$
\psi(y, \lambda) = \frac{(y + 1)^{\lambda} - 1}{\lambda} \quad (y \ge 0,\ \lambda \ne 0)
$$

$$
\psi(y, \lambda) = \log(y + 1) \quad (y \ge 0,\ \lambda = 0)
$$

$$
\psi(y, \lambda) = -\frac{(1 - y)^{2 - \lambda} - 1}{2 - \lambda} \quad (y < 0,\ \lambda \ne 2)
$$

$$
\psi(y, \lambda) = -\log(1 - y) \quad (y < 0,\ \lambda = 2)
$$

For non-negative $y$ it is Box-Cox applied to $y + 1$. For negative $y$ it applies the mirror-image transform with power $2 - \lambda$. scikit-learn's `PowerTransformer` uses Yeo-Johnson by default.

## 5 Discretization

**Discretization** (also called binning or quantization) turns a continuous feature into a categorical one by grouping ranges into buckets.

**Fixed-width binning** uses hand-chosen edges. Annual income might become "lower" (below 35,000), "middle" (35,000 to 100,000) and "upper" (above 100,000). This can help when data is limited and the bracket matters more than the exact number.

The weakness of fixed-width bins shows up with skewed data. With review counts, equal-width bins leave most bins nearly empty and pack most data into one.

**Quantile binning** sets edges at quantiles instead, so each bin holds about the same number of samples. Deciles give ten bins with roughly 10% of the data each. This adapts to the distribution automatically.

Binning has costs. Values just either side of an edge (34,999 and 35,001) are treated as completely different, while values at the two ends of a bin are treated as the same. And one dummy variable per bin can multiply the feature count and add noise.

## 6 Encoding Categorical Features

**One-hot encoding** gives each category its own binary column. It is fine when the set of categories is small and fixed.

In production, though, categories change. A recommender system sees new brands, products and users every day. A one-hot encoder fit last month has no column for a brand created yesterday, and rebuilding the encoder means retraining the model.

The **hashing trick** avoids this. Apply a hash function to each category and use the hash value, modulo the size of the hash space, as its index. With an 18-bit hash space there are $2^{18} = 262{,}144$ buckets, and every category, including ones never seen in training, maps to an index between 0 and 262,143. The size of the encoding is fixed in advance.

The price is **collisions**: two categories can land in the same bucket. How often? With $k$ categories in $m$ buckets, the expected number of colliding pairs is about $k(k-1)/(2m)$. For 1,000 categories in 262,144 buckets that is $499{,}500 / 262{,}144 \approx 1.9$ pairs. In practice, collisions in a large hash space cost little accuracy.

## 7 Feature Crosses

A **feature cross** combines two or more features into a new one to capture an interaction. For predicting whether someone will buy a house in the next 12 months, marital status and number of children might matter jointly: being married *with* children may signal more than either fact alone. Crossing marital status (3 values) with number of children (0, 1, 2, 3+; 4 values) gives a 12-valued feature.

For numeric features the simplest cross is a product, $x_3 = x_1 x_2$. A linear model then becomes

$$
y = b + w_1 x_1 + w_2 x_2 + w_3 x_3
$$

which is still linear in its weights but can now fit a curved decision boundary in the original $(x_1, x_2)$ space.

Crosses matter most for models that cannot learn interactions on their own, such as linear and logistic regression. Tree ensembles can learn interactions, but only by stacking many axis-aligned splits, so an explicit cross can still help them. Neural networks learn interactions in their hidden layers, so crosses matter less there.

The risk is size. Crossing two features with 1,000 values each gives up to 1,000,000 values, most of them rare. That makes the cross sparse and prone to overfitting.

## 8 Embeddings and Positional Encodings

### 8.1 Embeddings

An **embedding** is a dense vector that represents a piece of data, such as a word, a product or a user. All embeddings produced by the same method form an **embedding space**, and all vectors in that space have the same length. Word embeddings are the best-known case: similar words end up near each other, so the nearest neighbors of "bird" include other animal and bird words.

### 8.2 Why position needs encoding

A **recurrent neural network** (RNN) reads tokens one at a time, so order is built into how it processes a sequence. A **transformer** looks at all tokens at once, in parallel. That makes it fast, but it also means the raw transformer has no idea which token came first. "A dog bites a child" and "a child bites a dog" contain the same tokens. The fix, introduced in "Attention Is All You Need", is to add a **positional encoding** to each token's embedding.

### 8.3 Sinusoidal positional encoding

For position $k$ (from 0 to $L - 1$) and embedding size $d$, the even and odd elements of the encoding vector are

$$
PE(k, 2i) = \sin\left(\frac{k}{n^{2i/d}}\right), \qquad PE(k, 2i+1) = \cos\left(\frac{k}{n^{2i/d}}\right)
$$

with $i$ running from 0 to $d/2 - 1$ and $n = 10{,}000$ in the original paper. Each pair of elements is a sine and cosine at a different frequency. Low $i$ gives fast-changing waves that separate neighboring positions; high $i$ gives slow waves that separate distant ones. Because the encoding has the same size $d$ as the token embedding, the two are simply added.

A small example with $d = 4$ and position $k = 1$. For $i = 0$ the divisor is $n^0 = 1$, giving $\sin 1 \approx 0.841$ and $\cos 1 \approx 0.540$. For $i = 1$ the divisor is $10{,}000^{2/4} = 100$, giving $\sin 0.01 \approx 0.010$ and $\cos 0.01 \approx 1.000$. So $PE(1) \approx (0.841, 0.540, 0.010, 1.000)$. At $k = 0$ every vector is $(0, 1, 0, 1)$.

Positional encodings can also be learned, as in BERT, where each position gets a trainable embedding.

### 8.4 BERT and transfer learning

**BERT** (Bidirectional Encoder Representations from Transformers, Google, 2018) uses only the encoder half of the transformer. It was pretrained on about 2.5 billion words of English Wikipedia and 800 million words of BookCorpus. Through **transfer learning**, you can fine-tune it or use its embeddings as features, with far less labeled data than training from scratch.

## 9 Time-Series Windows

Time-ordered data needs features that summarize the recent past.

A **rolling-window** feature computes a statistic over a fixed window of the most recent values: the moving average of the last 60 minutes of a stock price, or the number of logins in the past 7 days. It tracks the present well but forgets anything older than the window.

An **expanding-window** feature computes the statistic over everything from a fixed starting point up to now. It remembers long-term trends but reacts slowly to recent change.

Take prices 10, 12, 11, 13, 15 over five days. On day 5, the 3-day rolling mean is $(11 + 13 + 15)/3 = 13$, while the expanding mean is $61/5 = 12.2$. The rolling mean follows the recent rise; the expanding mean lags behind it.

These features are used well beyond finance. One rule applies: a window for the row at time $t$ may only use data available *before* the prediction is made. Including the current row's own outcome is leakage.

## 10 Data Leakage

### 10.1 What it is

**Data leakage** is when some form of the label slips into the features used for training, and that same information is not available at prediction time. The model looks excellent offline and then fails in production. Leakage is dangerous because it is often not obvious, and because it fails silently: nothing crashes, the numbers are just wrong.

### 10.2 Six common causes

1. **Random splits of time-correlated data.** Stock prices on the same day move together. If you split randomly, some of day 5's prices land in the training set, and the model learns that day's market conditions before being "tested" on it. Split by time: train on days 1–4, test on day 5.
2. **Scaling before splitting.** Computing the mean and variance on all the data lets test-set statistics shape training. Split first, then fit the scaler on the training split and apply it to all splits.
3. **Imputing with statistics from the test split.** Filling missing values with a mean or median computed over all the data is the same mistake as above.
4. **Duplicates across splits.** If the same or near-identical samples exist in both train and test, the test set rewards memorization. Duplicates are common in industry data and have been found in popular research datasets too. Deduplicate before splitting, and check after.
5. **Group leakage.** Examples with strongly linked labels end up in different splits. Two lung CT scans of the same patient taken a week apart will almost surely share a label; if one is in train and one in test, the model gets a free answer. The same happens with photos of one object taken milliseconds apart. Split by group (patient, user, session).
6. **Leakage from the data generation process.** Sometimes the way data was collected encodes the label. In the deck's CT example, patients suspected of serious illness were scanned on a different machine, and the model learned to recognize the machine rather than the disease. It then performed poorly at a second hospital with different procedures. Only knowing how the data was produced reveals this.

> [!NOTE]
> **Key idea**
>
> Ask of every feature: *would I have this exact value, computed this exact way, at the moment I need to make the prediction?* If the answer is no, it leaks.

### 10.3 Detecting leakage

- **Check predictive power.** A feature with unusually high correlation with the label deserves a look at how it is produced. Leakage can also hide in combinations: an employee's start date and end date each say little about tenure, but together they give it exactly.
- **Run ablation studies.** Remove a feature or group of features and retrain. If performance collapses, find out why that feature is so important. With thousands of features you cannot test every combination, but you can test the ones you suspect most.
- **Watch for scores that are too good.** A sudden jump after adding a feature is a reason for suspicion, not celebration.

The notebook demonstrates three of these causes on synthetic data, so you can see how much each inflates the offline score.

## 11 Engineering Good Features

### 11.1 Why fewer can be better

Each added feature brings more chances for leakage and overfitting, more memory to serve the model (which may force a more expensive instance), and more inference latency if the feature must be computed from raw data online. Features that no longer help are technical debt: they still have to be computed, stored and maintained. Two questions decide whether a feature earns its place: how important is it to the model, and does it generalize to unseen data?

### 11.2 Feature importance

For gradient-boosted trees, libraries such as XGBoost provide built-in importance scores. For a model-agnostic view, **SHAP** (SHapley Additive exPlanations) assigns each feature a share of each prediction, based on Shapley values from game theory. On the deck's UCI Adult income example, "Relationship" has the largest mean SHAP value. InterpretML is another open-source option.

### 11.3 Generalization: coverage and distribution

Some features cannot generalize at all. For spam detection, the unique ID of each comment is useless, since every new comment has a new ID. The ID of the *user* who posted it may still help, since users repeat.

**Coverage** is the share of samples that have a value for the feature. Low coverage usually means low value: if you only know the number of children for 1% of people, the feature probably will not help a house-buying model much. The exception is MNAR data. If the feature appears in only 1% of the data but 99% of those examples are positive, its presence alone is a strong signal, and you should keep it.

**Distribution** matters too. If the values seen in training barely overlap with the values seen in test or production, the feature can hurt performance.

## 12 Packages and Best Practices

The deck's practical advice: use standard packages. If a transform you need is not in a popular library, you may be overcomplicating the problem. And keep track of **data provenance** (or lineage): the source, the transforms applied, when they were applied, and what the data looked like.

- **scikit-learn** provides scalers, `SimpleImputer`, `PowerTransformer`, encoders, and `Pipeline` objects that fit transforms on training data only, which prevents several leakage bugs by construction. It builds on SciPy and NumPy.
- **Feature-engine** offers scikit-learn-compatible transformers for imputation, encoding, discretization, outlier handling and datetime features. Examples from the deck include `AddMissingIndicator`, `DropMissingData`, `DatetimeFeatures`, `DatetimeSubtraction` and `RareLabelEncoder`, which groups infrequent categories into one "rare" label.
- **Featuretools** automates the generation of features from related tables.

The deck closes with two example pipelines, for COVID-19 diagnosis and for stock prediction with MACD (the gap between a short and a long exponential moving average of price, usually 12 and 26 periods).

> [!TIP]
> A checklist to run before training:
> 1. Split time-ordered data by time.
> 2. Split before oversampling, scaling or imputing.
> 3. Fit every statistic on the training split only.
> 4. Deduplicate, and split by group where samples are linked.
> 5. Understand how the data was generated; involve domain experts.
> 6. Record lineage, check feature importance, prefer features that generalize, and remove ones that no longer help.

## Further reading

- Huyen, C. (2022). *Designing Machine Learning Systems*. O'Reilly Media. Chapter 5, "Feature Engineering."
- Zheng, A., & Casari, A. (2018). *Feature Engineering for Machine Learning: Principles and Techniques for Data Scientists*. O'Reilly Media.
- Yeo, I.-K., & Johnson, R. A. (2000). A new family of power transformations to improve normality or symmetry. *Biometrika*, 87(4), 954–959.
- Kaufman, S., Rosset, S., Perlich, C., & Stitelman, O. (2012). Leakage in data mining: Formulation, detection, and avoidance. *ACM Transactions on Knowledge Discovery from Data*, 6(4), Article 15.
- Vaswani, A., et al. (2017). Attention is all you need. *Advances in Neural Information Processing Systems 30*. [arXiv:1706.03762](https://arxiv.org/abs/1706.03762)
