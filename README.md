# Email Spam Detection

Email spam is often recognisable from patterns in the subject and body, but some legitimate emails contain the same words as unwanted messages. This project compares machine learning methods for distinguishing the two, using the text of labelled emails rather than information about the sender or attachments.

## Dataset

The source file is [Email Spam Detection/emails.csv](Email%20Spam%20Detection/emails.csv). It contains two fields: `text`, which holds the email content, and `spam`, where 1 indicates spam and 0 indicates a legitimate email. No sender reputation, attachment metadata or network information is included in the model.

## Method

The first step is to check the expected columns, remove empty messages and unsupported labels, and exclude messages whose normalised text appears under conflicting labels. Remaining exact duplicates, ignoring case and repeated whitespace, are removed before splitting.

A stratified 75/25 training and test split keeps both classes represented. The text is transformed using term frequency-inverse document frequency (TF-IDF). This representation gives greater weight to words and short phrases that help distinguish documents, rather than counting every word equally. The vectoriser is fitted within each training pipeline, keeping the test vocabulary and document frequencies out of model fitting.

Three approaches are evaluated on the same held-out messages:

| Model | Reason for including it |
| --- | --- |
| Majority-class baseline | Shows what can be achieved without learning from the message text |
| Multinomial Naive Bayes | A standard probabilistic approach for text classification |
| Logistic regression | A linear classifier that can combine evidence from many words and phrases |

Logistic regression is exported as a predetermined demonstration pipeline. The held-out scores are for comparison, not hyperparameter tuning or model selection.

## Evaluation

Accuracy alone is not sufficient when one class is much larger than the other. The evaluation therefore includes class-specific precision, recall, F1-score, confusion matrices and average precision.

- **Precision:** of the emails predicted to be spam, how many actually were spam?
- **Recall:** of all the spam emails in the test set, how many were detected?
- **False positives:** legitimate emails incorrectly flagged as spam.
- **False negatives:** spam emails that the model failed to recognise.

The precision-recall chart shows how precision changes as recall increases across prediction thresholds. Its horizontal reference line represents the proportion of spam in the held-out data.

The training command saves cleaning counts and metrics to `results/metrics.json`, confusion matrices to `results/confusion_matrices.png`, and the precision-recall chart to `results/precision_recall.png`. The fitted logistic regression pipeline is saved as `results/spam_classifier.joblib`.

## Run the analysis

Use Python 3.11 from the repository root:

```bash
python -m venv .venv
```

Activate the environment with `.venv\Scripts\activate` on Windows or `source .venv/bin/activate` on macOS and Linux.

```bash
python -m pip install -r requirements.txt
python -m pytest -q
python train.py
```

The default command reads the dataset supplied with this repository. Another CSV can be used if it follows the same text and label schema.

```bash
python train.py --data path/to/emails.csv --output results
```

To classify a new message after training:

```python
import joblib

model = joblib.load("results/spam_classifier.joblib")
label = model.predict(["Reminder: our meeting starts at 10 tomorrow."])[0]
print("Spam" if label == 1 else "Legitimate")
```

Only load model files from trusted sources.

## Repository structure

```text
train.py                     Data preparation, training and evaluation
tests/                       Automated checks
requirements.txt             Python dependencies
Email Spam Detection/        Source dataset and original notebook
.github/workflows/            Automated validation
```

## Limitations

This is an offline classification experiment. The split does not measure future performance or guarantee that related email campaigns fall into separate partitions. Text-only predictions cannot inspect malicious attachments, sender authenticity or phishing links. Model-estimated probabilities are not independently calibrated, and performance may change when the distribution of messages changes.
