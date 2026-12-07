# Email Spam Detection

I built this project to compare how well different text classifiers detect spam in labelled emails. The main question is how many unwanted messages can be identified without flagging legitimate correspondence. A second evaluation checks whether the models still work when similar message templates are kept out of training.

## Dataset

The source file is [Email Spam Detection/emails.csv](Email%20Spam%20Detection/emails.csv). It contains two fields: `text`, which holds the email content, and `spam`, where 1 indicates spam and 0 indicates a legitimate email. No sender reputation, attachment metadata or network information is included in the model.

## Data provenance

The 5,728-row, two-column dataset matches the structure and example ordering of MIT OpenCourseWare's [The Analytics Edge, Assignment 5](https://ocw.mit.edu/courses/15-071-the-analytics-edge-spring-2017/pages/text-analytics/assignment-5/). MIT identifies its underlying sources as an Enron mailbox, SpamAssassin and Project Honey Pot, drawing on Metsis, Androutsopoulos and Paliouras (2006). Local SHA-256: `a5d0d75d15d370ef2dd3229b30204b18deab6d3fd249206e89a2c58f901bcc77`. This is a provenance match, not verified byte identity. No unrestricted redistribution licence for the assembled third-party text has been verified.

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

## Results on the supplied dataset

The source file contains 5,728 messages. Removing 196 normalised duplicates leaves 5,532 unique messages, with 4,149 used for training and 1,383 held out for testing. The test set includes 1,041 legitimate messages and 342 spam messages.

| Model | Accuracy | Spam recall | Spam F1 | Average precision |
| --- | ---: | ---: | ---: | ---: |
| Majority baseline | 75.3% | 0.0% | 0.000 | 0.2473 |
| Naive Bayes | 84.9% | 38.9% | 0.560 | 0.9677 |
| Logistic regression | 96.3% | 85.1% | 0.919 | 0.9997 |

![Held-out comparison of detected and missed spam messages](docs/spam-recall.svg)

Logistic regression identified 291 of the 342 spam messages, missing 51. Neither fitted classifier incorrectly flagged a legitimate message in this particular split. That does not mean false positives will never occur. Naive Bayes missed substantially more spam than logistic regression at the default decision threshold, despite achieving an accuracy above 84%.

The [validation run](https://github.com/LeonardLeo/Email-Spam-Detection/actions/runs/47658556110) contains the complete evaluation, confusion matrices, precision-recall chart and 3 passing automated tests.

## Run the analysis

Use Python 3.11 from the repository root:

```bash
python -m venv .venv
```

Activate the environment with `.venv\Scripts\activate` on Windows or `source .venv/bin/activate` on macOS and Linux.

```bash
python -m pip install -r requirements.txt -c requirements-lock.txt
python -m pytest -q
python train.py
python refine.py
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

## Recall-oriented experiment: measured results

Class-weighted logistic regression with combined word and character features achieved the highest training out-of-fold F2 score (98.90%). The recorded threshold was 0.4628; another validated run returned 0.4611 with the same classification counts. Use the threshold stored with the fitted model.

| Measure | Refined classifier |
| --- | ---: |
| Accuracy | 99.28% |
| Spam precision | 97.16% |
| Spam recall | 100.00% |
| Spam F1 | 98.56% |
| Average precision | 0.9995 |

| Prediction outcome | Initial logistic regression | Refined classifier |
| --- | ---: | ---: |
| Spam detected | 291 | 342 |
| Spam missed | 51 | 0 |
| Legitimate messages flagged | 0 | 10 |
| Legitimate messages correctly retained | 1041 | 1031 |

![Detection errors before and after recall-oriented modelling](docs/refined-comparison.svg)

The increase in recall comes with false alarms. The appropriate threshold depends on the relative costs of missing spam and incorrectly blocking legitimate messages.

The previous test partition is reused for this exploratory comparison; it is not a fresh external validation set. The [recorded validation run](https://github.com/LeonardLeo/Email-Spam-Detection/actions/runs/47664082439) passed 5 automated tests and executed both modelling scripts. See the [experiment methodology](docs/recall-experiment.md) for the training-only selection procedure.

## Classify a new message locally

After running `python refine.py`, run `python predict.py` and type or paste a message. The command uses the refined model bundle and its stored threshold, rather than the classifier's default decision rule. Input is processed locally; only the label, score and threshold are printed. The score is not a calibrated probability. Load only trusted model bundles.

## End-to-end validation

After training, `python validate_inference.py` reloads the saved refined model and verifies that the predicted class uses its stored threshold. The automated workflow records this check in `results/inference_validation.json` and captures the installed dependencies in `results/environment.txt`. This verifies integration, not new predictive accuracy.

## Testing unfamiliar message templates

Removing exact duplicates does not prevent nearly identical messages from being divided between training and testing. For this experiment, URLs, email addresses and numbers are replaced with placeholders, and messages with at least 0.90 character n-gram cosine similarity are connected into groups. The group definition is fixed before modelling and does not use labels.

The same word-and-character logistic regression is evaluated on a random split and a template-group split. Each threshold is chosen using out-of-fold predictions from its own training partition. Grouped validation also keeps templates together within the training folds.

```bash
python template_evaluation.py
```

The report `results/template_metrics.json` counts overlapping groups in the random split and records precision, recall, average precision and classification errors for both experiments. The accompanying `results/template_precision_recall.svg` shows the two precision-recall curves and their respective prevalence baselines. The [automated analysis](https://github.com/LeonardLeo/Email-Spam-Detection/actions) makes both available as aggregate artifacts.

Similar text is only a proxy for shared campaigns; this is not chronological or external validation. The two splits also contain different messages, so differences in performance cannot be attributed solely to template overlap.

## Limitations

This is an offline classification experiment. The split does not measure future performance or guarantee that related email campaigns fall into separate partitions. Text-only predictions cannot inspect malicious attachments, sender authenticity or phishing links. Model-estimated probabilities are not independently calibrated, and performance may change when the distribution of messages changes.
