# Sentiment Analysis with Multi-Layer BERT Features

Fine-tuning a small BERT model to classify IMDB movie reviews as positive or negative. Instead of using only the
last layer, the classifier reads features from **all four Transformer encoder blocks**.

*Deep learning course assignment. Everything is in one notebook:
[`bert_multilayer_sentiment.ipynb`](bert_multilayer_sentiment.ipynb).*

**Results** on the 25,000 official IMDB test reviews:

| Accuracy | F1 | ROC-AUC | Parameters | Training time |
|---|---|---|---|---|
| **87.69%** | **0.8772** | **0.9497** | 4.87 M | about 10 min per trial on a Colab GPU |

**Highlights:**

- **Multi-layer features.** A mean of each encoder block plus the final `[CLS]` vector gives one 640-number summary
  per review.
- **End-to-end fine-tuning.** All four BERT blocks are trained, not only the classifier on top.
- **Head-and-tail truncation.** Long reviews keep their beginning *and* their ending, where the verdict often is.
- **Clean evaluation.** The model is chosen on a validation set; the test set is used once, at the end.

---

## Contents

1. [How to run](#1-how-to-run)
2. [Concepts](#2-concepts)
3. [Architecture](#3-architecture)
4. [Training setup](#4-training-setup)
5. [Results](#5-results)
6. [Improving the model](#6-improving-the-model)
7. [Discussion](#7-discussion)
8. [References](#8-references)

---

## 1. How to run

### Google Colab (recommended)

1. Open the notebook in Colab:
   [**Open in Colab**](https://colab.research.google.com/github/amyas-lab/bert-multilayer-sentiment-imdb/blob/main/bert_multilayer_sentiment.ipynb).
2. Choose **Runtime → Change runtime type → GPU**.
3. Run the first code cell, which installs the pinned packages. If it says that TensorFlow was already imported,
   restart the session and run it again.
4. Run the remaining cells in order. The dataset and the BERT weights download automatically.

### Local (Linux with an NVIDIA GPU)

```bash
git clone https://github.com/amyas-lab/bert-multilayer-sentiment-imdb.git
cd bert-multilayer-sentiment-imdb

python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
jupyter notebook bert_multilayer_sentiment.ipynb
```

After installing from `requirements.txt`, skip the notebook's installation cell. The versions matter: the TF Hub BERT
model needs legacy Keras (`tf-keras`), and the second code cell stops if the installed versions differ.

### Output files

Each run creates `bert_assignment_artifacts/<run id>/` (under `/content` on Colab) with the best weights, the
training curves, the confusion matrix, `results.json`, `run_config.json` and the test predictions.
At the end of the notebook, `predict_sentiment([...])` classifies your own reviews:

| Review | Probability of positive | Prediction |
|---|---|---|
| "Wonderful acting and a moving story." | 0.9985 | positive |
| "A boring waste of time." | 0.0024 | negative |

## 2. Concepts

| Term | Meaning |
|---|---|
| **BERT** | A Transformer encoder pretrained on large amounts of text. It reads a sentence in both directions, so the vector of a word depends on its context: "good" differs from the "good" in "not good". |
| **Token** | The unit BERT reads: a word or a piece of a word (WordPiece). |
| **Encoder block** | One Transformer layer. This model has four; each outputs one 128-number vector per token. |
| **`[CLS]`** | A special first token whose vector is often used as a summary of the whole text. |
| **Attention mask** | A list of 1s (real tokens) and 0s (padding), so that padding can be ignored. |
| **Fine-tuning** | Continuing to train a pretrained model on a new task, with a small learning rate. |

**Why several layers?** Earlier layers tend to keep more local word and grammar information, and later layers more
contextual information. Sentiment can depend on both, so the classifier is given all four and learns how to combine
them.

## 3. Architecture

Encoder: [`small_bert/bert_en_uncased_L-4_H-128_A-2`](https://tfhub.dev/tensorflow/small_bert/bert_en_uncased_L-4_H-128_A-2/1),
with 4 blocks, 128 hidden units and 2 attention heads.

```mermaid
flowchart TD
    A[Review text] --> B[Clean HTML line breaks, WordPiece tokens,<br/>head + tail truncation, 512 positions]
    B --> E1[Encoder block 1] --> E2[Encoder block 2] --> E3[Encoder block 3] --> E4[Encoder block 4]
    E1 --> M1[Masked mean, 128]
    E2 --> M2[Masked mean, 128]
    E3 --> M3[Masked mean, 128]
    E4 --> M4[Masked mean, 128]
    E4 --> C["Final [CLS], 128"]
    M1 & M2 & M3 & M4 & C --> F[Concatenate, 640]
    F --> G[LayerNorm + Dropout 0.2]
    G --> H[Dense 128, GELU + Dropout 0.2]
    H --> I[Sigmoid: probability of positive]
```

- **Masked mean.** The average covers real tokens only. For example, with token values 1 and 3 plus one padding value
  of 900, the masked mean is (1 + 3) / 2 = 2, while a plain mean would be about 301. The notebook tests this property.
- **Head + tail truncation.** 512 positions leave 510 for content after `[CLS]` and `[SEP]`. Longer reviews keep their
  first 255 and last 255 tokens; shorter ones are kept whole.

## 4. Training setup

| Item | Value |
|---|---|
| Data | 20,000 train / 5,000 validation (stratified) / 25,000 test |
| Loss | Binary cross-entropy |
| Optimizer | AdamW, weight decay 0.01, gradient norm clipped at 1.0 |
| Learning rate | Linear warmup for the first 10% of steps, then linear decay to 0 |
| Peak learning rates tried | 3e-5 and 5e-5 |
| Batch size, epochs | 32, at most 6 (early stopping with patience 2) |
| Model selection | Highest validation accuracy |
| Decision threshold | 0.5, fixed in advance |

## 5. Results

### Validation: choosing the learning rate

| Trial | Peak learning rate | Best epoch | Validation accuracy | Validation loss |
|---|---|---|---|---|
| 1 | 3e-5 | 6 | 87.32% | 0.3149 |
| **2 (selected)** | **5e-5** | **5** | **88.22%** | 0.3253 |

![Training and validation curves of both trials](assets/training_curves.png)

### Test: final evaluation

| Class | Precision | Recall | F1 | Reviews |
|---|---|---|---|---|
| Negative | 0.8789 | 0.8742 | 0.8766 | 12,500 |
| Positive | 0.8749 | 0.8795 | 0.8772 | 12,500 |

<img src="assets/confusion_matrix.png" alt="Confusion matrix on the test set" width="420">

**Reading the results:**

- **The model generalizes.** Test accuracy (87.69%) is only about 0.5 points below validation accuracy (88.22%).
- **Errors are balanced.** 1,572 negative reviews were called positive and 1,506 positive reviews negative, so the
  model does not favour one class.
- **Mild overfitting in trial 2.** Training accuracy reached 93.1% while validation accuracy stopped near 88.2%.
  Validation loss was lowest at epoch 4 (0.3061) and then rose slightly, although accuracy still improved at epoch 5.
- **Trial 1 was still improving at epoch 6.** The lower learning rate had not converged, so more epochs might narrow
  the gap between the trials.

## 6. Improving the model

| Choice | Reason | Measured effect |
|---|---|---|
| Fine-tune all four blocks | Lets the encoder adapt to film reviews | Not isolated |
| Use all four blocks + `[CLS]` | More information than the last block alone | Not isolated |
| Masked instead of plain mean | Short reviews are not diluted by padding | Checked with a unit test |
| Head + tail truncation at 512 | Keeps the conclusion of long reviews | Not isolated |
| Warmup, decay, gradient clipping | Protects pretrained weights from large early updates | Both trials trained stably |
| Learning-rate search | 5e-5 against 3e-5 | **+0.90 points** of validation accuracy |

"Not isolated" means that no version without that choice was trained. This project therefore does not claim that
multi-layer features beat the last layer alone.

**Next experiments**, all on the same validation split:

1. compare the concatenation with last-layer-only pooling, learned layer weights and attention pooling;
2. compare head + tail with head-only truncation;
3. train the 3e-5 trial for longer;
4. train the new head first, then unfreeze BERT;
5. repeat with several seeds, or split long reviews into chunks (hierarchical model).

Too much searching can overfit the validation set, so comparisons should stay few and documented.

## 7. Discussion

These are condensed from Section 2 of the notebook.

**How important is preprocessing?**
It has to match what BERT saw during pretraining: the same vocabulary, lowercasing, special tokens and mask. A
different vocabulary would change what the encoder reads. Truncation can remove the decisive sentence of a review,
which is why both ends are kept; the cost is that a relevant middle passage may be lost. Only HTML line breaks are
removed. Negations, punctuation and stop words stay, because they can change the sentiment.

**What do higher and lower layers contribute?**
Lower layers lean towards words and local grammar, higher layers towards context and the task. This is a tendency, not
a strict division. Using all of them exposes more information, but correlated or noisy lower-layer features can also
increase overfitting.

**What was difficult in training?**
The older TF Hub model needs legacy Keras, so package versions are pinned. Length 512 is expensive in memory and time,
so token IDs are computed once and cached. Overfitting is limited with dropout, weight decay, early stopping and
checkpoints. Section 2.3 of the notebook was written *before* the full run; the measured behaviour is in
[Results](#5-results).

**Is BERT a good fit for sentiment analysis?**
Yes. It models how nearby and distant words change an opinion, and pretraining reduces the labelled data needed. Its
limits are the context window, the compute cost, domain shift, irony and mixed opinions. Alternatives are TF-IDF with
logistic regression or a linear SVM (cheap baselines), CNN or BiLSTM classifiers, and larger encoders such as RoBERTa
or DeBERTa. They would need the same split and protocol for a fair comparison.

## 8. References

- [Large Movie Review Dataset (IMDB)](http://ai.stanford.edu/~amaas/data/sentiment/) and its
  [Hugging Face dataset card](https://huggingface.co/datasets/stanfordnlp/imdb)
- [TensorFlow tutorial: Classify text with BERT](https://www.tensorflow.org/text/tutorials/classify_text_with_bert)
- [TF Hub: common SavedModel APIs for text](https://www.tensorflow.org/hub/common_saved_model_apis/text)
