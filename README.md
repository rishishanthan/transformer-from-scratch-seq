# Transformer Encoder Sentiment Classifier (PyTorch)

Binary sentiment classification on Yelp Review Polarity with a Transformer encoder in PyTorch.

> **What "from scratch" means in this repo.** Despite the repository name, this is not a ground-up Transformer.
> The token embeddings, **sinusoidal positional encoding**, classification head, data pipeline and training loop are written by hand.
> The encoder layers themselves (multi-head self-attention, feed-forward blocks, LayerNorm) come from PyTorch's built-in
> `nn.TransformerEncoderLayer` / `nn.TransformerEncoder`. The model was trained from random initialization, with no pretrained weights.

---

## Results

| Split | Accuracy | Loss |
|---|---|---|
| Train | 88.3% | 0.279 |
| Validation | 80.6% | 0.427 |
| **Test** | **79.0%** | 0.477 |

Validation precision 0.81, recall 0.79, F1 0.80 (computed on the validation set). All numbers come from the best checkpoint by validation loss (epoch 7). Training curves and the ROC curve are in the notebook.

---

## Data

- **Dataset:** Yelp Review Polarity (CSV version: `train.csv` with label and review text).
- **Sample:** 5,000 reviews drawn at random from the training file (`random_state=42`): 2,467 positive and 2,533 negative. Average length 133 tokens; vocabulary 30,203 tokens.
- **Split:** stratified 80/10/10, giving 4,000 train, 500 validation and 500 test reviews.
- **Preprocessing:** lowercase, keep letters only, `basic_english` tokenizer from torchtext, frequency-ranked vocabulary, truncate and pad to 128 tokens.

> **Note on the archive in this repo.** The file `yelp_review_polarity_csv.tar.gz` committed here actually contains the IMDb
> movie-review dataset (`aclImdb/`), not Yelp. The results above were produced on Yelp Review Polarity. To reproduce them,
> download the Yelp Review Polarity CSV archive (for example from the Hugging Face dataset page linked below) and put it in
> place of this file, so that the notebook finds `yelp_review_polarity1_csv/yelp_review_polarity_csv/train.csv` after extraction.

---

## Model

| Part | How it is built |
|---|---|
| Token embedding | `nn.Embedding`, dimension 128 (hand-written module) |
| Positional encoding | Sinusoidal, computed by hand and added to the embeddings, then dropout 0.1 |
| Encoder | PyTorch `nn.TransformerEncoder` with 4 `nn.TransformerEncoderLayer` layers: d_model 128, 8 heads, feed-forward 512, dropout 0.1 |
| Pooling | Output vector at the first token position |
| Head | `nn.Linear(128, 2)` |

About 4.6M trainable parameters (measured with `torchinfo` at a 30,000-token vocabulary). The notebook also defines an `nn.TransformerDecoder` block to show the encoder-decoder layout, but the classifier does not use it.

---

## Training

- **Loss:** cross-entropy
- **Optimizer:** Adam, learning rate 1e-4, weight decay 1e-5 (L2)
- **Batch size:** 16
- **Schedule:** `ReduceLROnPlateau` on validation loss (factor 0.5, patience 2)
- **Early stopping:** patience 5 on validation loss, up to 20 epochs. Training stopped at epoch 12, and the best checkpoint is from epoch 7.
- **Logging:** TensorBoard (`runs/yelp_transformer`)

Validation accuracy rose from 65% after the first epoch to a peak of 82.6% at epoch 8. The gap between train and test accuracy (88% vs. 79%) shows mild overfitting on a 4,000-review training set.

---

## Known limitations

- **No padding mask.** The encoder is called without `src_key_padding_mask`, so attention also covers padding tokens.
- **First-token pooling without a [CLS] token.** The classifier reads the output at position 0, which is the first word of the review, not a dedicated summary token. Mean pooling over non-padding tokens, or a learned [CLS] token, would be the next thing to try.
- **Small sample.** Only 5,000 of the 560,000 training reviews were used.
- **Vocabulary built before the split.** The vocabulary comes from all 5,000 reviews, including validation and test text. Labels are not leaked, but strictly the vocabulary should come from the training split only.
- **Library attention.** Self-attention is PyTorch's implementation, not a hand-written one.

---

## How to run

1. Install the dependencies listed below.
2. Put the Yelp Review Polarity CSV archive at `yelp_review_polarity_csv.tar.gz` (see the note under Data).
3. Open `transformer_from_scratch_seq.ipynb` in Jupyter or Google Colab.
4. Run all cells from top to bottom. The notebook extracts the dataset archive, trains the model, saves `best_transformer_model.pth`, and evaluates it.

```txt
torch
torchtext
torchinfo
tensorboard
nltk
numpy
pandas
matplotlib
seaborn
scikit-learn
tqdm
```

---

## References

- PyTorch Transformer tutorial: https://pytorch.org/tutorials/beginner/transformer_tutorial.html
- Saving and loading models in PyTorch: https://pytorch.org/tutorials/beginner/saving_loading_models.html
- torchinfo: https://github.com/TylerYep/torchinfo
- Yelp Review Polarity dataset: https://huggingface.co/datasets/yelp_polarity
