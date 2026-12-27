# DHGT: emotion recognition on a 4 GB GPU

DHGT (Decoupled Hierarchical Gated Transformer) looks at an utterance from a conversation (what was said, how it
sounded, and what the speaker's face was doing) and guesses the emotion and sentiment behind it. It has 14.5M
trainable parameters and trains on a 4 GB GPU.

## Why

This started as a college mini-project. The usual multimodal models for this task fine-tune big text, audio and
video encoders end to end, which needs a lot more GPU than the 4 GB I have. So I went the other way: freeze the
encoders, run them once over the whole dataset, save their features, and only train a small network that fuses
them. Training never touches the big models, so it fits.

The catch is that MELD, the dataset, is mostly neutral utterances (as you would expect from *Friends* clips), with
only a handful of disgust or fear ones. A small model happily learns to say "neutral" and call it a day, so a good
chunk of the work went into making it care about the rare classes.

## Results on MELD

| Task | Classes | Weighted F1 |
|---|---|---|
| Emotion | 7 | 60.79% |
| Sentiment | 3 | 69.32% |

The class-weighted loss is what pulled the rare emotions up: Disgust went from 0.15 to 0.28 F1 and Fear from 0.14
to 0.18. Still not great, but they stopped being ignored.

<p>
  <img src="./assets/emotion_matrix.png" alt="Emotion confusion matrix" width="48%">
  <img src="./assets/sentiment_matrix.png" alt="Sentiment confusion matrix" width="48%">
</p>

## How it works

1. **Features, once.** Frozen [DistilBERT](https://huggingface.co/distilbert/distilbert-base-uncased) (text),
   [HuBERT](https://huggingface.co/facebook/hubert-base-ls960) (audio) and
   [VideoMAE](https://huggingface.co/MCG-NJU/videomae-base) (video) turn every utterance into one
   768-d vector per modality, saved to `.pt` files.
2. **DUC (unimodal compression).** Each modality is squeezed through a low-rank bottleneck, to drop the noise each
   encoder brings along before the modalities meet.
3. **Gated cross-modal attention.** The modalities attend to each other, and a learned gate decides how much of
   that to keep.
4. **NRME (noise-resistant encoding).** A gate that can turn a modality down when it's useless for that
   utterance, like when the speaker is off camera or the audio is just noise.
5. **SwiGLU fusion and two heads**, one for emotion and one for sentiment.

The loss is an uncertainty-weighted multi-task loss (the model learns how much to weigh emotion against
sentiment), with inverse-frequency class weights square-root smoothed so the rare classes matter without blowing
up training. AdamW, cosine schedule, 25 epochs, mixed precision.

There's a longer write-up of the architecture in [docs/research_paper.pdf](./docs/research_paper.pdf).

## Running it

You need a CUDA GPU and the raw MELD video clips:
[MELD.Raw.tar.gz](http://web.eecs.umich.edu/~mihalcea/downloads/MELD.Raw.tar.gz) (about 11 GB). It contains one
archive per split. Unpack them into `data/MELD.Raw/`, so you end up with `train_splits/`, `dev_splits_complete/`
and `output_repeated_splits_test/` next to the annotation CSVs, which are already there.

```bash
pip install -r requirements.txt
```

Point the paths in `preprocess/prep_train.py`, `prep_val.py` and `prep_test.py` at your MELD folders, then extract
the features (this is the slow part, it runs all three encoders over every clip):

```bash
cd preprocess && python prep_train.py && python prep_val.py && python prep_test.py
```

Then train from the repo root:

```bash
PYTHONPATH=src python scripts/train.py
```

It saves `dhgt_best_model.pt` and `dhgt_last_model.pt`. `scripts/plot.py` draws the confusion matrices.

## Layout

```text
src/model.py            the model, its modules and the loss
preprocess/             feature extraction with the frozen encoders
scripts/train.py        training and evaluation
scripts/get_weights.py  class weights from the training split
scripts/plot.py         confusion matrices
docs/                   the write-up
assets/                 plots
```

## Credits

- [MELD](https://affective-meld.github.io) ([GitHub](https://github.com/declare-lab/MELD)) by Poria et al., the
  dataset. Its annotation CSVs in `data/MELD.Raw/` are from that repo, under GPL-3.0
  (see [data/MELD.Raw/LICENSE](./data/MELD.Raw/LICENSE)).
- The pretrained encoders linked above, from Hugging Face.
