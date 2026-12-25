# Chirograph

**Writer-independent offline signature verification by local stroke matching**

A chirograph was a medieval contract written twice on one parchment and cut apart. It was proved genuine by
checking that the halves matched.

Given a few signatures you know are real, is this new one genuine or forged? The model works for
people it has never seen, runs on a laptop, and comes with a local web app that shows which
strokes don't match.

This started as a Data Science 2 final project, a Siamese CNN in TensorFlow. That original code is
unchanged in [`main.py`](main.py) and [`main.ipynb`](main.ipynb); see [Original project](#original-project).

## Results

Equal error rate (EER, lower is better) on 125 people held out of training. Each decision compares one
known signature with one questioned signature, and the forgeries are skilled ones.

| Test set | SigNet, published | SigNet, retrained here | **This project** | This project, 5 known signatures |
|---|---:|---:|---:|---:|
| BHSig260 Bengali (50 people) | 13.89% | 21.82% | **8.00%** | 5.43% |
| BHSig260 Hindi (60 people) | 15.36% | 13.07% | **7.10%** | 5.28% |
| CEDAR, background removed (15 people) | n/a | 30.50% | **16.67%** | 12.83% |

- **The gap holds up.** Resampling the test writers 1,000 times, the lead over the retrained SigNet has
  a 95% interval of 10 to 18 points on Bengali, 3 to 9 on Hindi and 6 to 21 on CEDAR.
- **It also rejects other people's signatures**, with 2 to 7% EER against SigNet's 24 to 35%. SigNet
  trains only on skilled forgeries, so it never learns this.
- **It is not state of the art.** [DetailSemNet](https://arxiv.org/abs/2511.16364) reports about 2% on both
  BHSig260 sets. Published EERs, like the ones above, pick the threshold on the test pairs. With the
  threshold fixed beforehand on validation writers, this model wrongly accepts 9% / 9% / 17% of skilled
  forgeries and wrongly rejects 7% / 5% / 16% of genuine signatures (Bengali / Hindi / CEDAR).

**Does stroke matching help?** The same model trained without it:

| Test set | Without stroke matching | With | Difference (95% interval) |
|---|---:|---:|---|
| Bengali | 9.19% | **8.00%** | 1.2 points (-0.2 to 2.7) |
| Hindi | 8.89% | **7.10%** | 1.8 points (0.3 to 3.2) |
| CEDAR | 20.09% | **16.67%** | 3.4 points (-0.5 to 7.6) |

It is better on all three, but only the Hindi gap is clearly more than chance. It also roughly halves
errors on other people's signatures (9.0% to 4.2%, 6.6% to 2.2%, 13.1% to 7.1%). Most of the lead over
SigNet comes from the rest of the recipe: a pretrained backbone, learning from every pair in a batch,
and hard negatives. To reproduce, train with `--model strokematch-global` or `--model signet
--writers-per-batch 8 --synthetic-per-batch 0 --steps 3000 --eval-every 300 --patience 99`, evaluate, then
run `scripts/compare.py`.

How the two SigNet columns differ: the published figures use other random writer splits and train one
model per dataset. The retrained one is a control, trained on the same people, images and augmentation
as this project's model and tested on the same pairs. Its first layer uses stride 4 instead of 1 so
that it can train on a laptop, which may be why it does worse than the paper on Bengali.

## Try it

Needs [uv](https://docs.astral.sh/uv/) and Python 3.11 or newer.

```bash
uv sync
scripts/download_data.sh                                             # about 300 MB, then preprocessing
uv run python -m chirograph.train --steps 2500 --out runs/strokematch
uv run python -m chirograph.evaluate runs/strokematch                 # test results, and calibrates the app
uv run python -m chirograph.server                                    # http://127.0.0.1:8000
```

In the app, add one to five known signatures and one to check, by uploading, dropping or drawing.
Everything runs locally and no image leaves your computer.

For an illustrated explanation of what this is and how it was built, open `docs/index.html` in a browser.

Run the tests with `uv run pytest`.

## How it works

1. **Preprocessing** (`chirograph/preprocess.py`) reduces every image to a clean ink map: even out the
   lighting, separate ink from paper, drop specks, crop, and centre without distorting the shape.
2. **Model** (`chirograph/models.py`). An ImageNet-pretrained ResNet-18 gives each signature one global
   vector and a grid of local stroke features. To compare two signatures, every inked patch looks for
   its best match near the same place in the other. Average patch agreement and global similarity
   combine into one score.
3. **Training** (`chirograph/train.py`). Each batch holds several writers' genuine and forged
   signatures, and learns from every pair among them, including the most confusable signatures of
   *different* people. Procedurally drawn writers (`chirograph/synthetic.py`) teach it that unusual
   marks can differ too.
4. **Decision**. The threshold comes from separate validation writers, never from test writers.

Matching local strokes follows the idea in [DetailSemNet](https://arxiv.org/abs/2511.16364) (ECCV 2024),
with a simpler soft match in place of its optimal-transport step.

## Why not just quote CEDAR accuracy?

SigNet reports 100% on CEDAR. CEDAR's genuine signatures were scanned with a grey textured background
and its forgeries with a nearly white one, so a model can score perfectly by recognising the scan.

`scripts/leak_check.py` measures this by classifying **single images, with no reference signature**,
from six brightness statistics. That should be impossible.

| CEDAR images | Accuracy on unseen writers (chance is 50%) |
|---|---:|
| Raw scans | 100.0% |
| After this project's preprocessing | 61.1% |

What's left after preprocessing is probably mostly pen thickness and ink density, so training also
varies stroke width at random. BHSig260 images are pure black and white and don't have the
background problem, which makes them the fairer comparison with SigNet.

## Data

| Dataset | Writers | Per writer | Train / validation / test writers |
|---|---:|---|---|
| BHSig260 Bengali | 100 | 24 genuine, 30 forged | 42 / 8 / 50 |
| BHSig260 Hindi | 160 | 24 genuine, 30 forged | 88 / 12 / 60 |
| CEDAR (Latin script) | 55 | 24 genuine, 24 forged | 34 / 6 / 15 |

Test pairs follow the published protocol: all 276 genuine pairs and every genuine-forged pair for each
writer. Both datasets are for research; check their terms before any other use. In BHSig260, Hindi
writer 123's genuine files are misnamed as writer 124, so writers are identified by folder.

## Limitations

- **A screening aid, not proof.** At these error rates a person should review anything that matters.
- **Latin-script signatures are the weakest.** The model saw only 34 such writers, and with 15 test
  writers the CEDAR figure is uncertain (95% interval 9 to 24%). More Latin-script writers would
  probably help more than a bigger model.
- **Pen on paper only.** All real training data is scanned pen signatures. Signatures drawn with a mouse or
  finger work in the app, but their accuracy hasn't been measured.
- **Image size and margins nudge the score.** On 104 signatures from validation writers, enlarging, shrinking or
  adding margins moved 2 to 5 across the cut-off per change. None went straight from "Likely genuine" to
  "Likely forged". Scan at a similar size and crop where you can.
- **One training run.** The intervals cover the choice of test people, not the randomness of training.
- **Validation was optimistic.** Bengali EER was 1.5% on 8 validation writers and 8.0% on 50 test writers.
  Judge changes on many writers.

## Original project

**Signature Verification Using Siamese Convolutional Neural Network**, Data Science 2 final project by
Tres Ynman Abanilla, Arturo Andres De Silva, Radian Navarro, Drexler Reyes, Louis Evan Gabriel Viñas
and Josh Gareth Yao.

It needs Python 3.10 (TensorFlow 2.10 has no Apple Silicon build) and a `dataset/` folder with one
folder of genuine signatures per person, such as `001/`, and one of forgeries, such as `001_forg/`.

```bash
pip install -r requirements.txt
python main.py
```

Each run writes its model, metrics and plots to `models/siamese_experiment_XX/`. Two things to know when
reading its scores: the test writers are also used for early stopping and for choosing the threshold,
so results are optimistic; and with fewer than 90 writers the test set shrinks, down to a single
writer if there are 81 or fewer.
