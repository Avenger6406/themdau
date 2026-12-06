# ThêmDấu

Type Vietnamese without diacritics, teencode included, and get it back with them. A neural network
trained from scratch with PyTorch, exported to ONNX, quantized to int8 and served on one CPU thread.

![The ThêmDấu page: marks the model added in red, rewritten teencode in red, unsure words underlined](docs/screenshot.png)

*The underlined "qua" at the end is a real mistake ("quá" was meant). The model was only 69 % sure, so
the page flags it, and a click offers "quá".*

```text
typed     Toi nam o nha ca nam nay
restored  Tôi nằm ở nhà cả năm nay                   I have been lying at home all year

typed     hnay mk ko di hc dc, o nha thui
restored  hôm nay mình không đi học được, ở nhà thôi    today I can't go to class, staying home
```

The two "nam" in the first line are different words: *nằm* (to lie down) and *năm* (year). Only the
words around each one can tell them apart, and that is the whole problem.

## Results

Share of words restored exactly right, on text that was never used for training or for choosing the
model, through the same pipeline the API serves:

| Method | News (UD VTB) | Everyday sentences (Common Voice) | Wikipedia (held out) |
|---|---:|---:|---:|
| Most frequent form of each syllable | 65.5 % | 60.4 % | 76.8 % |
| Bigram language model + Viterbi | 87.6 % | 83.3 % | 95.0 % |
| BiLSTM alone (int8 ONNX) | 86.1 % | 82.9 % | 94.5 % |
| **ThêmDấu: BiLSTM + bigram (shipped)** | **88.7 %** | **85.5 %** | **95.6 %** |

The network alone does not beat the bigram baseline: it is 0.4 to 1.5 points behind on every test set.
Two CPU cores for two and a half hours of training is not enough to outdo exact counts over the same
29 million words. But the two make different mistakes, so the shipped restorer combines them, and the
combination beats the bigram on all three: by 1.1 points on news, 2.2 on everyday sentences and 0.7
on Wikipedia. The combination is tuned on validation text only; the test sets were never used to
choose anything. The page underlines about 1 word in 10 of the news text as unsure, and those words
hold 44 % of the mistakes.

![Word accuracy of the four methods on the three test sets](results/accuracy.png)

[results/README.md](results/README.md) has the rest: words that need a choice, whole sentences, speed,
the PyTorch and fp32 versions, the most common mistakes, and the teencode measurements.

## How it works

```mermaid
flowchart LR
    A["hnay mk ko di hc dc"] --> B["teencode rules<br/>hnay → hôm nay, mk → mình,<br/>ko → không, dc → được"]
    B --> C["BiLSTM, 2 layers:<br/>a probability for each<br/>real form of each syllable"]
    B --> D["bigram model:<br/>how likely each form is<br/>after the previous one"]
    C --> E["combined, then<br/>forward-backward"]
    D --> E
    E --> F["hôm nay mình không đi học được"]
```

**Choosing, not generating.** Every Vietnamese syllable typed without marks has a short list of real
forms: *ma* can be ma, má, mà, mả, mã or mạ. The model reads the whole sentence in both directions and,
for each syllable, scores only that syllable's forms (a dot product between its position vector and
each form's embedding; impossible forms are masked). So it cannot invent text: marks change, letters
never do. It also knows when it hesitates: the page underlines choices below 85 % and offers the
other forms.

**Two models, combined.** The bigram model counts which form follows which in the training text. The
restorer adds the network's log-probabilities to the bigram's (weighted 1.0, the best of six weights
on the validation sets), runs forward-backward over each sentence, and picks the most probable form of
each word, which maximizes the expected number of words right. Speech recognition calls this shallow
fusion. The probabilities that come out still drive the underlines. The bigram table ships pruned to
pairs seen at least twice: 4.4 MB next to the 7.7 MB network.

**Data that labels itself.** Take correctly written text, strip the marks, learn to put them back.
The first pass trains on 1,000,000 passages (29 million syllables) of [viwik18](https://github.com/NTT123/viwik18),
a cleaned dump of Vietnamese Wikipedia.

**Then the text people actually type.** After that pass the model was right on 92.2 % of the
Wikipedia syllables that need a choice, but on only 73.2 % of the same in everyday sentences: an
encyclopedia hardly ever says *tôi*, *bạn* or *nhé*. The second pass mixes 4,562 everyday sentences
contributed to [Mozilla Common Voice](https://commonvoice.mozilla.org) (CC0) into every batch, and keeps
the checkpoint with the best average of the two validation sets, so neither kind of text is traded away
for the other. Everyday accuracy rose to 82.7 % and Wikipedia to 92.8 %.

![Validation accuracy during the two passes, against the bigram baseline](results/learning.png)

**Teencode first.** Before the model runs, a small rule layer (`src/themdau/teencode.py`) rewrites
chat shorthand into standard words: about 90 listed forms ("ko", "dc", "mk", "ntn", "hnay"), stretched
letters ("nhaaaa" becomes "nha"), and *w*, *f*, *j* written for *qu*, *ph*, *gi* ("wen" becomes "quen").
A listed form is spelled in full; anything else still gets its marks from the model, so "wa" can become
*qua* or *quá*. It is deliberately conservative: shorthand that is also a word (*lun* is also *lùn*,
*hông* is also the hip) is left alone, capitals are treated as acronyms, and numbers ("5k") and
initials ("J. K.") are not touched. On 47 chat messages written by hand, words right go from 49.0 % with
the rewriting off to 88.0 % with it on; on the 61,821 words of the news test set it rewrote 5, all "sv"
where the paper meant *sinh viên*, and on the everyday test set none.

**Baselines first.** Before any training, two counting methods built from the same text set the bar:
the most frequent form of each syllable, and a bigram language model (interpolated absolute
discounting) decoded with Viterbi, given the same mixture of Wikipedia and everyday sentences. A model
only counts as working if it beats both on text none of them saw, and the network alone did not.

**Serving without PyTorch.** PyTorch is for training only. `train/export.py` exports the model with
`torch.onnx.export`, checks it against PyTorch, and quantizes it to int8 with ONNX Runtime: 22.0 MB
becomes 7.7 MB, and on 1,000 validation passages the int8 model makes the same choice as PyTorch for
99.8 % of the syllables that need one. The API and the Docker image run on ONNX Runtime and NumPy.
With the fusion, one CPU thread restores about 1,200 words a second, around 25 ms for a 30-word
message; the network alone does about 20,000.

## Run it

You need [uv](https://docs.astral.sh/uv/). The trained model is in the repository, so there is nothing
to train first.

```sh
./run.sh          # macOS, Linux
.\run.ps1         # Windows PowerShell
```

Then open <http://localhost:8001>. With Docker instead: `docker compose up --build`, same address.

The API:

```sh
curl -s localhost:8001/api/restore -H 'content-type: application/json' \
     -d '{"text": "hnay troi dep wa"}'
```

answers with the restored text and, for every word, the form chosen, its probability, the other
readings, and whether it was rewritten from teencode (send `"teencode": false` to turn that off).
Interactive docs are at `/api/docs`; `/api/model` describes the model being served.

## Train it again

```sh
uv venv .venv-train --python 3.13
uv pip install --python .venv-train -r requirements-train.txt \
   --extra-index-url https://download.pytorch.org/whl/cpu
uv pip install --python .venv-train -e .
. .venv-train/bin/activate

python train/prepare_data.py       # downloads the three corpora, builds data/ (a few minutes)
python train/train.py --steps 3600                                       # first pass
python train/train.py --resume --everyday --everyday-batch 40 \
                      --steps 3600 --lr 1e-3 --seed 2027                 # second pass
python train/export.py             # ONNX fp32 and int8, parity checks, the bigram table
python train/evaluate.py --torch   # results/README.md, results/metrics.json, models/model.json
python train/charts.py             # results/*.png
```

Each pass takes about 75 minutes on 2 CPU cores (149 minutes for both here). Seeds are fixed. The
corpora are downloaded, never committed.

## Engineering

- **Tests.** Unit tests for text handling, teencode rules, the restorer and the API (with a stand-in
  model); quality checks on the shipped model (20 everyday sentences and 47 chat messages written by
  hand); and a training smoke test that trains 30 steps on a toy corpus, exports to ONNX and checks
  that ONNX and PyTorch agree.
- **CI** (GitHub Actions, every action pinned to a commit SHA): ruff, mypy in strict mode and pytest;
  the training smoke test with CPU PyTorch; the Docker image built, smoke-tested, checked to run as
  non-root, scanned with Trivy and given an SBOM. A security workflow runs CodeQL, gitleaks, pip-audit
  and zizmor. Releases push the image to GHCR and sign it with cosign.
- **Container.** `python:3.13-slim`, no PyTorch and no pip, an unprivileged user, a read-only root
  filesystem and a health check.
- **Kubernetes** (`deploy/k8s`). Two replicas whose readiness probe runs a real restore, a
  HorizontalPodAutoscaler from 2 to 10 replicas on CPU, a PodDisruptionBudget, and a NetworkPolicy
  that admits traffic only from the ingress controller and allows no egress.
- **API.** 5,000 characters per request, a per-client rate limit, a strict Content-Security-Policy.
  Text is never logged or stored.

## Limits

- Everyday and chat text is the weakest. The model learned from Wikipedia and a few thousand everyday
  sentences, not from real chats: particles such as *nè* or *nha* at the end of a message trip it up,
  and short sentences full of ambiguous words can go wrong entirely. "Nam nay toi nam nha" comes out
  as "Năm này tới năm nhà" instead of "Năm nay tôi nằm nhà".
- Only the 20,000 most common unmarked syllables are known, with the forms seen often enough in
  Wikipedia. Other words, such as rare words and many foreign names, are copied unchanged.
- Proper names that are also common words (*Nam*, *Hà*, *Mai*) are a typical mistake: the training
  text was lowercase, so capitals are not used as a clue.
- The teencode list covers common shorthand only, and leaves ambiguous forms alone (see above).
- Sentences longer than 48 syllables are cut into windows and lose context at each cut.

More in the [model card](MODEL_CARD.md).

## Layout

```text
src/themdau/    the service: text handling, teencode rules, restorer, API, the web page
train/          data, model, training, baselines, export, evaluation, charts
tests/          unit and API tests, quality checks on the shipped model
models/         the shipped int8 model, its vocabulary and its card data
results/        metrics, charts and the full results report
deploy/k8s/     Kubernetes manifests
```

## Licenses

- Code: MIT, see [LICENSE](LICENSE).
- Model weights in `models/`: learned from Vietnamese Wikipedia text (CC BY-SA) and Common Voice
  sentences (CC0), so released under [CC BY-SA 4.0](https://creativecommons.org/licenses/by-sa/4.0/).
- Data, downloaded by `train/prepare_data.py` and not included here:
  [viwik18](https://github.com/NTT123/viwik18) (Vietnamese Wikipedia, CC BY-SA),
  [Common Voice](https://github.com/common-voice/common-voice) Vietnamese sentences (CC0) and
  [UD Vietnamese-VTB](https://github.com/UniversalDependencies/UD_Vietnamese-VTB) (CC BY-SA 4.0).
- Fonts: [Be Vietnam Pro](https://github.com/bettergui/BeVietnamPro) and
  [Noto Serif](https://github.com/notofonts/latin-greek-cyrillic), SIL Open Font License 1.1.
