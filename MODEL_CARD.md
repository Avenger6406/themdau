# Model card: ThêmDấu diacritics restorer

## What it does

Takes Vietnamese typed without diacritics ("nam nay toi nam nha") and chooses, for every syllable, one
of the forms that syllable can take in correctly written Vietnamese ("năm nay tôi nằm nhà"). It returns
the probability of each choice and up to three alternatives, so a reader can see where it hesitated.

- Version: 1.0.0, trained on 6 December 2026.
- Author: Cao Sơn Tùng Dương.
- Files: `models/themdau.onnx` (int8, what the API serves), `models/vocab.json` (the 20,000 input
  syllables and their forms), `models/model.json` (size, parity and accuracy figures read by the API).
- Code: MIT. Weights: CC BY-SA 4.0, because they were learned from CC BY-SA text (and CC0 text).

## Architecture

A tagger over candidates, not a text generator: it can only pick among real forms of what was typed,
so it never changes letters, only marks. At serving time its probabilities are combined with a bigram
language model over the same forms (shallow fusion, weight 1.0 chosen on the validation sets), and
forward-backward gives each word's most probable form.

| Part | Size |
|---|---|
| Input embedding | 20,002 syllables (20,000 + padding + unknown) × 128 |
| Encoder | BiLSTM, 2 layers, 192 units each way, dropout 0.2 |
| Projection | 384 → 128 |
| Output | 6,115 form embeddings × 128, plus a bias per form |
| Scoring | dot product of the position vector with each candidate form, impossible forms masked out |
| Parameters | 4,780,771 |

## Training

- Data, first pass: 1,000,000 passages of up to 48 syllables (29.2 million syllables) from viwik18,
  a cleaned dump of Vietnamese Wikipedia (August 2018): lowercase, digits spelled out, no punctuation.
  The labels come from the text itself: strip the marks, learn to put them back.
- Data, second pass: the same Wikipedia passages, with 40 of every 256 examples drawn from 4,562
  Vietnamese sentences contributed to Mozilla Common Voice (CC0). After the first pass the model was
  right on 92.2 % of Wikipedia syllables that need a choice but only 73.2 % of everyday ones,
  because an encyclopedia rarely uses first-person pronouns or spoken particles. After the second pass:
  92.8 % and 82.7 %.
- Vocabulary: the 20,000 most common unmarked syllables of the Wikipedia text; for each, the forms seen
  at least 5 times and in at least 0.1 % of its uses, most frequent first, at most 16. 85 % of
  syllables have more than one form.
- Objective: cross-entropy over each syllable's candidate forms; syllables with one form are skipped.
- Optimizer: AdamW (weight decay 0.01 on LSTM and projection weights), batch 256, linear warm-up then
  cosine decay, gradient clipping at 1.0. First pass: 3,600 steps from 3e-3. Second pass: a warm
  restart, 3,600 steps from 1e-3.
- Compute: 149 minutes for both passes on 2 CPU cores, no GPU. Seeds fixed; `train/train.py` reproduces both passes.
- Model selection: every 300 steps on 5,000 held-out Wikipedia passages; in the second pass on the
  mean of that and 500 held-out Common Voice sentences.

## Evaluation

Three test sets, never used for training or model selection, scored through the same pipeline the API
serves (tokenizing, scoring, copying letter case back):

- **test-news**: all 3,323 sentences of UD Vietnamese-VTB (news text, CC BY-SA 4.0), with capitals and
  punctuation. A different source and style from the training data.
- **test-everyday**: 500 Common Voice sentences held out from training (everyday and spoken language).
- **test-wiki**: 10,000 Wikipedia passages from a part of viwik18 not used for training or validation.

Share of words restored exactly right:

| Method | test-news | test-everyday | test-wiki |
|---|---:|---:|---:|
| Most frequent form | 65.5 % | 60.4 % | 76.8 % |
| Bigram + Viterbi | 87.6 % | 83.3 % | 95.0 % |
| BiLSTM alone, int8 | 86.1 % | 82.9 % | 94.5 % |
| **BiLSTM int8 + bigram (shipped)** | **88.7 %** | **85.5 %** | **95.6 %** |

The network alone trails the bigram by 0.4 to 1.5 points; fused with it, it leads by 0.7 to 2.2.

Teencode (the rule layer in front of the model) is measured separately: 47 chat messages written by
hand (`tests/data/teencode.tsv`) with the rewriting on and off, and the number of words it changes in
the three ordinary test sets, where every change is a mistake. Words right on the chat messages: 49.0 %
with the rewriting off, 88.0 % with it on. Rewrites on ordinary text: 5 of 61,821 news words (all "sv"
for sinh viên, which happened to be right), none of 3,843 everyday words, and 221 of 270,194 Wikipedia
words (0.08 %; that text is all lowercase, so initials such as "j" or "k" look like chat shorthand).

Full tables, speed and the most common mistakes: [results/README.md](results/README.md).

## Export and quantization

Exported with `torch.onnx.export` (opset 17, dynamic sequence length) and quantized with ONNX Runtime
dynamic int8 quantization: 22.0 MB becomes 7.7 MB. On 1,000 validation passages the fp32 graph differs
from PyTorch by at most 1.2e-6 in probability, and the int8 model makes the same choice as PyTorch for
99.8 % of syllables that need one. The bigram table ships pruned to pairs seen at least twice (4.4 MB).

## Intended use

Restoring marks in informal Vietnamese typed on keyboards without an input method: notes, messages,
search queries, old documents typed without marks. A person should read the result, helped by the
underlined unsure words, before it is published or sent.

## Not intended for

- Text where a wrong mark changes a legal, medical or financial meaning, without a human check.
- Deciding anything about the person who wrote the text.

## Limits and known failure modes

- Style: the model learned from encyclopedic text and a few thousand everyday sentences, not from real
  chats. Spoken particles at the end of a message (*nè*, *nha*) and slang are its weakest point, and
  *nè* cannot be produced at all because it is too rare in Wikipedia to be in the vocabulary.
- Vocabulary: only the 20,000 most common unmarked syllables are known. Anything else, such as rare
  words and many foreign names, is copied unchanged.
- Rare forms: a form seen fewer than 5 times in Wikipedia, or in under 0.1 % of uses, can never be
  chosen.
- Names: proper names that are also common words ("Nam", "Hà", "Mai") are a typical mistake, because
  the training text was lowercased and capital letters are not used as a clue.
- Teencode: only listed shorthand and three spelling patterns are rewritten; ambiguous shorthand
  ("bn": bạn or bao nhiêu, "lun": luôn or lùn) is left as typed.
- Context: sentences longer than 48 syllables are cut into windows, losing context at each cut. Marks
  the user typed are kept, but the model does not use them as context.
- Data age: Wikipedia of 2018. Newer words and names are missing.

## Privacy

The API keeps no text: nothing typed is logged or stored. The model runs entirely on the server's CPU
and calls no outside service.
