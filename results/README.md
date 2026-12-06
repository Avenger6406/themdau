# Results

Written by `python train/evaluate.py --torch`. Every method runs through the same `Restorer`
pipeline that serves the API, on text it never saw in training: the numbers a user gets.
Speed is one CPU thread, whole pipeline included (tokenizing, scoring, case matching).

## test-news

3,323 sentences from UD Vietnamese-VTB (news), with capitals and punctuation: 61,821 words, 57,372 of them with more than one possible form.

| Method | Words right | Words needing a choice | Whole sentences right | Words per second |
|---|---:|---:|---:|---:|
| Most frequent form | 65.46 % | 62.95 % | 1.47 % | 17,648 |
| Bigram + Viterbi | 87.59 % | 86.81 % | 22.06 % | 18,213 |
| BiLSTM, PyTorch | 86.12 % | 85.22 % | 16.67 % | 5,565 |
| BiLSTM, ONNX | 86.12 % | 85.22 % | 16.67 % | 11,670 |
| BiLSTM, ONNX int8 | 86.13 % | 85.23 % | 16.52 % | 16,295 |
| BiLSTM int8 + bigram (shipped) | 88.71 % | 88.02 % | 23.98 % | 1,226 |

Unsure words: the page underlines a word when the model gives its choice less than 85% probability. Here that is 9.43 % of words, and they hold 44.30 % of the mistakes; the words it was sure about are right 92.67 % of the time.

Most common mistakes of the shipped model:

| Should be | Wrote | Times |
|---|---|---:|
| bà | ba | 84 |
| chị | chỉ | 64 |
| nhưng | những | 61 |
| hải | hai | 51 |
| lan | lần | 42 |
| thanh | thành | 39 |
| cô | có | 38 |
| con | còn | 36 |
| nhu | như | 36 |
| tôi | tới | 35 |
| nam | năm | 35 |
| tùng | từng | 34 |

## test-everyday

500 held-out Common Voice sentences: everyday and spoken Vietnamese, with capitals: 3,843 words, 3,676 of them with more than one possible form.

| Method | Words right | Words needing a choice | Whole sentences right | Words per second |
|---|---:|---:|---:|---:|
| Most frequent form | 60.37 % | 58.73 % | 4.20 % | 9,684 |
| Bigram + Viterbi | 83.32 % | 82.73 % | 35.80 % | 21,355 |
| BiLSTM, PyTorch | 82.96 % | 82.34 % | 35.20 % | 3,487 |
| BiLSTM, ONNX | 82.96 % | 82.34 % | 35.20 % | 10,186 |
| BiLSTM, ONNX int8 | 82.93 % | 82.32 % | 34.80 % | 18,660 |
| BiLSTM int8 + bigram (shipped) | 85.51 % | 85.01 % | 38.80 % | 1,191 |

Unsure words: the page underlines a word when the model gives its choice less than 85% probability. Here that is 12.33 % of words, and they hold 43.99 % of the mistakes; the words it was sure about are right 90.44 % of the time.

Most common mistakes of the shipped model:

| Should be | Wrote | Times |
|---|---|---:|
| con | còn | 10 |
| cô | có | 8 |
| trinh | trình | 7 |
| hồn | hơn | 5 |
| có | cô | 5 |
| đó | do | 5 |
| lắm | làm | 5 |
| cũng | cùng | 4 |
| mày | máy | 4 |
| tao | tạo | 4 |
| vừa | vua | 4 |
| sợ | số | 4 |

## test-wiki

10,000 held-out Wikipedia passages, lowercase without punctuation like the training text: 270,194 words, 222,797 of them with more than one possible form.

| Method | Words right | Words needing a choice | Whole sentences right | Words per second |
|---|---:|---:|---:|---:|
| Most frequent form | 76.79 % | 72.00 % | 9.75 % | 26,317 |
| Bigram + Viterbi | 94.96 % | 94.04 % | 47.86 % | 24,067 |
| BiLSTM, PyTorch | 94.48 % | 93.45 % | 44.85 % | 6,964 |
| BiLSTM, ONNX | 94.48 % | 93.45 % | 44.85 % | 13,748 |
| BiLSTM, ONNX int8 | 94.47 % | 93.45 % | 44.83 % | 21,795 |
| BiLSTM int8 + bigram (shipped) | 95.64 % | 94.87 % | 52.47 % | 1,333 |

Unsure words: the page underlines a word when the model gives its choice less than 85% probability. Here that is 3.91 % of words, and they hold 44.70 % of the mistakes; the words it was sure about are right 97.09 % of the time.

Most common mistakes of the shipped model:

| Should be | Wrote | Times |
|---|---|---:|
| bà | ba | 104 |
| sư | sự | 97 |
| sáu | sau | 83 |
| thanh | thành | 80 |
| hải | hai | 75 |
| nam | năm | 60 |
| xắp | xấp | 60 |
| cổ | có | 59 |
| la | là | 58 |
| cô | có | 55 |
| tự | từ | 54 |
| sau | sáu | 50 |

## Teencode

47 chat messages written by hand (`tests/data/teencode.tsv`), typed
without marks and in teencode, against the standard text. A word counts as right
when it appears, in order, in the output.

| Shipped model | Words right | Whole messages right |
|---|---:|---:|
| Teencode rewriting off | 48.97 % | 0.00 % |
| Teencode rewriting on | 88.01 % | 44.68 % |

Rewrites on ordinary text, where every one is a mistake:

- test-news: 5 of 61,821 words (0.008%). Most common: sv (5).
- test-everyday: 0 of 3,843 words (0.000%). Most common: none.
- test-wiki: 221 of 270,194 words (0.082%). Most common: k (62), j (59), r (29), ji (18), ko (10), dt (8), z (6), ak (5).

## Export

4,780,771 parameters. ONNX fp32 22.01 MB, int8 7.69 MB. On 1,000 validation passages the fp32 graph differs from PyTorch by at most 1.2e-06 in probability and makes the same choice 100.00 % of the time; int8 makes the same choice 99.84 % of the time (syllables that need a choice).
