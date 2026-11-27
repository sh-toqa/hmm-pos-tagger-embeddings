# POS Tagging with an HMM and Sparse vs. Dense Word Representations

A from-scratch study of part-of-speech tagging on the [CoNLL-2000](https://huggingface.co/datasets/eriktks/conll2000) corpus. It builds three kinds of word representation (PPMI, TF-IDF and Word2Vec), a Hidden Markov Model tagger with Viterbi decoding, and then uses the representations to help the tagger with words it has never seen.

Everything is implemented in **Python and NumPy** (plus pandas for tables and Matplotlib for plots), with no NLP or machine-learning libraries, autodiff or pretrained embeddings. Hugging Face `datasets` is used only to download the corpus.

## Highlights

- **Word2Vec from scratch:** skip-gram with negative sampling, with hand-derived gradients checked against numerical differences (max error 7.8 × 10⁻¹¹), minibatch SGD and early stopping.
- **HMM tagger:** add-k smoothing, `<UNK>` handling learned from rare training words, and log-space Viterbi decoding in O(n·T²).
- **Embedding-assisted decoding:** unknown words are scored by which known words fit their position in the sentence, which improves unknown-word accuracy with each of the three representations.
- **Careful evaluation:** every hyperparameter is chosen on a validation split, the test set is used once, and results are reported separately for known and unknown words, with error analysis.

## Results

Test set: 2,012 sentences, 47,377 tokens, of which 4,838 (10.2%) are unknown words.

| System | All tokens | Known words | Unknown words | Unknown tokens fixed / broken |
|---|---|---|---|---|
| HMM baseline (`<UNK>` only) | 93.46% | 98.09% | 52.75% | n/a |
| **+ PMI evidence** | **93.76%** | 98.11% | **55.50%** | 455 / 322 |
| + TF-IDF evidence | 93.64% | 98.09% | 54.46% | 195 / 112 |
| + Word2Vec evidence | 93.70% | 98.09% | 55.08% | 318 / 205 |

- Known words are easy (98.1%); unknown words are the HMM's real weakness.
- All three representations help on unknown words. PMI helps most (+2.7 points), because exact neighbour statistics separate numbers and plural nouns well. Word2Vec is best at telling common nouns from names, but blurs singular and plural. TF-IDF captures topic rather than grammatical role, so it helps least.
- The tagger only sees the context of an unknown word, never the word itself. An earlier experiment that used word shape (capitals, suffixes, digits) reached 80.1% on unknown words, so word form is a stronger clue. Combining the two is the natural next step.

## How it works

### Part 1: Word representations

| Representation | Each word is described by | Shape | Sparsity |
|---|---|---|---|
| PPMI | positive PMI with the words within ±1 position | 9,114 × 9,114 | 99.83% |
| TF-IDF | tf × idf over training sentences ("documents") | 9,114 × 8,043 | 99.78% |
| Word2Vec (SGNS) | a learned 50-dimensional vector | 9,114 × 50 | dense |

- The PPMI window (±1) was chosen on validation by how often a word's nearest neighbours share its usual POS tag.
- Word2Vec hyperparameters (dimension 50, window 2, 10 negative samples, learning rate 0.025) were chosen from five validation runs. Training ran for 7 epochs, and early stopping kept epoch 5 (lowest validation loss, 2.381).

![Word2Vec training and validation loss](assets/w2v_loss.png)

### Part 2: HMM tagger

A bigram HMM estimated by counting tag starts, transitions, sentence ends and emissions, with add-k smoothing. Words seen once in training are mapped to `<UNK>`, so the model learns which tags unseen words tend to have. The smoothing constants (`k_trans = 1.0`, `k_emit = 0.001`) were chosen on validation. Decoding uses Viterbi in log space.

### Part 3: Embedding-assisted HMM

An unknown word has no vector, but its **neighbours** usually do. For each unknown word:

1. Each representation scores every known word by how well it fits that position:
   - **PMI:** the sum of PPMI with the neighbours.
   - **TF-IDF:** cosine similarity to the neighbours' average vector.
   - **Word2Vec:** the skip-gram probability of producing the neighbours, using a full softmax.
2. The top-*K* known words **vote** with their usual tags: P<sub>emb</sub>(t | u).
3. Bayes' rule turns the vote into emission evidence, which is added to the `<UNK>` emission with weight β:

   log e(t, u) = log P(`<UNK>` | t) + β · [log P<sub>emb</sub>(t | u) − log P(t)]

*K* and β are tuned on validation for each representation. With β = 0 the system is exactly the baseline, and known words are never affected.

## Repository structure

```
.
├── pos_tagging_hmm_embeddings.ipynb   # the full study: code, outputs and discussion
├── assets/
│   └── w2v_loss.png                   # Word2Vec loss curves (used in this README)
├── requirements.txt
├── .gitignore
└── README.md
```

## Running it

```bash
git clone <https://github.com/sh-toqa/hmm-pos-tagger-embeddings>
cd hmm-pos-tagger-embeddings
pip install -r requirements.txt
jupyter notebook pos_tagging_hmm_embeddings.ipynb
```

Run the notebook from top to bottom. The first code cell downloads CoNLL-2000 from Hugging Face; the train/validation split uses a fixed seed (42), so results are reproducible. Training Word2Vec on a CPU is the slowest step.

The notebook also writes these files to the working directory (they are git-ignored):

| File | Contents |
|---|---|
| `vocab.json`, `tags.json` | vocabulary (word IDs) and tag list |
| `w2v.npy` | trained Word2Vec embeddings, row *i* = word ID *i* |
| `w2v_config.json` | chosen hyperparameters and tuning results |
| `w2v_comparison.json` | nearest neighbours for the query words |
| `w2v_loss.png` | loss curves |

## Limitations and next steps

- **Combine word shape with context evidence:** the biggest expected gain for unknown words.
- Use **position-aware contexts** (separate left and right neighbours) for PMI and Word2Vec.
- Train the representations on a **larger unlabelled corpus**, which should help Word2Vec most.
- Try a **trigram HMM** or interpolated smoothing.
- The Word2Vec search covered five configurations, not a full grid.

## Acknowledgements

Built as a team project for a natural language processing course at the Faculty of Engineering, Alexandria University. Dataset: CoNLL-2000 shared task (Tjong Kim Sang & Buchholz, 2000), via the Hugging Face `eriktks/conll2000` dataset.
