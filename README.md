# Signal Desk: classifying arXiv papers and testing them on a year they were not trained on

Epoch Zero NLP Bootcamp capstone (advanced track).

Signal Desk reads the title and abstract of a research paper and sorts it into one of five arXiv subject areas. It compares a classical baseline, a BiLSTM and a fine-tuned DistilBERT, then stress-tests all three on papers from a different year.

- Live demo: not deployed on Hugging Face Spaces, because Hugging Face now requires a paid plan to create Gradio Spaces. The Gradio app is in `app/` and runs locally (see How to run).
- Fine-tuned model (Hugging Face Hub): https://huggingface.co/KunalP2412/signal-desk-distilbert

## What I built

1. **A dataset I collected myself** from the arXiv API: 3,717 labelled abstracts across 5 classes (2023 papers), plus a separate 434-abstract shifted test set (2025 papers).
2. **Three models trained on the same split and compared with macro-F1:** TF-IDF with Logistic Regression, a BiLSTM in PyTorch, and a fine-tuned DistilBERT.
3. **A stress test** that evaluates all three on the 2025 papers.
4. **An error analysis** of 10 mistakes made by DistilBERT, in the notebook.
5. **A Gradio app** (in `app/`) that returns the top 3 predicted classes with confidence, using the model on the Hugging Face Hub.

## Data sources

All text comes from the [arXiv API](https://info.arxiv.org/help/api/index.html), collected with the `arxiv` Python package on 2026-12-01. No usernames, author names or other personal data were collected. Only the paper ID, title and abstract, label and submission date are stored.

Thank you to arXiv for use of its open access interoperability.

| Class | arXiv category |
|---|---|
| Robotics | cs.RO |
| Software Engineering | cs.SE |
| Mathematics | all math.* subjects |
| Computer Vision | cs.CV |
| Computation and Language | cs.CL |

The label of each paper is its **primary** arXiv category. Papers that only cross-list into a category were discarded.

- **Main set:** papers submitted in 2023, sampled month by month so that all 12 months are represented.
- **Shifted set:** papers submitted in 2025, same 5 classes, never used for training or tuning.

## Cleaning and exploration

Steps applied by `prep_data.py`:

- removed URLs, arXiv category codes (so a text cannot contain its own label) and inline LaTeX math
- dropped texts shorter than 30 words
- removed duplicate texts, and removed any shifted-set text that also appears in the main set
- split the main set 80/10/10 into train, validation and test, stratified by class, with a fixed random seed (42)

| Class | Main set | Shifted set |
|---|---|---|
| Mathematics | 826 | 98 |
| Computer Vision | 751 | 81 |
| Software Engineering | 725 | 94 |
| Computation and Language | 711 | 74 |
| Robotics | 704 | 87 |
| **Total** | **3,717** | **434** |

Split sizes: train 2,973, validation 372, test 372. Abstracts average 173 words (minimum 30, maximum 464). The class distribution chart is in `class_distribution.png`.

## Models

| Model | Setup |
|---|---|
| A: classical baseline | TF-IDF (unigrams and bigrams, English stop words removed, min document frequency 2, sublinear term frequency) feeding a Logistic Regression (C=10, balanced class weights) |
| B: BiLSTM | Trained from scratch in PyTorch. Vocabulary of 12,816 words, 128-dimensional embeddings, bidirectional LSTM with 128 hidden units, dropout 0.4, Adam with learning rate 1e-3, batch size 64, 20 epochs, best epoch chosen by validation macro-F1 |
| C: DistilBERT | `distilbert-base-uncased` fine-tuned with the Hugging Face `Trainer`: max length 256, 4 epochs, batch size 16, learning rate 5e-5, weight decay 0.01, mixed precision, best epoch chosen by validation macro-F1 |

All three models use the same train, validation and test split.

## Results

Macro-F1 on the original 2023 test set and on the shifted 2025 set:

| Model | Val macro-F1 | Test macro-F1 | Shifted macro-F1 | Drop (test - shifted) |
|---|---|---|---|---|
| A: TF-IDF + Logistic Regression | 0.9534 | 0.9613 | 0.9262 | 0.0351 |
| B: BiLSTM | 0.8688 | 0.8780 | 0.8175 | 0.0605 |
| C: DistilBERT (fine-tuned) | 0.9478 | 0.9507 | 0.9311 | 0.0196 |

### Stress test: what dropped and why

The BiLSTM dropped the most, losing 0.061 macro-F1 on the 2025 papers, followed by TF-IDF with 0.035 and DistilBERT with 0.020. A likely reason is that the BiLSTM learns its vocabulary and word meanings only from about 3,000 abstracts written in 2023, so newer terms such as MLLM, agents and LLM-driven are unknown words to it. TF-IDF also depends on the exact words seen in training. DistilBERT was pretrained on a large corpus and splits unfamiliar words into known pieces, which is a plausible reason it held up best. TF-IDF scored highest on the original test set, but DistilBERT had the best score on the shifted set. These results come from a single training run and a shifted set of 434 texts, so the ordering is suggestive and the small gap between TF-IDF and DistilBERT should not be over-read.

### Error analysis

The notebook shows 10 abstracts that DistilBERT classified wrongly, with a one-line guess for each (also saved in `error_analysis.csv`). DistilBERT made 18 errors on 372 test texts (4.8%) and 29 on 434 shifted texts (6.7%). Most mistakes happen at the border between topics. Robotics is the most confused class, since robotics papers often rely on vision, language or mathematical methods. Some of the most confident mistakes are papers whose abstracts read like mathematics or computer vision but were filed under another primary category by their authors, so part of the error is label ambiguity and not only model failure.

## Limitations

- Each model was trained once, so differences of a few thousandths of macro-F1 are not reliable.
- The shifted set only changes the year (2023 to 2025) within arXiv, so it measures time drift and not a change of source.
- The Mathematics class merges all math subject areas, which makes it very easy to separate from the other four.
- Labels are the authors' own choice of primary category, so interdisciplinary papers carry some label noise.
- The optional bonus tasks (LoRA, abstention) were not attempted.

## How to run

The project was built and run on Google Colab with a free T4 GPU.

1. Open `notebooks/NLP_Project.ipynb` in Google Colab and select a GPU runtime. The notebook mounts Google Drive and works inside a project folder there.
2. Install the one extra dependency: `pip install arxiv`. Pandas, scikit-learn, PyTorch and Transformers are already available on Colab.
3. Collect the data (about 6 minutes because of arXiv's rate limit): `python collect_arxiv.py`. This writes `data/main.csv` and `data/shifted.csv`. The CSV files from my run are included in this repo.
4. Clean and split: `python prep_data.py`.
5. Run the notebook cells in order: Model A, Model C (DistilBERT), Model B (BiLSTM), then the results table and error analysis cell. Scores are written to `results.json`.

To run the demo locally: `pip install -r requirements.txt` and then `python app/app.py`. It downloads the model from the Hugging Face Hub.

## Repository contents

| Path | What it is |
|---|---|
| `notebooks/NLP_Project.ipynb` | Full notebook: cleaning, all three models, stress test, error analysis |
| `collect_arxiv.py` | Data collection script |
| `prep_data.py` | Cleaning, class distribution and train/validation/test split |
| `data/` | Collected and cleaned CSV files |
| `results_table.md`, `results_table.csv`, `results.json` | Macro-F1 results |
| `class_distribution.png` | Class distribution of the main and shifted sets |
| `error_analysis.csv` | The 10 analysed errors with explanations |
| `app/` | Gradio app and its requirements |

Trained model weights are not stored in this repo. The DistilBERT model is on the Hugging Face Hub (link above).
