| Model | Val macro-F1 | Test macro-F1 | Shifted macro-F1 | Drop (test - shifted) |
|---|---|---|---|---|
| A: TF-IDF + Logistic Regression | 0.9534 | 0.9613 | 0.9262 | 0.0351 |
| B: BiLSTM | 0.8688 | 0.878 | 0.8175 | 0.0605 |
| C: DistilBERT (fine-tuned) | 0.9478 | 0.9507 | 0.9311 | 0.0196 |