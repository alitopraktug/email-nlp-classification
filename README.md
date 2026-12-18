# Phishing E-mail Classification

Classifies e-mail text into six classes of social-engineering attack, and measures whether balancing the classes with SMOTE helps.

## Results

621 messages, 80/20 stratified split (125 test messages), macro-averaged scores:

| Training data | Model | Accuracy | Precision | Recall | F1 |
|---|---|---|---|---|---|
| Original | Logistic Regression | 0.896 | 0.937 | 0.876 | 0.898 |
| Original | Linear SVM | 0.912 | 0.917 | 0.901 | 0.908 |
| With SMOTE | Logistic Regression | 0.920 | 0.928 | 0.912 | **0.918** |
| With SMOTE | Linear SVM | 0.920 | 0.929 | 0.909 | 0.917 |

SMOTE raised recall for both models. The gap between the best and worst accuracy is only three test messages, so treat the ranking as a hint, not proof.

![Model comparison](outputs/model_comparison_all_metrics.png)

## Data

| Class | Messages |
|---|---|
| non-malicious | 171 |
| phishing | 114 |
| scareware | 100 |
| baiting | 80 |
| malware | 78 |
| pretexting | 78 |

## Method

Text cleaning → stratified split → TF-IDF → optional SMOTE on the training set only → Logistic Regression and Linear SVM → confusion matrices and per-class reports in `outputs/`.

## Run

```bash
pip install -r requirements.txt
python prepare_dataset.py   # builds final_email_dataset.csv from the Excel file
python main.py              # trains, evaluates and writes outputs/
```

## Limits

- The dataset is small and comes from a single source, with one fixed split and no cross-validation.
- Only the message text is used; sender, links and headers are ignored.

**Built with:** Python, pandas, scikit-learn, imbalanced-learn, matplotlib
