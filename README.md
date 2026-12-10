# CYSE 499 Assignment 2 – Movie Review Sentiment Classification

Fine-tuned DistilBERT (`distilbert-base-uncased`) binary classifier (0 = negative, 1 = positive),
trained on 240 imbalanced reviews (180 pos / 60 neg) with a class-weighted loss and head+tail
truncation to 512 tokens.

**Public test accuracy: 65.5%** (macro-F1 0.651). Full details are in `stage1_notebook.ipynb` (sections S1–S6).

## Files
- `stage1_notebook.ipynb` – data analysis, training, evaluation, and write-up
- `model_checkpoint/` – trained model + tokenizer (`save_pretrained` format; weights stored with Git LFS)
- `public_test_predictions.csv` – predictions for `public_test.csv` (`id,predicted_label`)
- `train.csv`, `public_test.csv` – course data
- `requirements.txt` – exact package versions used

## Setup
Tested with Python 3.13 on Windows. Requires Git LFS (the model weights are stored with LFS).

```
git lfs install
git clone https://github.com/omikari/CYSE-499-Assignment2.git
cd CYSE-499-Assignment2
pip install -r requirements.txt
```

Optional NVIDIA GPU: run this **before** `pip install -r requirements.txt`
(or add `--force-reinstall` if CPU torch is already installed):
`pip install torch==2.11.0 --index-url https://download.pytorch.org/whl/cu128`.
The code falls back to CPU automatically.

**If the model fails to load** (e.g. an error about `model.safetensors`), the LFS weights weren't downloaded.
Run `git lfs pull` inside the repo folder. Don't use GitHub's "Download ZIP", since it may not include LFS files.

To run the notebook, open it from the repo folder (it uses relative paths) in VS Code with the Jupyter
extension, or `pip install notebook` and run `jupyter notebook`.

## Reproduce predictions without retraining
1. Open `stage1_notebook.ipynb` and restart the kernel.
2. Run **only the last code cell** (the inference cell). It is self-contained: it loads `model_checkpoint/`,
   predicts `public_test.csv`, writes `public_test_predictions.csv`, and prints the accuracy and confusion matrix.

Works on CPU (a few minutes) or GPU (a few seconds). Expected output: accuracy 0.6550.

## Retraining (not needed)
Running the whole notebook top to bottom retrains the model and **overwrites** `model_checkpoint/`.
GPU training is not bit-exact, so a retrain may differ slightly from the submitted checkpoint.
The submitted results come from the saved checkpoint.