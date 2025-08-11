
# Fine-Tuning DistilBERT for Sentiment Analysis 

## 📌 Overview

This project fine-tunes **[DistilBERT](https://huggingface.co/distilbert-base-uncased)** for the following classification tasks:

* **Sentiment Analysis** → Binary classification (Positive / Negative) using **SST-2** dataset.

The implementation is done in a Jupyter Notebook and uses the **Hugging Face Transformers** & **Datasets** libraries.

---

## 🚀 Features

* Load & explore datasets from Hugging Face Hub
* Tokenize text for DistilBERT
* Fine-tune with Hugging Face `Trainer`
* Track metrics: **Accuracy** & **Weighted F1-score**
* Save & reload trained models for local inference
* CPU/GPU compatible

---

## 📂 Project Structure

```
.
├── fine_tune_distilbert.ipynb   # Main notebook with training code

├── distilbert-finetune/         # Saved model folder (created after training)

├── README.md                    # Project documentation

```

---

## 📊 Dataset

| Task      | Dataset Name    | Labels                                    |
| --------- | --------------- | ----------------------------------------- |
| Sentiment | glue/sst2       | 0 = Negative, 1 = Positive                |


---

## ⚙️ Installation

```bash
pip install -U transformers datasets accelerate evaluate
```

---

## 🛠️ Training


```python
from datasets import load_dataset
ds = load_dataset("glue", "sst2")
```
Full training is handled with `Trainer` using:

* Tokenization with `AutoTokenizer`
* Model: `AutoModelForSequenceClassification`
* Metrics: Accuracy, Weighted F1
* Evaluation & Save strategy: `"epoch"`

---

## 📦 Saving & Loading

**Save model:**

```python
trainer.save_model("distilbert-finetune/best")
```

**Load later:**

```python
from transformers import pipeline, AutoTokenizer, AutoModelForSequenceClassification
tok = AutoTokenizer.from_pretrained("distilbert-finetune/best")
model = AutoModelForSequenceClassification.from_pretrained("distilbert-finetune/best")
clf = pipeline("text-classification", model=model, tokenizer=tok)
print(clf("I love this movie!"))
```

---

## 📈 Results

| Task      | Accuracy | Weighted F1 |
| --------- | -------- | ----------- |
| Sentiment | 91%    | 91%       |



---

## 🧠 Future Improvements

* Hyperparameter tuning
* Multi-label emotion classification (GoEmotions)
* Model quantization for faster inference
* Deploy as REST API or Streamlit app

---
