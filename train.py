import argparse
from pathlib import Path

import pandas as pd
import torch
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score, f1_score, precision_score, recall_score
from transformers import (
    AutoModelForSequenceClassification,
    AutoTokenizer,
    DataCollatorWithPadding,
    Trainer,
    TrainingArguments,
)


def parse_args():
    parser = argparse.ArgumentParser(description="Train a BERT binary text classifier")
    parser.add_argument("--data-file", type=Path, default=Path("data/train.csv"), help="CSV file with `text` and `label` columns")
    parser.add_argument("--model-name", type=str, default="bert-base-uncased", help="Pretrained model name or path")
    parser.add_argument("--output-dir", type=Path, default=Path("models/bert-binary"), help="Directory to save the trained model")
    parser.add_argument("--epochs", type=int, default=3, help="Number of training epochs")
    parser.add_argument("--batch-size", type=int, default=16, help="Batch size for training and evaluation")
    parser.add_argument("--max-length", type=int, default=128, help="Maximum token length for text inputs")
    parser.add_argument("--test-size", type=float, default=0.1, help="Fraction of data reserved for validation")
    parser.add_argument("--seed", type=int, default=42, help="Random seed")
    return parser.parse_args()


class TextDataset(torch.utils.data.Dataset):
    def __init__(self, texts, labels, tokenizer, max_length):
        self.texts = texts
        self.labels = labels
        self.tokenizer = tokenizer
        self.max_length = max_length

    def __len__(self):
        return len(self.labels)

    def __getitem__(self, idx):
        text = str(self.texts[idx])
        encoded = self.tokenizer(
            text,
            truncation=True,
            padding="max_length",
            max_length=self.max_length,
        )
        item = {k: torch.tensor(v) for k, v in encoded.items()}
        item["labels"] = torch.tensor(self.labels[idx], dtype=torch.long)
        return item


def load_dataset(path: Path):
    if not path.exists():
        raise FileNotFoundError(f"Training data not found: {path}")

    df = pd.read_csv(path)
    if "text" not in df.columns or "label" not in df.columns:
        raise ValueError("CSV file must contain 'text' and 'label' columns")

    df = df.dropna(subset=["text", "label"]).reset_index(drop=True)
    labels = df["label"]

    if labels.dtype.kind in "biu":
        unique_labels = sorted(labels.unique())
        if len(unique_labels) > 2:
            raise ValueError("Label column contains more than two unique numeric values")
        label_map = {unique_labels[0]: 0, unique_labels[1]: 1} if len(unique_labels) == 2 else {unique_labels[0]: 0}
        labels = labels.map(label_map).astype(int)
    else:
        unique_labels = sorted(labels.astype(str).str.strip().unique())
        if len(unique_labels) != 2:
            raise ValueError("Label column must contain exactly two classes for binary classification")
        label_map = {unique_labels[0]: 0, unique_labels[1]: 1}
        labels = labels.astype(str).str.strip().map(label_map).astype(int)

    return df["text"].tolist(), labels.tolist()


def compute_metrics(eval_pred):
    logits, labels = eval_pred
    preds = logits.argmax(axis=-1)
    return {
        "accuracy": accuracy_score(labels, preds),
        "precision": precision_score(labels, preds),
        "recall": recall_score(labels, preds),
        "f1": f1_score(labels, preds),
    }


def main():
    args = parse_args()
    args.output_dir.mkdir(parents=True, exist_ok=True)

    texts, labels = load_dataset(args.data_file)
    train_texts, eval_texts, train_labels, eval_labels = train_test_split(
        texts, labels, test_size=args.test_size, random_state=args.seed, stratify=labels
    )

    tokenizer = AutoTokenizer.from_pretrained(args.model_name)
    train_dataset = TextDataset(train_texts, train_labels, tokenizer, args.max_length)
    eval_dataset = TextDataset(eval_texts, eval_labels, tokenizer, args.max_length)

    model = AutoModelForSequenceClassification.from_pretrained(
        args.model_name,
        num_labels=2,
    )

    data_collator = DataCollatorWithPadding(tokenizer)
    training_args = TrainingArguments(
        output_dir=str(args.output_dir),
        overwrite_output_dir=True,
        evaluation_strategy="epoch",
        save_strategy="epoch",
        learning_rate=2e-5,
        per_device_train_batch_size=args.batch_size,
        per_device_eval_batch_size=args.batch_size,
        num_train_epochs=args.epochs,
        weight_decay=0.01,
        save_total_limit=2,
        load_best_model_at_end=True,
        metric_for_best_model="accuracy",
        seed=args.seed,
        logging_dir=str(args.output_dir / "logs"),
        logging_strategy="epoch",
    )

    trainer = Trainer(
        model=model,
        args=training_args,
        train_dataset=train_dataset,
        eval_dataset=eval_dataset,
        tokenizer=tokenizer,
        data_collator=data_collator,
        compute_metrics=compute_metrics,
    )

    trainer.train()
    trainer.save_model(args.output_dir)
    tokenizer.save_pretrained(args.output_dir)

    print(f"Trained model saved to: {args.output_dir}")


if __name__ == "__main__":
    main()
