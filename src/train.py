import argparse, os, random, numpy as np, torch
from datasets import load_dataset
from transformers import AutoTokenizer, MT5ForConditionalGeneration, T5ForConditionalGeneration
from transformers import DataCollatorForSeq2Seq, Trainer, TrainingArguments, EarlyStoppingCallback
import evaluate

# Set random seeds for reproducibility across libraries
def set_seed(seed:int=42):
    random.seed(seed); np.random.seed(seed); torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False

# Parse command-line arguments for training configuration
def parse_args():
    ap = argparse.ArgumentParser()
    ap.add_argument("--train", required=True)  # Path to training data JSON
    ap.add_argument("--valid", required=True)  # Path to validation data JSON
    ap.add_argument("--test", default=None)  # Optional path to test data JSON
    ap.add_argument("--model_name", default="google/mt5-small")  # Pretrained model name
    ap.add_argument("--out", default="chkpt")  # Output directory for checkpoints
    ap.add_argument("--max_in", type=int, default=768)  # Max input sequence length
    ap.add_argument("--max_out", type=int, default=256)  # Max output sequence length
    ap.add_argument("--lr", type=float, default=3e-5)  # Learning rate
    ap.add_argument("--batch", type=int, default=8)  # Batch size per device
    ap.add_argument("--epochs", type=int, default=5)  # Number of training epochs
    ap.add_argument("--seed", type=int, default=42)  # Random seed
    ap.add_argument("--label_smoothing", type=float, default=0.1)  # Label smoothing factor
    return ap.parse_args()

def main():
    args = parse_args()
    os.makedirs(args.out, exist_ok=True)  # Create output directory if it doesn't exist
    set_seed(args.seed)  # Set seeds for reproducibility

    # Load datasets from JSON files
    ds = load_dataset("json", data_files={
        "train": args.train,
        "valid": args.valid,
        **({"test": args.test} if args.test else {})  # Include test if provided
    })

    # Load tokenizer and model based on model name
    tok = AutoTokenizer.from_pretrained(args.model_name)
    if "mt5" in args.model_name:
        model = MT5ForConditionalGeneration.from_pretrained(args.model_name)
    else:
        model = T5ForConditionalGeneration.from_pretrained(args.model_name)

    MAX_IN, MAX_OUT = args.max_in, args.max_out
    task = "Aufgabe: Erstelle eine Baugrund-Empfehlung.\n"
    # Preprocessing function to tokenize inputs and targets
    def prep(b):
        inputs = [task + inp for inp in b["input"]]
        x = tok(inputs, max_length=MAX_IN, truncation=True)  # Tokenize input
        y = tok(b.get("target", [""] * len(inputs)), max_length=MAX_OUT, truncation=True)  # Tokenize target
        x["labels"] = y["input_ids"]  # Add labels for training
        return x

    cols = ds["train"].column_names  # Get original column names
    ds_tok = ds.map(prep, batched=True, remove_columns=cols)  # Tokenize and remove original columns

    collator = DataCollatorForSeq2Seq(tok, model=model)  # Data collator for seq2seq tasks
    rouge = evaluate.load("rouge")  # Load ROUGE metric for evaluation

    # Function to compute metrics during evaluation
    def compute_metrics(eval_pred):
        preds, labels = eval_pred
        import numpy as np
        preds = np.where(preds != -100, preds, tok.pad_token_id)  # Replace -100 with pad token
        pred_txt = tok.batch_decode(preds, skip_special_tokens=True)  # Decode predictions
        labels = np.where(labels != -100, labels, tok.pad_token_id)  # Replace -100 with pad token
        label_txt = tok.batch_decode(labels, skip_special_tokens=True)  # Decode labels
        r = rouge.compute(predictions=pred_txt, references=label_txt)  # Compute ROUGE scores
        return {"rougeL": r["rougeL"]}  # Return ROUGE-L score

    # Configure training arguments
    args_tr = TrainingArguments(
        output_dir=args.out,  # Checkpoint output directory
        eval_strategy="steps",  # Evaluate every few steps
        eval_steps=200,  # Steps between evaluations
        save_steps=200,  # Steps between saves
        learning_rate=args.lr,  # Learning rate
        per_device_train_batch_size=args.batch,  # Train batch size
        per_device_eval_batch_size=args.batch,  # Eval batch size
        num_train_epochs=args.epochs,  # Number of epochs
        weight_decay=0.01,  # Weight decay for regularization
        label_smoothing_factor=args.label_smoothing,  # Label smoothing
        load_best_model_at_end=True,  # Load best model after training
        metric_for_best_model="rougeL",  # Metric to select best model
        greater_is_better=True,  # Higher ROUGE-L is better
        save_total_limit=2,  # Limit number of saved checkpoints
        logging_steps=50,  # Steps between logging
        report_to="none",  # Disable reporting to external services
        fp16=torch.cuda.is_available()  # Use FP16 if CUDA available
    )

    # Initialize Trainer
    trainer = Trainer(
        model=model,
        args=args_tr,
        train_dataset=ds_tok["train"],
        eval_dataset=ds_tok["valid"],
        tokenizer=tok,
        data_collator=collator,
        compute_metrics=compute_metrics,
        callbacks=[EarlyStoppingCallback(early_stopping_patience=3)]  # Early stopping
    )

    trainer.train()  # Start training
    best_dir = os.path.join(args.out, "best")  # Directory for best model
    os.makedirs(best_dir, exist_ok=True)
    trainer.save_model(best_dir)  # Save best model
    tok.save_pretrained(best_dir)  # Save tokenizer

    # Evaluate on test set if available
    if "test" in ds_tok:
        print("Evaluating on TEST ...")
        print(trainer.evaluate(ds_tok["test"]))

if __name__ == "__main__":
    main()
