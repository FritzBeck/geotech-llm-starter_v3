import argparse, os, random, numpy as np, torch
from datasets import load_dataset
from transformers import AutoTokenizer, MT5ForConditionalGeneration, T5ForConditionalGeneration
from transformers import DataCollatorForSeq2Seq, Trainer, TrainingArguments, EarlyStoppingCallback
import evaluate

def set_seed(seed:int=42):
    random.seed(seed); np.random.seed(seed); torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False

def parse_args():
    ap = argparse.ArgumentParser()
    ap.add_argument("--train", required=True)
    ap.add_argument("--valid", required=True)
    ap.add_argument("--test", default=None)
    ap.add_argument("--model_name", default="google/mt5-small")
    ap.add_argument("--out", default="chkpt")
    ap.add_argument("--max_in", type=int, default=768)
    ap.add_argument("--max_out", type=int, default=256)
    ap.add_argument("--lr", type=float, default=3e-5)
    ap.add_argument("--batch", type=int, default=8)
    ap.add_argument("--epochs", type=int, default=5)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--label_smoothing", type=float, default=0.1)
    return ap.parse_args()

def main():
    args = parse_args()
    os.makedirs(args.out, exist_ok=True)
    set_seed(args.seed)

    ds = load_dataset("json", data_files={
        "train": args.train,
        "valid": args.valid,
        **({"test": args.test} if args.test else {})
    })

    tok = AutoTokenizer.from_pretrained(args.model_name)
    if "mt5" in args.model_name:
        model = MT5ForConditionalGeneration.from_pretrained(args.model_name)
    else:
        model = T5ForConditionalGeneration.from_pretrained(args.model_name)

    MAX_IN, MAX_OUT = args.max_in, args.max_out
    def prep(b):
        x = tok(b["input"], max_length=MAX_IN, truncation=True)
        y = tok(b.get("target", ""), max_length=MAX_OUT, truncation=True)
        x["labels"] = y["input_ids"]
        return x

    cols = ds["train"].column_names
    ds_tok = ds.map(prep, batched=True, remove_columns=cols)

    collator = DataCollatorForSeq2Seq(tok, model=model)
    rouge = evaluate.load("rouge")

    def compute_metrics(eval_pred):
        preds, labels = eval_pred
        import numpy as np
        preds = np.where(preds != -100, preds, tok.pad_token_id)
        pred_txt = tok.batch_decode(preds, skip_special_tokens=True)
        labels = np.where(labels != -100, labels, tok.pad_token_id)
        label_txt = tok.batch_decode(labels, skip_special_tokens=True)
        r = rouge.compute(predictions=pred_txt, references=label_txt)
        return {"rougeL": r["rougeL"]}

    args_tr = TrainingArguments(
        output_dir=args.out,
        eval_strategy="steps",
        eval_steps=200,
        save_steps=200,
        learning_rate=args.lr,
        per_device_train_batch_size=args.batch,
        per_device_eval_batch_size=args.batch,
        num_train_epochs=args.epochs,
        weight_decay=0.01,
        label_smoothing_factor=args.label_smoothing,
        load_best_model_at_end=True,
        metric_for_best_model="rougeL",
        greater_is_better=True,
        save_total_limit=2,
        logging_steps=50,
        report_to="none",
        fp16=torch.cuda.is_available()
    )

    trainer = Trainer(
        model=model,
        args=args_tr,
        train_dataset=ds_tok["train"],
        eval_dataset=ds_tok["valid"],
        tokenizer=tok,
        data_collator=collator,
        compute_metrics=compute_metrics,
        callbacks=[EarlyStoppingCallback(early_stopping_patience=3)]
    )

    trainer.train()
    best_dir = os.path.join(args.out, "best")
    os.makedirs(best_dir, exist_ok=True)
    trainer.save_model(best_dir)
    tok.save_pretrained(best_dir)

    if "test" in ds_tok:
        print("Evaluating on TEST ...")
        print(trainer.evaluate(ds_tok["test"]))

if __name__ == "__main__":
    main()
