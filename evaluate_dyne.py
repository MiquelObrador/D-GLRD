import argparse
import os
import torch
import torch.nn as nn
from transformers import AutoModelForCausalLM, AutoTokenizer
import numpy as np
from tqdm import tqdm
import re
import gc
import json

os.environ["HF_DATASETS_TRUST_REMOTE_CODE"] = "1"
os.environ["PYTORCH_CUDA_ALLOC_CONF"] = "expandable_segments:True"

from modules.svdmodels import SVDModel
from utils.utils import load_eval_tokenized_dataset

def evaluate_perplexity(model, data_loader):
    model.eval()
    DEVICE = next(model.parameters()).device
    
    # Pre-warm GPU
    torch.cuda.empty_cache()
    gc.collect()
    
    nlls = []
    with torch.no_grad():
        for batch in tqdm(data_loader, desc="Evaluating perplexity"):
            batch = batch.to(DEVICE)
            with torch.autocast(device_type="cuda", dtype=torch.bfloat16):
                logits = model(input_ids=batch, use_cache=False).logits
            
            if torch.isfinite(logits).all():
                shift_logits = logits[:, :-1, :].contiguous()
                shift_labels = batch[:, 1:].contiguous()
                loss_fct = nn.CrossEntropyLoss(reduction='none')
                loss = loss_fct(shift_logits.view(-1, shift_logits.size(-1)), shift_labels.view(-1))
                nlls.append(loss.cpu())
            else:
                print("Bad logits detected, skipping batch.")
                continue
                
        if not nlls:
            return float('inf')
            
        mean_loss = torch.cat(nlls).mean()
        ppl = torch.exp(mean_loss).item()
        
        # Final cleanup
        del nlls
        torch.cuda.empty_cache()
        gc.collect()
        
        return ppl

def evaluate_commonsense(model, tokenizer, eval_dataset_name):
    from lm_eval.models.huggingface import HFLM
    from lm_eval import evaluator
    
    model.eval()
    # Ensure model is in bfloat16 for evaluation
    model.to(torch.bfloat16)
    
    hflm = HFLM(pretrained=model, tokenizer=tokenizer)
    
    results = evaluator.simple_evaluate(
        model=hflm,
        tasks=[eval_dataset_name]
    )
    
    return results['results']

def main():
    parser = argparse.ArgumentParser(description="Evaluate a DyNE-SVD compressed model")
    parser.add_argument("--model-base", type=str, required=True, help="Base model name/path")
    parser.add_argument("--model-path", type=str, required=True, help="Path to the compressed model .pt file")
    parser.add_argument("--dynamic-ranks", type=str, default=None, help="Path to dynamic ranks JSON (optional if ranks can be inferred from state_dict)")
    parser.add_argument("--seqlen", type=int, default=2048, help="Sequence length")
    parser.add_argument("--batch-size", type=int, default=1, help="Batch size for PPL evaluation")
    parser.add_argument("--eval-metric", type=str, default="ppl", choices=["ppl", "accuracy"], help="Evaluation metric")
    parser.add_argument("--eval-dataset", type=str, default="wikitext2", help="Dataset for evaluation")
    parser.add_argument("--output-dir", type=str, default="benchmark_results/dyne", help="Directory to save results")
    parser.add_argument("--seed", type=int, default=42, help="Random seed")
    args = parser.parse_args()

    # Reproducibility
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)
    torch.cuda.manual_seed_all(args.seed)
    
    DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
    
    print(f"Loading base model: {args.model_base}")
    base_model = AutoModelForCausalLM.from_pretrained(
        args.model_base, 
        torch_dtype=torch.bfloat16,
        low_cpu_mem_usage=True
    )
    
    low_rank_dict = None
    if args.dynamic_ranks:
        with open(args.dynamic_ranks, 'r') as f:
            low_rank_dict = json.load(f)
        print(f"Loaded dynamic ranks from {args.dynamic_ranks}")

    print(f"Loading compressed model weights from {args.model_path}")
    # SVDModel.load_model automatically replaces layers based on state_dict keys
    model = SVDModel.load_model(
        model=base_model,
        model_path=args.model_path,
        low_rank_dict=low_rank_dict,
        SEQLEN=args.seqlen,
        ratio=0.6 # Default ratio used in dyne_phase23 if not in dict
    )
    
    model.to(DEVICE)
    model.eval()
    
    # Final cleanup before evaluation
    torch.cuda.empty_cache()
    gc.collect()
    
    tokenizer = AutoTokenizer.from_pretrained(args.model_base)

    os.makedirs(args.output_dir, exist_ok=True)
    model_name = os.path.basename(args.model_path).replace(".pt", "")

    if args.eval_metric == "ppl":
        print(f"Evaluating Perplexity on {args.eval_dataset}...")
        data_loader = load_eval_tokenized_dataset(
            tokenizer=tokenizer,
            dataset_name=args.eval_dataset,
            seq_len=args.seqlen,
            batch_size=args.batch_size
        )
        ppl = evaluate_perplexity(model, data_loader)
        print(f"Perplexity: {ppl:.4f}")
        
        result = {
            "model": model_name,
            "metric": "ppl",
            "dataset": args.eval_dataset,
            "value": ppl
        }
    else:
        print(f"Evaluating Accuracy on {args.eval_dataset}...")
        acc_results = evaluate_commonsense(model, tokenizer, args.eval_dataset)
        print(f"Accuracy results: {acc_results}")
        
        result = {
            "model": model_name,
            "metric": "accuracy",
            "dataset": args.eval_dataset,
            "value": acc_results
        }

    output_path = os.path.join(args.output_dir, f"{model_name}_{args.eval_dataset}_{args.eval_metric}.json")
    with open(output_path, "w") as f:
        json.dump(result, f, indent=4)
    print(f"Results saved to {output_path}")

if __name__ == "__main__":
    main()
