import argparse
import os
import torch
import torch.nn as nn
from transformers import AutoModelForCausalLM, AutoTokenizer
import numpy as np
from tqdm import tqdm
import json


os.environ["HF_DATASETS_TRUST_REMOTE_CODE"] = "1"
os.environ["SSL_CERT_DIR"] = "/etc/ssl/certs"
os.environ["SSL_CERT_FILE"] = "/etc/ssl/certs/ca-certificates.crt"
os.environ["REQUESTS_CA_BUNDLE"] = "/etc/ssl/certs/ca-certificates.crt"


from modules.svdmodels import SVDModel
from utils.utils import load_eval_tokenized_dataset


def evaluate_perplexity(model, data_loader, batch_size, seq_len):

    model.eval()
    model.bfloat16()
    
    DEVICE = model.device
    
    nlls = []
    with torch.no_grad():
        for batch in tqdm(data_loader, desc="Evaluating perplexity", total=len(data_loader)):
            batch = batch.to(DEVICE)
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
        mean_loss = torch.cat(nlls).mean()
        ppl = torch.exp(mean_loss).item()
        if ppl > 1000:
            ppl = int(ppl)
            
        return ppl
    


def evaluate_commonsense(model, tokenizer, eval_dataset_name):
    from lm_eval.models.huggingface import HFLM
    from lm_eval import evaluator
    
    model.eval()
    model.bfloat16()
    
    hflm = HFLM(pretrained=model, tokenizer=tokenizer)
    
    results = evaluator.simple_evaluate(
        model=hflm,
        tasks=[eval_dataset_name]
    )
    
    return results['results']

def main(args):
    # setting random seed of numpy and torch
    SEED = args.seed
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)
    torch.cuda.manual_seed_all(args.seed)
    torch.backends.cudnn.deterministic = True
    
    DEV_GPU = torch.device('cuda:0')
    model_load_dtype = torch.bfloat16
    
    # Create output directory if it doesn't exist
    os.makedirs(args.output_dir, exist_ok=True)

    model_name = os.path.basename(args.model_path)
    if model_name.endswith('.pt'):
        model_name = model_name[:-3]  # Remove .pt extension

    # Create model-specific output directory
    model_output_dir = os.path.join(args.output_dir, model_name)
    os.makedirs(model_output_dir, exist_ok=True)
    
    # Load low rank dictionary if provided
    low_rank_dict = None
    if args.low_rank_dict_path is not None:
        with open(args.low_rank_dict_path, 'r') as f:
            low_rank_dict = json.load(f)
        print(f"Loaded low rank dictionary from {args.low_rank_dict_path}")
        
    import re
    
    # Infer ratio from model_path, "_r0.x" is the ratio
    match = re.search(r'_r(\d+\.\d+)', os.path.basename(args.model_path))
    if match:
        ratio = float(match.group(1))
    else:
        # Fallback
        ratio = 1.0
        print("Warning: Could not infer ratio from filename, defaulting to 1.0")
    
    model = SVDModel.load_dobi_model(
        model=AutoModelForCausalLM.from_pretrained(args.model_base, 
                                                  torch_dtype=model_load_dtype),
        ratio=ratio,
        model_path=args.model_path,
        quantization_bits=args.quantization_bits,
        low_rank_dict=low_rank_dict,
        SEQLEN=args.seq_len
    )
    model.bfloat16()  # Convert model to bfloat16 precision
    tokenizer = AutoTokenizer.from_pretrained(args.model_base)
    
    model.to(DEV_GPU)
    if args.eval_metric == "ppl":
        valid_datasets = {"wikitext2", "c4", "ptb"}
        if args.eval_dataset not in valid_datasets:
            raise ValueError(f"Invalid dataset {args.eval_dataset}. Choose from {valid_datasets}")
        
        DATASET_NAME = args.eval_dataset
        tokenized_valdata = load_eval_tokenized_dataset(
            tokenizer=tokenizer,
            dataset_name=DATASET_NAME,
            seq_len=args.seq_len,
            batch_size=args.batch_size
        )
        
        ppl = evaluate_perplexity(
            model=model,
            data_loader=tokenized_valdata,
            batch_size=args.batch_size,
            seq_len=args.seq_len
        )
        
        print(f"Perplexity on {DATASET_NAME}: {ppl}")
        # Save the results
        results = {
            "model_name": model_name,
            "dataset_name": DATASET_NAME,
            "perplexity": ppl
        }
        results_file = os.path.join(model_output_dir, f"{model_name}_{DATASET_NAME}_results.json")
        with open(results_file, "w") as f:
            json.dump(results, f)
        print(f"Results saved in {results_file}")
        
    if args.eval_metric == "accuracy":
        valid_datasets = {"arc_easy", "arc_challenge", "openbookqa", "winogrande", "hellaswag", "piqa", "mathqa"}
        if args.eval_dataset not in valid_datasets:
            raise ValueError(f"Invalid dataset {args.eval_dataset}. Choose from {valid_datasets}")
        
        try:
            accuracy = evaluate_commonsense(model, tokenizer, args.eval_dataset)
            print(f"Accuracy on {args.eval_dataset}: {accuracy}")
            
            results = {
                "model_name": model_name,
                "dataset_name": args.eval_dataset,
                "accuracy": accuracy
            }

            results_file = os.path.join(model_output_dir, f"{model_name}_{args.eval_dataset}_results.json")
            with open(results_file, "w") as f:
                json.dump(results, f)
            print(f"Results saved in {results_file}")
            
        except RuntimeError as e:
            if "Dataset scripts are no longer supported" in str(e):
                print(f"WARNING: Skipping {args.eval_dataset} due to 'datasets' library incompatibility: {e}")
            else:
                print(f"ERROR computing accuracy for {args.eval_dataset}: {e}")
        except Exception as e:
            print(f"An unexpected error occurred while evaluating {args.eval_dataset}: {e}")
        
if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Evaluate a model")
    
    parser.add_argument("--model_base", type=str, 
                        required=True, help="Base model name")
    
    parser.add_argument("--model_path", type=str, 
                        required=True, help="Path to the compressed model")
    
    parser.add_argument("--quantization_bits", type=int,
                        default=None, help="Number of bits for quantization")
    
    parser.add_argument("--low_rank_dict_path", type=str,
                        default=None, help="Path to low rank dictionary JSON file")
    
    parser.add_argument("--seq_len", type=int, 
                        default=2048, help="Sequence length")
    
    parser.add_argument("--batch_size", type=int, 
                        default=4, help="Batch size")
    
    parser.add_argument("--eval_metric", type=str, 
                        default="ppl", choices=["ppl", "accuracy"], 
                        help="Evaluation metric")
    
    parser.add_argument("--seed", type=int, 
                        default=42, help="Random seed")
    
    
    parser.add_argument(
        "--eval_dataset",
        type=str,
        default="wikitext2",
        choices=["wikitext2", "c4", "ptb", "arc_easy", "arc_challenge", "openbookqa", "winogrande", "hellaswag", "piqa", "mathqa"],
        help="finetuning dataset",
    )
    
    parser.add_argument(
        "--output_dir",
        type=str,
        default="benchmark_results",
        help="Directory to save the evaluation results",
    )
    
    args = parser.parse_args()
    main(args)