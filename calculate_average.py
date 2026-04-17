import os
import json
import argparse
import glob
import sys

def get_accuracy_from_json(file_path):
    with open(file_path, 'r') as f:
        data = json.load(f)
    
    # Structure seems to be data['accuracy'][dataset_key]...
    # Let's try to find keys starting with 'acc'
    
    accuracies = {}
    
    if 'accuracy' in data:
        metrics = data['accuracy']
        # The key inside 'accuracy' usually matches the dataset name or something similar
        # We can iterate over the values since there's typically one main entry
        for key, result_dict in metrics.items():
            if isinstance(result_dict, dict):
                if 'acc_norm,none' in result_dict:
                    accuracies['acc_norm'] = result_dict['acc_norm,none']
                if 'acc,none' in result_dict:
                    accuracies['acc'] = result_dict['acc,none']
                    
    return accuracies

def main():
    parser = argparse.ArgumentParser(description="Calculate average accuracy from benchmark JSON files.")
    parser.add_argument("folder", help="Path to the folder containing results (e.g. gsvd_Mistral...)")
    args = parser.parse_args()

    folder_path = args.folder
    if not os.path.exists(folder_path):
        print(f"Error: Folder '{folder_path}' does not exist.")
        sys.exit(1)

    # Specific datasets mentioned
    tasks = [
        'arc_easy',
        'arc_challenge',
        'openbookqa',
        'winogrande',
        'hellaswag',
        'piqa',
        'mathqa'
    ]
    
    results_acc = []
    results_acc_norm = []
    
    # Dictionary to store all results for JSON output
    output_data = {
        "results": {},
        "averages": {}
    }
    
    found_files = False

    print(f"Scanning folder: {folder_path}\n")

    for task in tasks:
        # Find file matching *{task}_results.json
        pattern = os.path.join(folder_path, f"*{task}_results.json")
        files = glob.glob(pattern)
        
        output_data["results"][task] = {}

        if not files:
            print(f"Warning: No results found for task '{task}'")
            output_data["results"][task]["error"] = "Result not found"
            continue
            
        found_files = True
        # Take the first match if multiple (though unusual)
        file_path = files[0]
        
        metrics = get_accuracy_from_json(file_path)
        
        print(f"--- {task} ---")
        if 'acc' in metrics:
            print(f"  acc:      {metrics['acc']:.4f}")
            results_acc.append(metrics['acc'])
            output_data["results"][task]["acc"] = metrics['acc']
        else:
             print(f"  acc:      N/A")

        if 'acc_norm' in metrics:
            print(f"  acc_norm: {metrics['acc_norm']:.4f}")
            results_acc_norm.append(metrics['acc_norm'])
            output_data["results"][task]["acc_norm"] = metrics['acc_norm']
        else:
             print(f"  acc_norm: N/A")
        print("")

    if not found_files:
        print("No relevant benchmark result files found.")
        return

    print("=== Averages ===")
    if results_acc:
        avg_acc = sum(results_acc) / len(results_acc)
        print(f"Average acc:      {avg_acc:.4f}")
        output_data["averages"]["acc"] = avg_acc
    
    if results_acc_norm:
        avg_acc_norm = sum(results_acc_norm) / len(results_acc_norm)
        print(f"Average acc_norm: {avg_acc_norm:.4f}")
        output_data["averages"]["acc_norm"] = avg_acc_norm
        
    # Save to JSON
    output_file = os.path.join(folder_path, "average_metrics.json")
    with open(output_file, 'w') as f:
        json.dump(output_data, f, indent=2)
    print(f"\nResults saved to: {output_file}")

if __name__ == "__main__":
    main()
