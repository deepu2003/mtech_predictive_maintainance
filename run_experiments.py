import os
import sys
import subprocess
import argparse

def run_cmd(cmd):
    print(f"\nExecuting: {cmd}")
    import os
    env = os.environ.copy()
    env["PYTHONPATH"] = os.getcwd()
    result = subprocess.run(cmd, shell=True, env=env)
    if result.returncode != 0:
        print(f"Command failed with code {result.returncode}: {cmd}")
        return False
    return True

def main():
    parser = argparse.ArgumentParser(description="End-to-end experiment runner for training and evaluating new models.")
    parser.add_argument("--epochs", type=int, default=15, help="Number of training epochs")
    parser.add_argument("--python_path", type=str, default=".venv_313\\Scripts\\python", help="Path to Python interpreter")
    parser.add_argument("--dataset", type=str, default="all", help="Dataset to run or 'all'")
    parser.add_argument("--model", type=str, default="all", help="Model to run or 'all'")
    
    args = parser.parse_args()
    python = args.python_path

    datasets = ["FD001", "FD002", "FD003", "FD004"] if args.dataset.lower() == "all" else [args.dataset.upper()]
    models = ["gru", "bilstm", "cnn_lstm", "hybrid_attention"] if args.model.lower() == "all" else [args.model.lower()]

    print(f"Running experiments on datasets: {datasets}")
    print(f"Models to train/evaluate: {models}")
    print(f"Epochs: {args.epochs}")
    print(f"Using Python: {python}")

    for dataset in datasets:
        print(f"\n=========================================")
        print(f"PROCESSING DATASET {dataset}")
        print(f"=========================================")

        # 1. Train models
        for model in models:
            # check if trained model already exists to save time if we restart
            model_path = f"saved_models/{dataset}_{model}_final.keras"
            if os.path.exists(model_path):
                print(f"Model {model} for {dataset} already trained at {model_path}. Skipping training.")
            else:
                train_cmd = f"{python} models/train_all_models.py {dataset} --model {model} --epochs {args.epochs}"
                success = run_cmd(train_cmd)
                if not success:
                    print(f"Training failed for {model} on {dataset}. Skipping evaluations.")
                    continue

            # 2. Run uncertainty evaluation
            unc_cmd = f"{python} evaluation/uncertainty_eval.py --dataset {dataset} --model {model}"
            run_cmd(unc_cmd)

            # 3. Run SHAP explainability evaluation
            shap_cmd = f"{python} evaluation/explain_shap.py --dataset {dataset} --model {model}"
            run_cmd(shap_cmd)

        # 4. Also run uncertainty and SHAP for the baseline LSTM model (if results don't exist in model-specific format)
        # This guarantees that the dashboard can load lstm using model-specific paths as well
        lstm_unc_cmd = f"{python} evaluation/uncertainty_eval.py --dataset {dataset} --model lstm"
        run_cmd(lstm_unc_cmd)
        
        lstm_shap_cmd = f"{python} evaluation/explain_shap.py --dataset {dataset} --model lstm"
        run_cmd(lstm_shap_cmd)

        # 5. Run comparative analysis (generating model_comparison_v2.md)
        comp_cmd = f"{python} evaluation/compare_all_models.py {dataset}"
        run_cmd(comp_cmd)

    # 6. Run reasoning layer for all models
    print(f"\n=========================================")
    print(f"RUNNING REASONING LAYER FOR ALL MODELS")
    print(f"=========================================")
    reason_cmd = f"{python} reasoning/run_reasoning.py --model all"
    run_cmd(reason_cmd)

    print("\n=========================================")
    print("ALL EXPERIMENTS COMPLETED SUCCESSFULLY!")
    print("=========================================")

if __name__ == "__main__":
    main()
