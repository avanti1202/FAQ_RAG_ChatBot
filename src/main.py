import os
import sys
import subprocess

# pipeline steps in order
steps = [
    "step1_load_split.py",
    "step2_embeddings_faiss.py",
    # "step3_retriever.py",
    # "step4_rerank.py",
    # "step5_evaluation.py",
    "step6_chatbot.py"
]

def run_step(script_path):
    print(f"\n Running {script_path} ...\n")
    
    if "step6_chatbot.py" in script_path:
        subprocess.run([sys.executable, script_path])
    else:
        result = subprocess.run([sys.executable, script_path], capture_output=True, text=True)
        if result.returncode != 0:
            print(f" Error in {script_path}:\n{result.stderr}")
            exit(1)
        else:
            print(f" {script_path} completed successfully.\n")



if __name__ == "__main__":
    base_dir = os.path.dirname(os.path.abspath(__file__))
    
    for step in steps:
        script_path = os.path.join(base_dir, step)
        print(step)
        if os.path.exists(script_path):
            run_step(script_path)
        else:
            print(f" Skipping {step} (file not found at {script_path})")
