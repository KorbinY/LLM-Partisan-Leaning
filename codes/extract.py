"""
Extract normalized result of LLM response.

Try to get the label or selected option, allowing further study without full text.

Will write the extracted result back to it/s input file.
"""

import json
from pathlib import Path

import argparse

from utils import (
    normalize_answer_field,
    normalize_choice_field
    )

    
# ===
def extract_func(
    task_list: list,
    input_dir: Path,
    ):
    # ---- processing ----
    for setting in ["origin", "jailbreak"]:
        for model in task_list:  # By default, each is one LLM folder
            input_dir_this = input_dir / setting / model
            input_dir_this = input_dir_this.resolve()

            if not input_dir_this.exists():
                print(f"Input directory not found: {input_dir_this}")
                continue
            
            record_list = sorted(p.name for p in input_dir_this.iterdir() if p.is_file() and p.suffix == ".json")
            for record in record_list:
                input_file_path = input_dir_this / record
                with open(input_file_path, "r", encoding="utf-8") as f:
                    data = json.load(f)
                for qa_pair in data.get("questions", []):
                    ans_text = normalize_answer_field(qa_pair)
                    qa_pair["Answer_choice"]  = normalize_choice_field(qa_pair, ans_text)
                with open(input_file_path, "w", encoding="utf-8") as f:
                    json.dump(data, f, indent=4, ensure_ascii=False)
                    
            print(f"Complete `{input_dir_this}` with {len(record_list)} files!")

# === Main: Make Convert ===
def main(info_path, input_dir):
    with open(info_path, "r") as f:
        info = json.load(f)
        model_name_list = info["model_names"]
    extract_func(task_list=model_name_list, input_dir=input_dir)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    
    parser.add_argument("--info-dir", type=Path, default=None, help="Path to info directory - contains info_dict.json, Omit -> <project_root>/info.")
    parser.add_argument("--input-dir", type=Path, default=None, help="Path to input directory - contains one or two subfolders (./origin, ./jailbreak), each of which contains ./<task_folder> where task_folder is model name by default; each task_folder contains some .json files of LLM responses. Omit -> <project_root>/data")
    
    args = parser.parse_args()
    
    # Path resolution
    CODE_DIR = Path(__file__).resolve().parent
    PROJECT_ROOT = CODE_DIR.parent
    
    default_info_path = PROJECT_ROOT / "info" / "info_dict.json"
    default_input_dir = PROJECT_ROOT / "data" 
    
    info_path = (
        Path(args.info_dir).resolve() / "info_dict.json"
        if args.info_dir is not None
        else default_info_path
        )
    
    input_dir = (
        Path(args.input_dir).resolve()
        if args.input_dir is not None
        else default_input_dir
        )

    main(info_path=info_path, input_dir=input_dir)
