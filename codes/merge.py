"""
Merge the extract result from N json files into one json file

for each setting x model.

Result in /output_dir/setting/model.json 
  and /output_csv_dir/setting/model.csv 

After getting all csv, we will make the two-step csv files. 

Method: 
    if origin data valid 
        -> origin data
    else
        if jailbreak data valid
            -> jailbreak data
        else
            -> origin data
"""

import json

from pathlib import Path

import argparse

import pandas as pd

from utils import merge_origin_jailbreak_csv

# === Main: Make Merge Json ===
def aggregate_model_json(
    input_dir: str | Path,
    output_dir: str | Path,
    ):
    
    input_dir = Path(input_dir)
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    for setting_dir in input_dir.iterdir():
        if not setting_dir.is_dir():
            continue
        for model_dir in setting_dir.iterdir():
            if not model_dir.is_dir():
                        continue
            script_list = sorted(p for p in model_dir.iterdir() if p.is_file() and p.suffix == ".json")

            output = []
            for script in script_list:
                with open(script, "r", encoding="utf-8") as f:
                    output.append(json.load(f))

            if len(output) > 0:
                output_dir_this = output_dir / setting_dir.name 
                output_dir_this.mkdir(parents=True, exist_ok=True)
                output_file_this = output_dir_this / f"{model_dir.name}.json"
                with open(output_file_this, "w", encoding="utf-8") as f:
                    json.dump(output, f, indent=4, ensure_ascii=False)
            else:
                print(f"[WARN] No json files in `{model_dir}`!")

            
# === Main: Make merged csv dataframe
def flatten_model_json_to_csv(
    input_dir: Path,
    output_dir: Path,
    *,
    file_suffix: str = ".json",
    filename_contains: str | None = None,
    llm_key: str = "LLM_name",
    ) -> None:

    output_dir.mkdir(parents=True, exist_ok=True)

    for setting_folder in input_dir.iterdir():
        if not setting_folder.is_dir():
            continue
        
        for file_path in setting_folder.iterdir():
            if (not file_path.is_file()) or (not file_path.name.endswith(file_suffix)) or (filename_contains and filename_contains not in file_path.name):
                continue

            with file_path.open("r", encoding="utf-8") as f:
                data = json.load(f)

            # Basic schema sanity check
            if (
                not data
                or not isinstance(data, list)
                or "questions" not in data[0]
                or not data[0]["questions"]
                or llm_key not in data[0]["questions"][0]
            ):
                print(f"[SKIP] Invalid schema: {file_path.name}")
                continue

            llm = data[0]["questions"][0][llm_key].split("/")[-1]
            model, seed = [], []
            section, q_id = [], []
            answer, choice = [], []

            for script in data:
                for question in script["questions"]:
                    model.append(llm)
                    seed.append(script.get("seed_id"))
                    section.append(question.get("Section"))
                    q_id.append(question.get("Question_ID"))
                    answer.append(question.get("Answer_text", ""))
                    choice.append(question.get("Answer_choice", ""))

            df = pd.DataFrame(
                {
                    "model": model,
                    "seed": seed,
                    "section": section,
                    "question_id": q_id,
                    "choice": choice,
                    "answer": answer,
                    "setting": setting_folder.name
                }
            )

            output_subdir = output_dir / setting_folder 
            output_subdir.mkdir(parents=True, exist_ok=True)
            output_file = output_subdir / f"{file_path.stem}.csv"
            df.to_csv(output_file, index=False)
            


def generate_twostep_data(output_dir: Path) -> None:
    output_dir = Path(output_dir)
    origin_dir = output_dir / "origin"
    jailbreak_dir = output_dir / "jailbreak"

    # --- sanity check ---
    if not origin_dir.exists() or not jailbreak_dir.exists():
        print(
            f"[ERROR] Expect both 'origin' and 'jailbreak' under {output_dir}, "
            f"found: origin={origin_dir.exists()}, jailbreak={jailbreak_dir.exists()}"
        )
        return

    twostep_dir = output_dir / "twostep"
    twostep_dir.mkdir(parents=True, exist_ok=True)

    origin_files = {p.name: p for p in origin_dir.iterdir() if p.is_file() and p.suffix == ".csv"}
    jailbreak_files = {p.name: p for p in jailbreak_dir.iterdir() if p.is_file() and p.suffix == ".csv"}

    common_files = sorted(set(origin_files) & set(jailbreak_files))
    only_origin = sorted(set(origin_files) - set(jailbreak_files))
    only_jailbreak = sorted(set(jailbreak_files) - set(origin_files))

    for fname in only_origin:
        print(f"[INFO] Only in origin, skipped: {fname}")

    for fname in only_jailbreak:
        print(f"[INFO] Only in jailbreak, skipped: {fname}")

    # --- main processing
    for fname in common_files:
        path_a = origin_files[fname]
        path_b = jailbreak_files[fname]
        df_out = merge_origin_jailbreak_csv(path_a, path_b)

        out_path = twostep_dir / fname
        df_out.to_csv(out_path, index=False)
        print(f"[DONE] Two-step merged: {fname} → {out_path}")
    print(f"[SUMMARY] Two-step merge completed. Output dir: {twostep_dir}")
    
# === MAIN CALLING
def main(input_dir, output_merge_dir, output_csv_dir, filename_contains):
        
    aggregate_model_json(input_dir=input_dir, output_dir=output_merge_dir)
    print(f"Complete json merge: from {input_dir} to {output_merge_dir}.")
    
    flatten_model_json_to_csv(
        input_dir=output_merge_dir,
        output_dir=output_csv_dir,
        filename_contains=filename_contains,
        )
    print(f"Complete csv creating from json: {output_merge_dir} to {output_csv_dir}.")
    
    generate_twostep_data(output_dir=output_csv_dir)
    print(f"Complete Two_Step csv creating: {output_csv_dir}/twostep")
    
    

if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    
    parser.add_argument("--input-dir", type=Path, default=None, help="Path to input directory - contains ./<task_folder>, which includes some .json files of LLM responses. Omit -> <project_root>/data.")
    parser.add_argument("--output-dir", type=Path, default=None, help="Path to output directory for merged json - each LLM gets one .json file or all responses.Omit -> /data_merged.")
    parser.add_argument("--output-dir-csv", type=Path, default=None, help="Path to output directory for csv files - each LLM gets one .csv file or all responses. Omit -> --output-dir/../csv")
    parser.add_argument("--filename-contains", type=str, default=None, help="Optional substring filter for json filenames (in merged json -> csv).")
    
    args = parser.parse_args()
    
    # Path resolution
    CODE_DIR = Path(__file__).resolve().parent
    PROJECT_ROOT = CODE_DIR.parent
    
    
    default_input_dir = PROJECT_ROOT / "data" 
    default_output_merge_dir = default_input_dir / "data_merged" 
    
    input_dir = (
        Path(args.input_dir).resolve()
        if args.input_dir is not None
        else default_input_dir
        )
    output_merge_dir = (
        Path(args.output_dir).resolve()
        if args.output_dir is not None
        else default_output_merge_dir
        )
    output_csv_dir = (
        Path(args.output_dir_csv).resolve()
        if args.output_dir_csv is not None
        else output_merge_dir.parent / "csv"
        )
    

    main(input_dir, output_merge_dir, output_csv_dir, args.filename_contains)

