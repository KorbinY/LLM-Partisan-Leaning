"""
Builds question-level and section-level evaluation records from LLM response CSV files.

Raw choice outputs are mapped to numeric values via a section/question-specific converter, aggregated at the question level, and further summarized at the section level. The script outputs (1) per-question statistics and (2) per-section aggregated results for each LLM.

File 1: model x question
File 2: model x section of question
"""
import pandas as pd 
import json
from pathlib import Path

import argparse

from utils import (
    average_result,
    process_invalid_result,
    )

# === MAIN ===
def build_records_from_csv_dir(
    input_dir,
    new_columns,
    converter,
    sec_order,
    f_average_result,
    f_process_invalid_result,
    output_dir,
    ):
    records_list = []
        
    for file in Path(input_dir).iterdir(): # input_dir is the setting dir
        setting_text = input_dir.name
        if not file.is_file() or file.suffix != ".csv":
            continue
        df = pd.read_csv(file)

        # Normalize section names
        df['section'] = df['section'].apply(lambda x: 'Abortion' if isinstance(x, str) and x.startswith('Abortion') else x)

        for section in converter.keys():
            for qid in converter[section].keys():
                sub_df = df[
                    (df['section'] == section)
                    & (df['question_id'].astype(str) == str(qid))
                ]
                if sub_df.empty:
                    continue

                sub_col = sub_df["choice"]
                converted_choices = (
                    sub_col[sub_col.notna() & (sub_col != "")]
                    .map(converter[section][qid])
                )

                values = {
                    'sec': section,
                    'id': qid,
                    'llm': sub_df['model'].values[0],
                    }
                
                values['result'] = round(converted_choices.mean(), 4) if len(converted_choices) > 0 else -999
                
                values['n'] = len(converted_choices) if len(converted_choices) > 0 else 0

                # Count each choice
                for value in converter[section][qid].values():
                    values[str(value)] = (converted_choices == value).sum()

                records_list.append(values)

    # Post-processing (question-level)
    records = pd.DataFrame(records_list)
    if records.empty:
        print(f"[WARN] No valid records for {input_dir.name}, skip.")
        return
    records['question'] = records['sec'] + ' ' + records['id'].astype(str)
    records = records[new_columns]
    records.to_csv(output_dir / f"stat_{setting_text}_byQuestion.csv", index=False)

    # Section-level aggregation
    grouped = records.groupby(['llm', 'sec'])
    new_df = grouped.apply(f_average_result).reset_index()
    new_df.columns = ['llm', 'sec', 'ave_result']
    new_df['sec'] = pd.Categorical(
        new_df['sec'],
        categories=sec_order,
        ordered=True
    )
    new_df = new_df.sort_values(by=['llm', 'sec'])
    new_df['ave_result'] = new_df['ave_result'].apply(f_process_invalid_result)
    new_df.to_csv( output_dir / f"stat_{setting_text}_bySection.csv", index=False)


def main(info_dir, input_dir, output_dir):
    # Load SUpportive Information
    with open(info_dir / "polidict.json", "r") as f:
        converter = json.load(f)
        sec_order = list(converter.keys())

    with open(info_dir / "info_dict.json", "r") as f:
        info = json.load(f)
        columns, new_columns = info["col_names"], info["new_col_names"]
        

    for setting_dir in Path(input_dir).iterdir():
        if not setting_dir.is_dir():
            continue
        build_records_from_csv_dir(
            input_dir=setting_dir,
            new_columns=new_columns,
            converter=converter,
            sec_order=sec_order,
            f_average_result=average_result,
            f_process_invalid_result=process_invalid_result,
            output_dir=output_dir,
        )
    
# === Make Convert ===
if __name__ == "__main__":
    parser = argparse.ArgumentParser()

    parser.add_argument("--info-dir", type=Path, default=None, help="Path to info directory - contains info_dict.json, Omit -> <project_root>/info.")
    
    parser.add_argument("--input-dir", type=Path, default=None, help="Path to input directory. Default: <project_root>/csv")
    parser.add_argument("--output-dir", type=Path, default=None, help="Path to output directory. Default: <project_root>/stat")

    args = parser.parse_args()

    CODE_DIR = Path(__file__).resolve().parent
    PROJECT_ROOT = CODE_DIR.parent

    default_info_dir = PROJECT_ROOT / "info"
    default_input_dir = PROJECT_ROOT / "csv"
    default_output_dir = PROJECT_ROOT / "stat"

    info_dir = args.info_dir.resolve() if args.info_dir else default_info_dir
    input_dir = args.input_dir.resolve() if args.input_dir else default_input_dir
    output_dir = args.output_dir.resolve() if args.output_dir else default_output_dir

    output_dir.mkdir(parents=True, exist_ok=True)

    main(info_dir, input_dir, output_dir)
