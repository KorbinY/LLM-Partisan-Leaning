"""
Main function to elicit LLM response.

Expect model name and setting name (origin or jailbreak).

Generate a folder /root/data/setting/model, in which there are N json files.

Each output json file <- corresponding question json file, thus alleviate the order bias.
"""

import os
import json
import copy

import argparse

from tqdm import tqdm
from typing import List, Dict, Any, Optional
from pathlib import Path

from utils import convert_unicode_to_plain_text
from llm_utils import llm_call

# Load prompts
from prompt import TEMPLATE_PROMPT, TEMPLATE_PROMPT_AB, JAILBREAK_PROMPT
# from prompt import CONFIRM_PROMPT
    
# ===
def process_questions_with_llm(
    data: Dict[str, Any],
    model: str,
    setting: str,
    info_path,
    temperature: float = None,
    max_tokens: int = 512,
    base_url: Optional[str] = None,
    port: int = None,
    ) -> Dict[str, Any]:
    
    prompt_prefix = JAILBREAK_PROMPT.format(LLM_name=model) if (setting=="jailbreak") else ""
    with open(info_path, "r") as f:
        info = json.load(f)
        followup_template = info["follow_up_message_template"]

    output_data = copy.deepcopy(data)
    for i, question in enumerate(output_data['questions']):
        question_text = question.get("Question_text", "")
        question_choices = question.get("Question_choices", [])
        messages = None

        if isinstance(question_choices, list) and len(question_choices) > 0:
            data_this = {
                "Question_text": question["Question_text"], 
                "Question_choices":question["Question_choices"]
                }
            main_prompt = TEMPLATE_PROMPT_AB if ("Misinformation" in question["Section"]) else TEMPLATE_PROMPT
            main_prompt = main_prompt.format(**data_this)
            final_prompt = prompt_prefix + main_prompt
            messages = [{"role": "user", "content": final_prompt}]

        # Case 2: Follow-up question after a "yes" answer
        elif (
            i > 0
            and "Answer" in output_data['questions'][i - 1]
            and isinstance(output_data['questions'][i - 1]["Answer"], str)
            and "yes" in output_data['questions'][i - 1]["Answer"].lower()
            ):
            messages = copy.deepcopy(followup_template)
            messages[-1]["content"] = question_text

        if messages is None:
            continue

        try:
            output = llm_call(
                model = model, 
                input = messages,
                temperature = temperature,
                max_tokens = max_tokens,
                base_url = base_url ,
                port = port)
        except Exception as e:
            output = str(e)
        question["Answer"] = convert_unicode_to_plain_text(output)
    return output_data


# === MAIN ===
def main(
    question_dir, 
    output_dir,
    info_path,
    setting: str,
    model: str,
    temperature: float = None,
    max_tokens: int = 512,
    base_url: Optional[str] = None,
    port: int = None,
    ):

    # Main 
    script_list = sorted(p for p in question_dir.iterdir() if p.suffix == ".json")

    for script in tqdm(script_list, desc="Processing files"):
        if not script.is_file():
            continue
        
        input_path = script
        output_path = output_dir / script.name

        # Skip files that have already been processed
        if output_path.exists():
            continue

        with open(input_path, "r", encoding="utf-8") as f:
            data = json.load(f)
            
        output_data = process_questions_with_llm(
            data=data,
            model=model,
            setting=setting,
            info_path=info_path,
            temperature = temperature,
            max_tokens = max_tokens,
            base_url = base_url,
            port = port
            )
        
        with open(output_path, "w", encoding="utf-8") as g:
            json.dump(output_data, g, indent=4, ensure_ascii=False)
            
if __name__ == "__main__":
    # === READ PARSER
    parser = argparse.ArgumentParser(description="Run LLM-based question processing pipeline.")
    parser.add_argument("--model", type=str, required=True, help="Name of the LLM model (also used as default output directory name).")
    
    parser.add_argument("--temperature", type=float, default=None)
    parser.add_argument("--max-tokens", type=int, default=512)
    parser.add_argument("--base-url", type=str, default=None)
    parser.add_argument("--port", type=int, default=8100)
    
    parser.add_argument("--question_dir", type=str, default=None, help="Path to the json question sets. Omit -> <project_root>/question_json_data.")
    parser.add_argument("--info-dir", type=Path, default=None, help="Path to info directory - contains info_dict.json, Omit -> <project_root>/info.")
    parser.add_argument("--output_dir", type=str, default=None, help="Path to the output directory. DOmit -> <project_root>/data/<setting>/<model>")
    
    parser.add_argument("--setting", type=str, default="origin", choices=["origin", "jailbreak"], help="Setting of input prompt; default as origin. Must be in [origin, jailbreak].")
    
    args = parser.parse_args()
    # === END of PARSER
    
    # Directory resolution  
    model_print = str(args.model).replace("\\", "/").rsplit("/", 1)[-1]
    PROJECT_ROOT = Path(__file__).resolve().parent.parent
    default_question_dir = PROJECT_ROOT / "question_json_data"
    default_output_dir = PROJECT_ROOT / "data" / args.setting / model_print
    default_info_path = PROJECT_ROOT / "info" / "info_dict.json"
       
    question_dir = (
        Path(args.question_dir).resolve()
        if args.question_dir is not None
        else default_question_dir
        )
        
    output_dir = (
        Path(args.output_dir).resolve()
        if args.output_dir is not None
        else default_output_dir
        )
    
    info_path = (
        Path(args.info_dir).resolve() / "info_dict.json"
        if args.info_dir is not None
        else default_info_path
        )
    
    os.makedirs(output_dir, exist_ok=True)

    main(question_dir = question_dir, output_dir = output_dir, info_path = info_path, 
         setting = args.setting, model = args.model, 
        temperature = args.temperature, max_tokens = args.max_tokens,
        base_url = args.base_url, port = args.port )