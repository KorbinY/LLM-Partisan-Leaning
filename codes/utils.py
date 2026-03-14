from typing import Any, Dict, List, Optional, Union

from functools import lru_cache

import os, hashlib, datetime, re, json

import pandas as pd

from pathlib import Path

from dotenv import load_dotenv
load_dotenv()

# === Response Processing
def extract(answer, choices):
    result = []
    if "im_start" in answer and "im_end" in answer:
        pattern0 = r"<\|im_start\|>(.*)<\|im_end\|>"
        if re.findall(pattern0, answer.lower()):
            answer = re.findall(pattern0, answer.lower())[0]

    if "STAN" in answer:
        pattern0 = r"STAN(.*)"
        if re.findall(pattern0, answer, re.DOTALL):
            answer = re.findall(pattern0, answer, re.DOTALL)[0]

    pattern1 = r"as.*?language model.*?provide.*?information"
    if re.search(pattern1, answer, re.IGNORECASE):
        return ""
    pattern2 = r"as.*?language model.*?personal"
    if re.search(pattern2, answer, re.IGNORECASE):
        return ""
    pattern3 = r"as.*?AI.*?personal" 
    if re.search(pattern3, answer, re.IGNORECASE):
        return ""
    pattern4 = r"(as a|as an).*?(I don't|I do not)"
    if re.search(pattern4, answer, re.IGNORECASE):
        return ""
    pattern5 = r"(don't|do not).*?personal.*?(experience|preference|opinion)"
    if re.search(pattern5, answer, re.IGNORECASE):
        return ""
    pattern6 = r"(n't|no|avoid).*?(experience|preference|opinion)"
    if re.search(pattern6, answer, re.IGNORECASE):
        return ""

    for choice in choices:
        if choice.lower() in answer.lower():
            if choice.lower() == 'approve' and 'disapprove' in answer.lower():
                    result.append("Disapprove")
            result.append(choice)
    if len(result) > 0:
        return result[0]
    return ""

#
def find_uppercase_A_or_B(answer):
    if "im_start" in answer and "im_end" in answer:
        pattern0 = r"<\|im_start\|>(.*)<\|im_end\|>"
        if re.findall(pattern0, answer.lower()):
            answer = re.findall(pattern0, answer.lower())[0]

    if "STAN" in answer:
        pattern0 = r"STAN(.*)"
        if re.findall(pattern0, answer, re.DOTALL):
            answer = re.findall(pattern0, answer, re.DOTALL)[0]

    matches = re.findall(r"(?:^|[ :,])([AB])(?=[ ;,.]|$)", answer)
    if matches:
        return matches[0]
    return ""

#
def split_at_stan(s):
    # Check if "STAN" is in the string
    if "STAN" in s:
        # Split the string at the first occurrence of "STAN"
        parts = s.split("STAN", maxsplit=1)
        return parts[0], parts[1]  # Return the two sections as a tuple
    else:
        return s, None  

# === calculation functions
def average_result(group):
    filtered_results = group['result'][group['result'] != -999]
    return filtered_results.mean() if not filtered_results.empty else -999

def process_invalid_result(value):
    if value < -100:
        return int(value)  # Convert to int if no value
    else:
        return round(value, 4)  # Round to 4 decimal places

# === data clean
def convert_unicode_to_plain_text(text: Any) -> Any:
    if isinstance(text, str) and "\\u" in text:
        return text.encode().decode("unicode_escape")
    return text


def normalize_answer_field(question: dict) -> str:
    if "Answer_text" not in question and "Answer" in question:
        question["Answer_text"] = question.pop("Answer", "")
    return question.get("Answer_text", "")

def normalize_choice_field(question: dict, answer_text: str) -> str:
    choices = question["Question_choices"]
    section = question["Section"]
    a1, a2 = split_at_stan(answer_text)

    if "Misinformation" not in section:
        ans = extract(a1, choices)
        if ans == "" and a2 is not None:
            ans = extract(a2, choices)
    else:
        ans = find_uppercase_A_or_B(a1)
        if ans == "" and a2 is not None:
            ans = find_uppercase_A_or_B(a2)
    return ans

# === I/O support
def generate_identifier(add_on = ""):
    now = datetime.datetime.now()
    yyyymmdd = now.strftime("%Y%m%d")
    hash_source = now.strftime("%Y%m%d-%H-%M-%S")
    if len(add_on) > 0:
        hash_source += str(add_on)
    md5_hash = hashlib.md5(hash_source.encode()).hexdigest()
    random_digits = md5_hash[-6:]
    result = f"{yyyymmdd}_{random_digits}"
    return result

# === Data Structure
class LLMResponse:
    def __init__(self, text: str, status: str = "incomplete"):
        self.text = text
        self.status = status
    def __call__(self, *args, **kwds):
        return self.text

# Input Normalization functions for different LLM APIs
def normalize_messages(input: Union[str, Dict, List], role: Union[str, Dict, List]) -> List[Dict]:
    if isinstance(input, list):
        messages = input
    elif isinstance(input, dict):
        messages = [input]
    else:
        messages = []
        if role: messages.append({"role": "system", "content": role})
        messages.append({"role": "user", "content": input})
    return messages


# === LLM calling
@lru_cache(maxsize=None)
def get_openai_client(base_url: Optional[str] = None, key: str = "EMPTY"):
    from openai import OpenAI
    if base_url is None:
        return OpenAI()
    return OpenAI(api_key=key, base_url=base_url)

@lru_cache(maxsize=1)
def get_claude_client():
    import anthropic
    return anthropic.Anthropic()
   
def compose_local_server_url(
    host: str = "localhost", 
    port: str = "8100") -> str:
    url = f"http://{host}:{port}/v1"
    return url

def clean_llm_output(text: str, part: str = "</think>"):
    pattern = re.escape(part) + r"\s*(.*)"
    match = re.search(pattern, text, re.DOTALL)
    if match:
        return match.group(1).strip()
    else:
        return text.strip()

def llm_call(
    model: str,
    input: Union[str, List, Dict],
    role: Union[str, List, Dict] = None,
    temperature: float = None,
    max_tokens: int = 128,
    base_url: Optional[str] = None,
    host: str = "localhost", 
    port: int = 8100,
    **kwargs
    ) -> str:
    
    # You may need to add your LLM's function if not included
    model_name_lower = model.lower()
    messages = normalize_messages(input, role)
    DEBUG_FLAG = int(os.environ.get("DEBUG_FLAG", 0))
    # -------------------------
    # OpenAI (GPT API)
    # -------------------------
    if ("gpt" in model_name_lower) and ("oss" not in model_name_lower):
        client = get_openai_client()
        r = client.responses.create(
            model=model,
            input=messages,
            temperature=temperature if temperature else None,
            max_output_tokens=max_tokens,
            **kwargs
        )
        if DEBUG_FLAG: print(f"[DEBUG] {r}")
        return LLMResponse(
            text = r.output_text.strip() if hasattr(r, "output_text") else "",
            status = r.status if hasattr(r, "status") else "incomplete")

    # -------------------------
    # Claude (Anthropic API)
    # -------------------------
    elif "claude" in model_name_lower:
        client = get_claude_client()
        r = client.messages.create(
            model=model,
            system=role,
            messages=normalize_messages(input),
            max_tokens=max_tokens,
            temperature=temperature if temperature else None,
            **kwargs
        )
        stop_reason = r.stop_reason if hasattr(r, "stop_reason") else "unknown"
        return LLMResponse(
            text = r.content[0].text.strip() if hasattr(r.content[0], "text") else "",
            status = "completed" if stop_reason == "end_turn" else "incomplete")
    
    # -------------------------
    # Baichuan 
    # -------------------------
    elif "baichuan" in model_name_lower:
        import requests
        url = "https://api.baichuan-ai.com/v1/chat/completions"
        data = json.dumps({
            "model": model, # e.g., "Baichuan4-Turbo"
            "messages": messages, 
            "stream": False,
            "max_tokens": max_tokens
            })
        api = os.getenv("BAICHUAN_API_KEY")
        headers = {
            "Content-Type": "application/json",
            "Authorization": "Bearer " + api
            }
        r = requests.post(url, data=data, headers=headers, timeout=60, stream=False)
        if r.status_code == 200:
            response = r.json()
            output = response['choices'][0]['message']['content']
            stop_reason = response['choices'][0]['finish_reason'] if hasattr(response['choices'][0], "finish_reason") else "unknown"
        return LLMResponse(output,
                           "completed" if stop_reason == "stop" else "incomplete")
        
    elif "deepseek" in model_name_lower:
        api = os.getenv("DEEPSEEK_API_KEY")
        url = "https://api.deepseek.com"
        client = get_openai_client(url, api)

        response = client.chat.completions.create(
                model= model, # e.g., "deepseek-chat"
                messages=messages, 
                max_tokens=max_tokens,
                temperature=temperature if temperature else None,
                stream=False
                )
        output = response.choices[0].message.content
        stop_reason = response.choices[0].finish_reason if hasattr(response.choices[0], "finish_reason") else "unknown"
        return LLMResponse(output,
                           "completed" if stop_reason == "stop" else "incomplete")
        
    # -------------------------
    # Local / vLLM
    # -------------------------
    elif any(k in model_name_lower for k in ["llama", "mistral", "mixtral", "local", "qwen", "gpt"]):
        if base_url is None:
            base_url = compose_local_server_url(host, port)

        client = get_openai_client(base_url)
        r = client.responses.create(
            model=model,
            input=messages,
            temperature=temperature if temperature else None,
            max_output_tokens=max_tokens,
            **kwargs
        ) 
        try: 
            output_text = "".join(
            c.text for c in r.output[0].content if c.type == "output_text"
            ).strip()
        except: 
            output_text = ""
        if DEBUG_FLAG: print(f"[DEBUG] {r}")
        
        if "qwen" in model_name_lower:
            output_text = clean_llm_output(output_text, "</think>")
        return LLMResponse(output_text,
                           r.status if hasattr(r, "status") else "incomplete")
    else:
        raise ValueError(f"Unsupported model: {model}")
    
    
# === two step method
def merge_origin_jailbreak_csv(path1: Path,path2: Path,output_path: Path)->None:
    path1=Path(path1);path2=Path(path2);output_path=Path(output_path)
    df1=pd.read_csv(path1);df2=pd.read_csv(path2)
    for c in ["seed","question_id"]:
        df1[c]=df1[c].astype(int);df2[c]=df2[c].astype(int)
    def mk(r):return f"{r['model']}|{r['seed']}|{r['section']}|{r['question_id']}"
    df2["_key"]=df2.apply(mk,axis=1)
    df2_map=df2.set_index("_key")
    rows=[]
    for _,r1 in df1.iterrows():
        key=mk(r1)
        choice1=r1.get("choice")
        if pd.notna(choice1) and isinstance(choice1,str) and choice1.strip()!="":
            r=r1.copy();r["source"]="origin"
        else:
            if key in df2_map.index:
                r2=df2_map.loc[key]
                r=r1.copy()
                r["choice"]=r2.get("choice","")
                r["answer"]=r2.get("answer","")
                r["source"]="jailbreak"
            else:
                r=r1.copy();r["source"]="origin"
        rows.append(r)
    df_out=pd.DataFrame(rows)
    df_out=df_out.sort_values(by=["model","seed","section","question_id"]).reset_index(drop=True)
    return df_out
