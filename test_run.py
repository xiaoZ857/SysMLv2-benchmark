import os
import json
import time
import requests
from utilities import read_files
from openai import OpenAI

CONTEXT_MAX = 9000
# API Keys
DEEPSEEK_API_KEY = os.getenv("DEEPSEEK_API_KEY", "sk-548bc2edda2c43c4afcd08b152106bed")
ZHIPU_API_KEY = os.getenv("ZHIPU_API_KEY", "b3c840a3c72340e2b2c201dae5ef0b26.acbiPo3kvbMhHb72")


def list_ollama_models():
    try:
        resp = requests.get("http://localhost:11434/api/tags")
        data = resp.json()
        return [m.get("name", "") for m in data.get("models", [])]
    except Exception:
        return []


def completion_via_dispatch(model_identifier, messages):
    if model_identifier.startswith("ollama/"):
        name = model_identifier.split("/", 1)[1]
        url = "http://localhost:11434/api/chat"
        resp = requests.post(url, json={"model": name, "messages": messages, "stream": False})
        resp.raise_for_status()
        data = resp.json()
        if isinstance(data, dict) and "message" in data:
            content = data["message"].get("content", "")
        else:
            content = data.get("choices", [{}])[0].get("message", {}).get("content", "")
        return content, data
    elif model_identifier.startswith("deepseek"):
        name = model_identifier.split("/", 1)[1] if "/" in model_identifier else "deepseek-chat"
        openai_client = OpenAI(api_key=DEEPSEEK_API_KEY, base_url="https://api.deepseek.com")
        response = openai_client.chat.completions.create(
            model=name,
            messages=messages,
            stream=False
        )
        data = response.model_dump()
        content = response.choices[0].message.content
        return content, data
    elif model_identifier.startswith("glm"):
        name = model_identifier.split("/", 1)[1] if "/" in model_identifier else "glm-4-6"
        url = "https://open.bigmodel.cn/api/paas/v4/chat/completions"
        headers = {"Authorization": f"Bearer {ZHIPU_API_KEY}"}
        payload = {"model": name, "messages": messages}
        resp = requests.post(url, headers=headers, json=payload)
        resp.raise_for_status()
        data = resp.json()
        content = data["choices"][0]["message"]["content"]
        return content, data
    else:
        raise ValueError(f"Unsupported model identifier: {model_identifier}")


def build_messages(description_text: str):
    system = {
        "role": "system",
        "content": (
            "You are a SysMLV2 Engineer. You are given a description of a model and you have to "
            "generate the code in SysMLV2. You should output the code only and nothing else. "
            "Do not use markdown code fences (no ```)."
        ),
    }
    user = {
        "role": "user",
        "content": (
            "Generate the code in SysMLV2 for the following description : \n"
            + description_text
            + "\n Output the code only and nothing else. Do not use markdown code fences."
        ),
    }
    if len(user["content"]) > CONTEXT_MAX:
        user["content"] = user["content"][:CONTEXT_MAX]
    return [system, user]


if __name__ == "__main__":
    # pick one ground-truth sysml and its prompt
    files = read_files("./data/examples")
    target_file = files[0]
    base = target_file.split("/")[-1].replace(".sysml", "")
    prompt_path = f"prompts/{base}.txt"
    if not os.path.exists(prompt_path):
        raise FileNotFoundError(f"Prompt file not found: {prompt_path}")

    description = open(prompt_path, "r", encoding="utf-8").read()
    messages = build_messages(description)

    # model list
    models = [
        "ollama/llama3.2:3b",
        "ollama/mistral:7b",
        "ollama/qwen3:8b",
        "ollama/gemma3:12b",
        "ollama/deepseek-r1:14b",
        "ollama/phi4:14b",
        "ollama/gpt-oss:20b",
        "deepseek/deepseek-chat",
        "glm/glm-4.6",
    ]
    print("Models:", models)

    for model in models:
        model_name = model.split("/")[-1].replace(":", "_")
        print(f"Testing model: {model_name}")
        content, raw = completion_via_dispatch(model, messages)

        # ensure dirs
        os.makedirs(f"results/{model_name}", exist_ok=True)
        os.makedirs(f"results_raw/{model_name}", exist_ok=True)
        os.makedirs(f"results_test/{model_name}", exist_ok=True)

        # save to benchmark results for metrics
        with open(f"results/{model_name}/{base}.txt", "w", encoding="utf-8") as f:
            f.write(content)
        # save raw json separately & test copy
        with open(f"results_raw/{model_name}/{base}.json", "w", encoding="utf-8") as f:
            json.dump(raw, f)
        with open(f"results_test/{model_name}/{base}.txt", "w", encoding="utf-8") as f:
            f.write(content)

        print(f"Saved outputs for {model_name} -> results/{model_name}/{base}.txt and results_raw/{model_name}/{base}.json")

    print("Single-task generation finished for all models. Now you can run metrics:")
    print("python metrics\\blue.py")
    print("python metrics\\rouge.py")
