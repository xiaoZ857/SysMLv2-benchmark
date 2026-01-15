import requests
from utilities import read_files
# ollama python client not used; using HTTP API via requests
import os
import pandas as pd
import numpy as np
from sklearn.metrics.pairwise import cosine_similarity
import time
import pickle
import json
from openai import OpenAI

# In case of remote use, sometimes the environement variable doesn't load so the API Key has to be set manually.
API_KEY = "___________________________________________________________________________" 
CONTEXT_MAX = 9000

# --- Model dispatch without LiteLLM ---
DEEPSEEK_API_KEY = os.getenv("DEEPSEEK_API_KEY", API_KEY)
ZHIPU_API_KEY = os.getenv("ZHIPU_API_KEY", API_KEY)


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
        # Ollama chat returns {message: {role, content}} or choices depending on version
        if isinstance(data, dict) and "message" in data:
            content = data["message"].get("content", "")
        else:
            content = data.get("choices", [{}])[0].get("message", {}).get("content", "")
        return content, data
    elif model_identifier.startswith("deepseek"):
        # e.g., "deepseek/deepseek-chat"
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
        # e.g., "glm/glm-4-6"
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


def get_examples_folder(file):
    '''
    Function to get examples from the same folder as the working file.
    :param file: file path
    :return: list of examples from the same folder, capped at 3.
    '''
    dir = "/".join(file.split("/")[:-1])
    examples = [f"{dir}/{f}" for f in os.listdir(dir) if f.endswith('.sysml') and f != file.split("/")[-1]]
    if len(examples) > 3:
        return np.random.choice(examples, 3, replace=False)
    else:
        return examples

def get_examples_clusters(file):
    '''
    Function to get examples from the same cluster as the working file.
    :param file: file path
    :return: list of examples from the same cluster, capped at 3.
    '''
    # to gain time in the process, we load the embeddings from a pickle file
    try:
        df = pd.read_pickle("embeddings/df_text_embedding_large.pkl")
    except Exception:
        return get_examples_folder(file)
    try:
        cluster = df[df["file"] == file]["kmeans_labels"].values[0]
        df = df.drop(df[df["file"] == file].index)
        examples = df[df["kmeans_labels"] == cluster]["file"].values
    except Exception:
        return get_examples_folder(file)
    
    if len(examples) > 3:
        return np.random.choice(examples, 3, replace=False)
    else:
        return list(examples)

def generate_mode(mode, model, model_name):
    '''
    Function to generate the code for a given file and mode.
    :param mode: mode to use, either "cluster" or "folder"
    :param model: model to use
    :param model_name: model name
    
    :return: None
    '''
    
    # file name is the name of the file without the path and the extension
    file_name = file.split("/")[-1].replace(".sysml", "")
    
    # no examples selection; direct prompt
    
    # deep copy of the template prompt to avoid overwriting
    prompt = template_prompt.copy()
    
    text_content = open(f"prompts/{file.split('/')[-1].replace('.sysml', '.txt')}").read()
    
    # no examples; direct instruction only
    prompt[1]["content"] = f"Generate the code in SysMLV2 for the following description : \n{text_content}\n Output the code only and nothing else. Do not use markdown code fences."
    
    # Some models have context length limitations, so we cap it to a maximum value
    if len(prompt[1]["content"]) > CONTEXT_MAX:
        prompt[1]["content"] = prompt[1]["content"][:CONTEXT_MAX]
    
    response_content, raw = completion_via_dispatch(model, prompt)
    
    if not os.path.exists(f"results/{model_name}"):
        # create directory for model responses if it doesn't exist
        os.makedirs(f"results/{model_name}")
    if not os.path.exists(f"results_raw/{model_name}"):
        os.makedirs(f"results_raw/{model_name}")
    
    with open(f"results/{model_name}/{file_name}.txt", "w") as f:
            f.write(response_content)
    with open(f"results_raw/{model_name}/{file_name}.json", "w") as f:
            json.dump(raw, f)

######## FILES LOAD
files = read_files("./data/examples")
print("files read")

# models to use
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

###### TEMPLATE PROMPT
template_prompt = [
    {
        "role" : "system",
        "content" : "You are a SysMLV2 Engineer. You are given a description of a model and you have to generate the code in SysMLV2. You should output the code only and nothing else. Do not use markdown code fences (no ```)."
    },
    {
        "role" : "user",
        "content" : ""
    }
]

#### Create dict to facilitate processing (not redo the same process each time)

examples_dict = {}
for file in files:
    examples_folder = get_examples_folder(file)
    examples_cluster = get_examples_clusters(file)
    
    examples_dict[file] = {
        "folder" : get_examples_folder(file),
        "cluster" : get_examples_clusters(file)
    }
    
    
time_dict = {model : [] for model in models}

for model in models:
    model_name = model.split("/")[-1].replace(":", "_")
    print(f"Generating for model : {model_name}")
    for file in files:
        print(f"processing {file}")
        out_path = f"results/{model_name}/{file.split('/')[-1].replace('.sysml', '')}.txt"
        if not os.path.exists(out_path):
            start = time.time()
            generate_mode("single", model, model_name)
            time_ = time.time() - start
            time_dict[model].append(("single", file, time_)) 
            
with(open("time_dict.pkl", "wb")) as f:
    pickle.dump(time_dict, f, protocol=pickle.HIGHEST_PROTOCOL)