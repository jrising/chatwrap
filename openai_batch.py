import os, pickle, json, datetime
import pandas as pd
from dotenv import load_dotenv
from openai import OpenAI

def submit_batch(client, workfilepath, savefilepath, prompts):
    with open(workfilepath, 'w') as fp:
        for key in prompts:
            line = dict(custom_id=str(key),
                        method='POST',
                        url="/v1/chat/completions",
                        body={'model': 'gpt-4o',
                              "messages": [{"role": "user", "content": prompts[key]}],
                              'max_tokens': 1000})
    
            json.dump(line, fp)
            fp.write("\n")

    batch_input_file = client.files.create(
        file=open(workfilepath, "rb"),
        purpose="batch"
    )

    batch_input_file_id = batch_input_file.id
    
    batch = client.batches.create(
        input_file_id=batch_input_file_id,
        endpoint="/v1/chat/completions",
        completion_window="24h",
        metadata={'type': 'litrev'}
    )

    with open(savefilepath, 'wb') as fp:
        pickle.dump(batch, fp)

def get_batch_status(client, savefilepath):
    with open(savefilepath, 'rb') as fp:
        batch = pickle.load(fp)

    return client.batches.retrieve(batch.id)
        
def check_batch(client, savefilepath):
    batch = get_batch_status(client, savefilepath)
    if batch.status in ['failed', 'expired', 'cancelling', 'cancelled']:
        print("Batch status: " + batch.status)
    elif batch.status == 'completed':
        print("Processing batch.")
        content = client.files.content(batch.output_file_id)
        lines = content.text.strip().split('\n')
        responses = {}
        for line in lines:
            rowcont = json.loads(line)
            response = rowcont['response']['body']['choices'][0]['message']['content']
            responses[rowcont['custom_id']] = response
        return responses

    print("Still processing.")
    return {} # Don't delete

def main_flow(client, workfilepath, savefilepath, get_prompts):
    responses = {}
    if os.path.exists(savefilepath):
        print("Checking OpenAI batch.")
        responses = check_batch(client, savefilepath)
        if responses:
            os.remove(savefilepath)
            if os.path.exists(workfilepath):
                os.remove(workfilepath)
            return responses # record before going on

    if not os.path.exists(savefilepath):
        prompts = get_prompts()
        if len(prompts) > 0:
            print("Submitting OpenAI batch.")
            submit_batch(client, workfilepath, savefilepath, prompts)
        
    print("Batch loop done.")
    return responses

def check_status(client, workfilepath, savefilepath, get_prompts):
    print("OpenAI batch status:")
    if os.path.exists(savefilepath):
        with open(workfilepath, 'r') as fp:
            line_count = len(fp.readlines())
        print(f"Batch pending: {line_count}")
        print("Batch status: " + get_batch_status(client, savefilepath).status)
    else:
        print("No pending batch.")

    prompts = get_prompts()
    print(f"OpenAI remaining: {len(prompts)}")
