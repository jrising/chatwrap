import os, pickle, json, datetime
import pandas as pd
from dotenv import load_dotenv
from google import genai
from google.genai import types

def submit_batch(client, workfilepath, savefilepath, prompts, display_name="my-batch-requests"):
    with open(workfilepath, 'w') as fp:
        for key in prompts:
            line = dict(key=str(key),
                        request={"contents": [{"role": "user", "parts": [{'text': prompts[key]}]}]})
    
            json.dump(line, fp)
            fp.write("\n")

    uploaded_file = client.files.upload(
        file=workfilepath,
        config=types.UploadFileConfig(display_name=display_name, mime_type='jsonl')
    )

    file_batch_job = client.batches.create(
        model="gemini-2.5-flash",
        src=uploaded_file.name,
        config={
            'display_name': display_name
        }
    )

    with open(savefilepath, 'wb') as fp:
        pickle.dump(file_batch_job, fp)

def get_batch_status(client, savefilepath):
    with open(savefilepath, 'rb') as fp:
        file_batch_job = pickle.load(fp)

    return client.batches.get(name=file_batch_job.name)
        
def check_batch(client, savefilepath):
    batch = get_batch_status(client, savefilepath)
    if batch.state.name in ['JOB_STATE_FAILED', 'JOB_STATE_EXPIRED', 'JOB_STATE_CANCELLED']:
        print("Batch status: " + batch.state.name)
    elif batch.state.name == 'JOB_STATE_SUCCEEDED':
        print("Processing batch.")
        if batch.dest and batch.dest.file_name:
            # Results are in a file
            result_file_name = batch.dest.file_name

            print("Downloading result file content...")
            file_content = client.files.download(file=result_file_name)
            lines = file_content.decode('utf-8').strip().split('\n')
            
            responses = {}
            for line in lines:
                rowcont = json.loads(line)
                if 'response' not in rowcont:
                    print("Failed row:")
                    print(rowcont)
                elif 'parts' not in rowcont['response']['candidates'][0]['content']:
                    print("Failed row (2):")
                    print(rowcont['response']['candidates'][0]['content'])
                else:
                    response = rowcont['response']['candidates'][0]['content']['parts'][0]['text']
                    responses[rowcont['key']] = response
            return responses
        else:
            print("No results found.")

    print(f"Still processing: {batch.state.name}")
    return {} # Don't delete

def main_flow(client, workfilepath, savefilepath, get_prompts):
    responses = {}
    if os.path.exists(savefilepath):
        print("Checking Gemini batch.")
        responses = check_batch(client, savefilepath)
        if responses:
            os.remove(savefilepath)
            if os.path.exists(workfilepath):
                os.remove(workfilepath)
            return responses # record before going on

    if not os.path.exists(savefilepath):
        prompts = get_prompts()
        if len(prompts) > 0:
            print("Submitting Gemini batch.")
            submit_batch(client, workfilepath, savefilepath, prompts)
        
    print("Batch loop done.")
    return responses

def check_status(client, workfilepath, savefilepath, get_prompts):
    print("Gemini batch status:")
    if os.path.exists(savefilepath):
        with open(workfilepath, 'r') as fp:
            line_count = len(fp.readlines())
        print(f"Batch pending: {line_count}")
        print("Batch status: " + get_batch_status(client, savefilepath).state.name)
    else:
        print("No pending batch.")

    prompts = get_prompts()
    print(f"Gemini remaining: {len(prompts)}")
