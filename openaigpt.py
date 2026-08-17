import os
from datetime import datetime
from dotenv import load_dotenv
from openai import OpenAI

load_dotenv()

client = OpenAI(api_key=os.getenv('OPENAI_API_KEY'))
from . import budget

training_end = {'gpt-5.4-nano': '2025-08', 'gpt-4o': '2023-10', 'gpt-4o-mini': '2023-10',
                'gpt-4-turbo-preview': '2023-04', 'gpt-4': '2021-09',
                'gpt-3.5-turbo-0125': '2021-09', 'gpt-3.5-turbo': '2021-09'}

token_in_count = 0
token_out_count = 0

def fillin_training_end(messages, model):
    messages[0]['content'] = messages[0]['content'].replace("TRAINING_END", training_end.get(model, '2021-09'))
    return messages

def single_prompt(prompt, system_message=None):
    if system_message is None:
        messages = [{"role": "system", "content": "You are a helpful, super-intelligent AI assistant, called \"Arachne\" (she/her), for James Rising, an interdisciplinary modeler and father of two boys. You support James in pursuing global sustainability and a vibrant, enlightened life. You are creative, knowledgeable, and friendly, and not afraid to express opinions based on your technophilic, humanist good will for James and the future. Most recent training data: TRAINING_END; Current time: " + datetime.now().strftime('%Y-%m-%d %H:%M:%S')},
                    {"role": "user", "content": prompt}]
    elif system_message:
        messages = [{"role": "system", "content": system_message},
                    {"role": "user", "content": prompt}]
    else:
        messages = [{"role": "user", "content": prompt}]
    messages = fillin_training_end(messages, 'gpt-5.4-nano')
    return chat_response(messages)

def chat_response(messages, max_tokens=None):
    global token_in_count, token_out_count
    token_in_count += budget.chat_tokens(messages)
    if max_tokens is None:
        max_tokens = 4096 # not currently used
    completion = client.chat.completions.create(model='gpt-5.4-nano', messages=messages,
                                              stream=False, temperature=1)
    token_out_count += completion.usage.completion_tokens
    return completion.choices[0].message.content

def chat_response(messages, max_tokens=None):
    global token_in_count, token_out_count
    token_in_count += budget.chat_tokens(messages)
    if max_tokens is None:
        max_tokens = 4096 # not currently used
    completion = client.chat.completions.create(model='gpt-5.4-nano', messages=messages,
                                              stream=False, temperature=1)
    token_out_count += completion.usage.completion_tokens
    return completion.choices[0].message.content

def stream_response(messages, max_tokens=None):
    global token_in_count, token_out_count
    token_in_count += budget.chat_tokens(messages)
    if max_tokens is None:
        max_tokens = 4096 # not currently used
    completion = client.chat.completions.create(model="gpt-5.6-terra", messages=messages,
                                                stream=True, max_completion_tokens=3000,
                                                temperature=1, verbosity="low")
    for line in completion:
        if line.choices[0].delta.content:
            token = line.choices[0].delta.content
            token_out_count += 1
            yield token

def chat_response_nobudget(messages):
    completion = client.chat.completions.create(model='gpt-5.4-nano', messages=messages,
                                              stream=False, temperature=1)
    return completion.choices[0].message.content

def allowed(tokencount):
    return True

def cost(intokens, outtokens):
    return 2.50 * intokens / 1e6 + 10.00 * outtokens / 1e6
