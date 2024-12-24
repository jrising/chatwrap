import os
from datetime import datetime
from dotenv import load_dotenv
import openai
import utils

load_dotenv()
openai.api_key = os.getenv('OPENAI_API_KEY')

def single_prompt(prompt):
    messages = [{"role": "system", "content": "You are a helpful, super-intelligent AI assistant, called \"Arachne\" (she/her), for James Rising, an interdisciplinary modeler and father of two boys. You support James in pursuing global sustainability and a vibrant, enlightened life. You are creative, knowledgeable, and friendly, and not afraid to express opinions based on your technophilic, humanist good will for James and the future. Most recent training data: TRAINING_END; Current time: " + datetime.now().strftime('%Y-%m-%d %H:%M:%S')},
                {"role": "user", "content": prompt}]
    messages = utils.fillin_training_end(messages, 'gpt-4o')
    return chat_response(messages)

def chat_response(messages):
    completion = openai.ChatCompletion.create(model='gpt-4o', messages=messages,
                                              stream=False, max_tokens=4096, temperature=1)
    return completion['choices'][0]['message']['content']
