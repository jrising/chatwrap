import os
from dotenv import load_dotenv
import google.generativeai as genai
from . import budget

load_dotenv()
genai.configure(api_key=os.getenv('GEMINI_API_KEY'))

def single_prompt(prompt):
    response = genai.generate_text('gemini-1.5-flash', prompt)
    return response.text

def chat_response(messages):
    assert messages[-1]['role'] == 'user'
    response = genai.chat(model='gemini-1.5-flash',
                          messages=[{#"role": ("user" if message['role'] == 'user' else "model"),
                                     "content": message['content']} for message in messages])
    return response.last

rpm = budget.RateLimiter(budget=10, period=60) # actually 15 (but ignores multiple proc.)
tpm = budget.RateLimiter(budget=6e5, period=60) # actually 1e6 (but miscalcs chat losses)
rpd = budget.RateLimiter(budget=1500, period=60*60*24) # actually 1500 (but ignores multiple runs)

def allowed(tokencount):
    return rpm.allowed() and tpm.allowed(tokencount) and rpd.allowed()

def cost(intokens, outtokens):
    return 0.
