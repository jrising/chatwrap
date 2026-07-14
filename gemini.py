import os
from dotenv import load_dotenv
import google.generativeai as genai
from . import budget

load_dotenv()
genai.configure(api_key=os.getenv('GEMINI_API_KEY'))

model = genai.GenerativeModel('gemini-2.5-flash')

def single_prompt(prompt):
    response = model.generate_content(prompt)
    return response.text

def chat_response(messages):
    assert messages[-1]['role'] == 'user'
    chat = model.start_chat(history=[{"role": ("user" if message['role'] == 'user' else "model"),
                                      "parts": message['content']} for message in messages[:-1]])
    return chat.send_message(messages[-1]['content'])

rpm = budget.RateLimiter(budget=10, period=60) # actually 15 (but ignores multiple proc.)
tpm = budget.RateLimiter(budget=6e5, period=60) # actually 1e6 (but miscalcs chat losses)
rpd = budget.RateLimiter(budget=1500, period=60*60*24) # actually 1500 (but ignores multiple runs)

def allowed(tokencount):
    return rpm.allowed() and tpm.allowed(tokencount) and rpd.allowed()

def cost(intokens, outtokens):
    return 0.
