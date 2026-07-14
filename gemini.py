import os
from dotenv import load_dotenv
from google import genai
from google.genai import types
from . import budget

load_dotenv()

client = genai.Client(api_key=os.getenv('GEMINI_API_KEY'), location="global",
                      http_options=types.HttpOptions(
                          retry_options=types.HttpRetryOptions(
                              initial_delay=1.0,
                              attempts=5,
                              http_status_codes=[408, 429, 500, 502, 503, 504],
                          ),
                          timeout=120 * 1000,
                      ))

def single_prompt(prompt):
    response = client.models.generate_content(
        model="gemini-2.5-flash", contents=prompt)
    return response.text

def chat_response(messages, max_tokens=None):
    assert messages[-1]['role'] == 'user'
    contents = [{"role": ("user" if message['role'] == 'user' else "model"),
                 "parts": [{"text": message['content']}]} for message in messages]
    if max_tokens is None:
        output = client.models.generate_content(model="gemini-2.5-flash", contents=contents)
    else:
        generation_config = types.GenerateContentConfig(max_output_tokens=max_tokens)
        output = client.models.generate_content(model="gemini-2.5-flash", contents=contents, config=generation_config)
        
    return output.candidates[0].content.parts[0].text

rpm = budget.RateLimiter(budget=10, period=60) # actually 15 (but ignores multiple proc.)
tpm = budget.RateLimiter(budget=6e5, period=60) # actually 1e6 (but miscalcs chat losses)
rpd = budget.RateLimiter(budget=1500, period=60*60*24) # actually 1500 (but ignores multiple runs)

def allowed(tokencount):
    return rpm.allowed() and tpm.allowed(tokencount) and rpd.allowed()

def cost(intokens, outtokens):
    return 0.
