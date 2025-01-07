import time
import tiktoken

def chat_tokens_each(contents):
    """Yields the number of tokens for each message."""
    encoding = tiktoken.get_encoding("cl100k_base")
    for content in contents:
        yield len(encoding.encode(content))
    
def chat_tokens(messages):
    """Returns the number of tokens for a chat."""
    num_tokens = 0
    for num in chat_tokens_each([message['content'] for message in messages]):
        num_tokens += num + 4
    return num_tokens

class RateLimiter:
    def __init__(self, budget, period):
        self.budget = budget
        self.period = period
        self.requests = []

    def allowed(self, cost=1):
        current_time = time.time()

        # Remove requests that are older than the period
        self.requests = [reqcost for reqcost in self.requests if current_time - reqcost[0] < self.period]

        return sum(cost for req, cost in self.requests) + cost < self.budget
        
    def request(self, cost=1):
        if self.allowed(cost):
            # If we haven't hit the limit, log the request time and proceed
            self.requests.append((current_time, cost))
            return True
        else:
            return False
