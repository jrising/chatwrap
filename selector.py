import time, copy, random
from . import budget

class BayesSelector:
    def __init__(self, responders, debug=False):
        # Responders should be a list of objects each with allowed(), cost(messages), and chat_response(messages) methods
        self.responders = responders
        self.successes = {responder: 0 for responder in responders}
        self.failures = {responder: 0 for responder in responders}
        self.totaltime = {responder: 1 for responder in responders}
        self.tokentime = {responder: 1e3 for responder in responders}
        self.last_responder = None
        self.debug = debug

    def _weighted_probability(self, responder, tokens):
        # Calculate a weighted probability of success based on past performance and cost.
        # Success probability with Laplace smoothing.
        success_prob = (self.successes[responder] + 1) / (self.successes[responder] + self.failures[responder] + len(self.responders))
        totalcost = responder.cost(tokens, 4096) + tokens * (self.totaltime[responder] / self.tokentime[responder]) / 60. # $1 / minute
        
        return success_prob / totalcost

    def chat_response(self, messages, max_tokens=None):
        if self.debug:
            prefix = " ".join([message['role'][0] + ":" + str(len(message['content'])) for message in messages[:-1]])
            print(prefix + "\n" + messages[-1]['role'] + ": " + messages[-1]['content'])
        
        tokens = budget.chat_tokens(messages)

        # Select responder based on weighted success probability over cost
        probabilities = [(self._weighted_probability(responder, tokens) if responder.allowed(tokens) else 0) for responder in self.responders]

        while sum(probabilities) > 0:
            total_probability = sum(probabilities)
            scaled_probabilities = [prob / total_probability for prob in probabilities]
        
            selected_responder = random.choices(self.responders, weights=scaled_probabilities)[0]
        
            self.last_responder = selected_responder
            try:
                before = time.time()
                response = selected_responder.chat_response(messages, max_tokens=max_tokens)
                after = time.time()
            except Exception as ex:
                ## Problem with this responder; try another one
                print(f"Failed to call {selected_responder}.")
                probabilities[self.responders.index(selected_responder)] = 0
                continue

            self.totaltime[selected_responder] += after - before
            self.tokentime[selected_responder] += tokens

            if self.debug:
                print("assistant: " + response)
        
            return response

    def stream_response(self, messages, max_tokens=None):
        """Return a blocking iterator of streamed text chunks."""
        if self.debug:
            prefix = " ".join(
                m["role"][0] + ":" + str(len(m["content"]))
                for m in messages[:-1]
            )
            print(prefix + "\n" + messages[-1]["role"] + ": " + messages[-1]["content"])

        tokens = budget.chat_tokens(messages)
        probabilities = [
            self._weighted_probability(responder, tokens)
            if responder.allowed(tokens) else 0
            for responder in self.responders
        ]

        while sum(probabilities) > 0:
            total = sum(probabilities)
            selected = random.choices(
                self.responders,
                weights=[p / total for p in probabilities],
            )[0]

            self.last_responder = selected
            before = time.time()

            try:
                stream = selected.stream_response(messages, max_tokens=max_tokens)
            except Exception:
                print(f"Failed to start stream from {selected}.")
                probabilities[self.responders.index(selected)] = 0
                continue

            def measured_stream():
                try:
                    for chunk in stream:
                        yield chunk
                except Exception:
                    # Cannot safely switch models after visible output has begun.
                    # Record failure through vote_down / explicit instrumentation.
                    raise
                finally:
                    elapsed = time.time() - before
                    self.totaltime[selected] += elapsed
                    self.tokentime[selected] += tokens

            return measured_stream()

        raise RuntimeError("No responder was available.")

    def success(self):
        if self.last_responder is not None:
            self.successes[self.last_responder] += 1

    def failure(self):
        if self.last_responder is not None:
            self.failures[self.last_responder] += 1

    def copy(self):
        # Create a deep copy of the object, including a copy of successes and failures
        return copy.deepcopy(self)

    def __str__(self):
        return "\n".join(
            f"{responder}: Successes={self.successes[responder]}, Failures={self.failures[responder]}, Time / Token={self.totaltime[responder] / self.tokentime[responder]}"
            for responder in self.responders)

