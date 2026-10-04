"""
Integration tests for the stable synchronous Planner API.

Test:
- legacy tool registration works;
- model registration and explicit plan generation work;
- chat_response returns Response with ID/model;
- stream_response is iterable and allocates ID before iteration;
- response records persist selected plan attribution;
- vote_up/down affect only the recorded response plan;
- poll/ongoing/async_status preserve initial compatibility.
"""
