"""
Streaming lifecycle tests.

Test that:
- response ID and record exist before first chunk;
- completion latency is recorded after exhaustion;
- pre-output failures may retry according to policy;
- post-output failures do not silently change responder;
- feedback can be applied to partial/failed streamed responses.
"""
