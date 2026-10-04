"""
Workflow DAG, event, reducer, and delivery tests.

Test that:
- independent operations are runnable concurrently;
- dependencies block downstream operations;
- operation completion creates artifacts/events/state patches;
- state patches do not alter transcript history;
- delivery policy prevents unwanted visible updates;
- material corrections create linked new AsyncUpdates;
- event history supports complete audit reconstruction.
"""
