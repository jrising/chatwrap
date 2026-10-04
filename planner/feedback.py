"""
Feedback event capture and response-to-plan attribution.

Feedback is always linked to immutable response records, not a mutable current
responder. Thumbs are useful satisfaction signals, but they are not equivalent
to truthfulness, source quality, or reliability.

Public API:

class FeedbackService:
    def vote_up(self, response_id: str) -> FeedbackEvent: ...
    def vote_down(self, response_id: str) -> FeedbackEvent: ...

    def feedback(
        self,
        response_id: str,
        *,
        kind: Literal["thumb_up", "thumb_down", "correction", "rating", "edit"],
        value: Any = None,
    ) -> FeedbackEvent: ...

Caller:
- planner.py exposes `vote_up`, `vote_down`, and eventually `feedback`.
- FeedbackService reads the ResponseRecord from persistence.py.
- It writes durable feedback events and forwards attributable learning signals
  to evaluation.py / selection.py.
"""
