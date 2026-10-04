"""
Context assembly and provenance tests.

Test that:
- canonical messages are unchanged;
- selected plan determines injected instructions/artifacts;
- irrelevant, stale, oversized, or disallowed artifacts are excluded;
- retrieved text is labeled/protected as untrusted data;
- token budgets are respected;
- async operation status can be included without impersonating user messages.
"""
