"""
Selection-policy tests.

Test that:
- unavailable models/plans are excluded;
- priors influence cold-start choices;
- positive and negative feedback affect attributed plans;
- cost and latency are soft penalties;
- bounded exploration occurs;
- high-stakes context limits exploration and increases quality/risk weighting;
- plan configuration variants remain distinct learning identities.
"""
