"""A fixed, domain-general skill distilled from executable development examples."""

CODING_SKILL = """Before writing the function, identify its input and output contract. Privately
trace a minimal case and a nearby case that exercises a different branch.
Check boundary indices, repeated values, ties, and empty inputs when relevant.
Track what changes after one iteration and check that every return path
matches the contract. Keep the requested interface and output format."""

# Similar-length procedure using the same extra prompt position and text budget.
GENERIC_CONTROL = """Before writing the function, read the whole request and decide on a clear
approach. Keep the implementation easy to follow. Use straightforward names
and structure, and avoid unnecessary complexity. Review the proposed result
for consistency and give a complete response. Keep the requested interface
and output format."""
