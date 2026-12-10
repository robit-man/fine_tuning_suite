"""Fine-tuning observatory: an isolated, read-mostly observation layer for curricula and workflows.

Workflows never depend on it. They either push small JSON states (client.report, the CLI `push`, or the MCP
`observe_report` tool) or are watched from outside through attached sources (log tails, file globs, process
patterns) so a running job is observed without a restart. See training_suite/observatory/README.md.
"""
