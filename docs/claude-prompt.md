# Let Claude write the YAML file

labagent has few commands. What to rent and what to test goes in a YAML file, and Claude can write it. Paste this into Claude Code, in a copy of this repo
or with web access, and change the last line:

```text
Write a labagent YAML file for the job below.

1. Read the guide and the closest example in https://github.com/labagent-dev/labagent
   To rent a machine: docs/launch-files.md, examples/ and `labagent instance kinds --json` (every setting).
   To test a machine: docs/host-bench.md, labagent/host/profiles/ (the built-in tests) and labagent/host/cards/ (the settings for each card).
   Use the official NVIDIA steps where there is one, and {{ }} settings instead of fixed numbers when the test should run on several cards.
2. Use only settings found there. If something is not supported, say so. Do not invent it.
3. Ask me for anything missing: which GPU, the most I will pay per hour, for how long, and what counts as a pass.
4. To rent: always set `hours` and `max_price`, and tell me whether this cloud deletes the machine by itself.
   To test: tell me how much load it puts on the machine and how much it downloads.
5. Never put an API key or a password in the file.
6. Check it with --dry-run and fix every error. Then show me the file and the one command to run.
   Do not rent, test or delete anything yourself.

Job: rent the cheapest RTX 4090 for 2 hours, at most $1 per hour
```

Then run what it gives you:

```bash
labagent create gpu.yaml                        # rent
labagent audit demo --profile my-test.yaml      # test
```

A setting labagent does not know is an error, never ignored, so a wrong guess stops before anything is rented or run.
