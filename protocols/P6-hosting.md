# P6 · Local control of the open model

14 December 2026. Working questions only. Further generation uses no relay.
The open arm uses Qwen-Agent with the official multimodal Qwen4-35B-A3B-FP8
snapshot at revision 96ea0a8503cae69ab63ba4710bce595e50d2998e. Compare the
fixed multimodal baseline (S2) and the evidence agent (S3) on the same
snapshot. Earlier hosted responses differ in route and precision and cannot
isolate the effect of this change.

Use one private, time-limited GPU worker, a loopback listener and an SSH
tunnel. Verify the snapshot, 1,048,576-token server window and a synthetic
image plus a function call before study requests. Set a 1,000,000-token input
ceiling in the native client. These are configuration limits. They do not
measure effective recall at maximum length. Record unsuccessful starts and
release the instance at the end of each experiment, including on failure.

The first guided comparison retains the registered 12-search allowance,
10 unique hits and 900-second wall clock for S3. S2 has one search with ten
texts and three images. Both use the same initial ranking. A wider search
and disclosure of the assessment rubric are separate interventions. Allow
no reference, test, clinical judgment or family identifier into a prompt.
The frontier arm continues to use the local CLI at high reasoning effort.
