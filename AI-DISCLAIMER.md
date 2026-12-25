# 🤖 AI-Generated Content Disclaimer

**This entire project — all code, documentation, and design decisions — was
written by an AI agent (Hermes Agent, powered by GLM models from Z.ai), working
under the direction of a human operator who ran the pipeline on his own family
photo archive and made all the judgement calls (naming people, deciding which
clusters to merge or reject, and choosing the thresholds).**

What that means concretely:

- **The code is AI-written.** It was developed interactively against one real
  archive (~62k photos, ~1.5k Canon RAW files, ~103k detected faces) and is
  provided as-is. It has not been independently reviewed by a human engineer.
  Read it before you run it; it happily walks your whole disk tree.
- **The methodology was found by experiment.** The counter-intuitive parts
  (single-linkage clustering getting *worse* as you lower the threshold;
  average-linkage splitting as the fix; nearest-neighbor matching instead of
  centroid matching) were all discovered by running the pipeline and looking
  at the results, not from a textbook.
- **The results are verified by a human.** Cluster quality was judged by a
  person looking at contact sheets of sample faces, not by a metric. Anything
  the human rejected was reverted or excluded.

Use at your own discretion. Face recognition on family photos is a powerful
and privacy-sensitive tool — see the privacy section in the README.
