The naive baseline was totally overfitting to just one sentence, which made it super vulnerable to the "raspy audio" artifact trap mentioned in the docs. 

To fix this, I set up a custom PyTorch script to run a two-phase hill-climbing search across the top 5 stock voices. I made two main tweaks to the fitness function:
1. Evaluated against 5 different sentences to force generalization.
2. Added a hard clipping penalty (`similarity - 0.5 * clip_ratio`) so the script would automatically reject distorted audio.

The search actually peaked at a mathematical score of 0.6506. However, when I did the ear test on the final wav files, Iteration 28 (0.6472) sounded way more natural and human. I decided to eat the tiny drop in raw cosine similarity to guarantee it passes the intelligibility gate. 

Final locked blend: 39% zm_yunxia, 41% if_sara, 20% hf_beta.
