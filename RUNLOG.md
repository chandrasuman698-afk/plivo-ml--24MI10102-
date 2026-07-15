Ran a custom hill-climbing search optimizing weights across 5 voices. 
Stopped the search and manually selected Iteration 28 to avoid audio degradation.

(env) chandra@chandra-INVALID:~/speedrun/starter$ python mega_blend.py
Initializing Multi-Voice Hill-Climbing Search...

-- warm start: 20 random blends --
WARNING: Defaulting repo_id to hexgrad/Kokoro-82M. Pass repo_id='hexgrad/Kokoro-82M' to suppress this warning.
/home/chandra/speedrun/env/lib/python3.12/site-packages/torch/nn/modules/rnn.py:1011: UserWarning: dropout option adds dropout after all but last recurrent layer, so non-zero dropout expects num_layers greater than 1, but got dropout=0.2 and num_layers=1
  super().__init__("LSTM", *args, **kwargs)
/home/chandra/speedrun/env/lib/python3.12/site-packages/torch/nn/utils/weight_norm.py:144: FutureWarning: `torch.nn.utils.weight_norm` is deprecated in favor of `torch.nn.utils.parametrizations.weight_norm`.
  WeightNorm.apply(module, name, dim)
WARNING: Defaulting repo_id to hexgrad/Kokoro-82M. Pass repo_id='hexgrad/Kokoro-82M' to suppress this warning.
  iter  12  new best 0.6161

-- hill-climbing: up to 80 iters --

--- NEW HIGH SCORE: 0.6197 ---
Iter   1 | Recipe: af_nova: 0.20, zm_yunxia: 0.43, if_sara: 0.26, hf_beta: 0.11, af_heart: 0.00

--- NEW HIGH SCORE: 0.6220 ---
Iter   2 | Recipe: af_nova: 0.16, zm_yunxia: 0.41, if_sara: 0.28, hf_beta: 0.13, af_heart: 0.02

--- NEW HIGH SCORE: 0.6393 ---
Iter   7 | Recipe: af_nova: 0.02, zm_yunxia: 0.43, if_sara: 0.33, hf_beta: 0.13, af_heart: 0.10

--- NEW HIGH SCORE: 0.6454 ---
Iter  11 | Recipe: af_nova: 0.00, zm_yunxia: 0.38, if_sara: 0.35, hf_beta: 0.23, af_heart: 0.04

--- NEW HIGH SCORE: 0.6472 ---
Iter  28 | Recipe: af_nova: 0.00, zm_yunxia: 0.39, if_sara: 0.41, hf_beta: 0.20, af_heart: 0.00
Improvement #5 — listen to listen_current_champ.wav, then press Enter to continue...

--- NEW HIGH SCORE: 0.6506 ---
Iter  30 | Recipe: af_nova: 0.00, zm_yunxia: 0.43, if_sara: 0.40, hf_beta: 0.17, af_heart: 0.00

Search complete. Best score: 0.6506

