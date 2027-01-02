# Experiment number claims

Several Claude sessions work in this repo at once. Before creating `experiments/NNN-*.sh`, check this file, `ls experiments runs` and `git log`, then add your line here in the same commit as the setup.

| NNN | owner (session) | what | machine | status |
|---|---|---|---|---|
| 035 | MoE / table session | fine-grained MoE granularity | Mac mini | done |
| 036 | lever session (CPLM) | AdamW d=384/d=576 curves + recipe seeds on the 8-shard set | MacBook Pro | running |
| 037 | lever session (CPLM) | 4-gram over-encoding | MacBook Pro (moved: Mac mini out of memory) | running |
| 038 | lever session (CPLM) | CPLM copy-paste head | MacBook Pro | running |
| 039 | lever session (CPLM) | reserved: n-gram rows into attention values | | reserved |
| 040 | README / headline session | d=256 recipe seeds, d=384 recipe at 100M tokens, 8-shard set | MacBook Pro | done |
| 041 | MoE / table session | table training: per-row bias correction, tables in the tst phase | | claimed |
| 042 | README / headline session | d=256 AdamW extension | Mac mini | done |
| 043 | README / headline session | AdamW d=768 envelope (LR check at 100M, then 200M/400M) | MacBook Pro | running |
| 044 | MoE / table session | the full recipe with fine-grained MoE (G=4/16, Muon LR 0.01/0.02) vs the recipe, d=384, 50M tokens | Mac mini | done |
| 045 | MoE / table session | MoE with and without the oe tables (recipe minus --oe, G=4/16), d=384, 50M tokens | Mac mini | running |
| 046 | MoE / table session | MoE (G=4) inside the recipe at d=256 and d=576: size trend of MoE's effect | MacBook Pro | running |

Next free: 047.

Shared-resource rules: no wall-clock numbers from a machine running more than one job. MacBook Pro (`ssh mbp`): start a job only with ≥40% memory free. Data: use `finewebedu-bpe8k-big` (8 shards) for anything ≥100M tokens; the 2-shard set costs the tables ~0.04 nats to repetition at d=576.
