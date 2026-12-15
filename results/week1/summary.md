# Week 1 attention results

Synthetic FP32 inputs with causal attention.
Repeated configurations retain their latest result.

SKIP: no future token exists when T=1.
NOT_RUN: historical result requiring a rerun.

| batch | heads | tokens | head_dim | seed | max_abs_error | uniform_attention_ok | future_invariance_ok | passed |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| 1 | 2 | 4 | 8 | 42 | 1.192e-07 | True | True | True |
| 1 | 2 | 8 | 8 | 42 | 1.192e-07 | True | True | True |
| 1 | 2 | 16 | 8 | 42 | 4.768e-07 | True | True | True |
| 1 | 2 | 32 | 8 | 42 | 2.384e-07 | True | True | True |
| 1 | 2 | 64 | 8 | 42 | 2.384e-07 | True | True | True |
| 1 | 2 | 128 | 8 | 42 | 5.066e-07 | True | True | True |
