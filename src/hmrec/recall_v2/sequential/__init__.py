"""R12, the sequential channel (v2-s2-m2; docs/proposal.md §5.5).

Ported from the reference repository (hm_recsys_v2, commit 1de8da3,
src/hmrec/recall/sequential/): next-item retrieval from a customer's distinct earlier
purchases, oldest first, with a SASRec or GRU4Rec encoder over R6's item vectors.
"""
