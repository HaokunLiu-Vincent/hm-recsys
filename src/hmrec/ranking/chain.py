"""R12's chain continued over F4, V1, V2 and V3 (v2-s4-m0, item 1; torch side, on the T4).

docs/proposal.md §5.10. Stage 3 continued R12's kept chain over D4-F3 (states/s3m0-prerank,
chains/r12/): its model after the update on F3 predicts F4. From that model, R12's locked update
(configs/v2/recall.lock.yaml, not_candidates: r12_sequential) is run on F4, V1, V2 and V3 in
order with part C's code (hmrec.frozen_candidates.chains.continue_r12): the model after the
update on week w predicts the week after w, so each of V1-V4 has a model trained only on
purchases before its anchor. Each model is committed to stage 4's state (chains/r12/{week}/)
with its record, and each read of a week's purchases is recorded first
(label_access_chain_r12.csv). A job started again continues from the last committed week.

This module reads no label set.
"""

import torch

from hmrec.frozen_candidates.chains import ChainStart, continue_r12
from hmrec.frozen_candidates.context import FrozenRun
from hmrec.frozen_candidates.steps import model_name, week_model
from hmrec.gpu_compute.device import torch_device
from hmrec.locks import check_file_sha256
from hmrec.logging_utils import get_logger
from hmrec.preranking.context import R12_CHAIN, r12_chain
from hmrec.r6_search.records import output_is_done, output_record
from hmrec.ranking.context import RankingRun, chain_view

LOGGER = get_logger("ranking.chain")


def chain_start(run: RankingRun, view: FrozenRun) -> ChainStart:
    """Where the chain resumes: its last model in stage 4's state, or stage 3's F4 model.

    Raises:
        ValueError: If the committed weeks are not a prefix of the update weeks, or a model's
            file differs from its record (stage 3's model must predict the start week).
    """
    weeks = view.settings.update_weeks(view.manifest)
    if weeks != run.settings.chain.update_weeks:
        raise ValueError(f"the chain updates on {weeks}, the settings say "
                         f"{run.settings.chain.update_weeks}")  # fmt: skip
    done = [week for week in weeks if output_is_done(view.paths.chain_model_dir(R12_CHAIN, week))]
    if done != list(weeks[: len(done)]):
        raise ValueError(f"r12: the committed weeks {done} are not a prefix of {weeks}")
    if done:
        folder = view.paths.chain_model_dir(R12_CHAIN, done[-1])
        sha256 = str(output_record(folder)["files"][model_name(done[-1])])
        check_file_sha256(folder / model_name(done[-1]), sha256)
        return ChainStart(folder / model_name(done[-1]), sha256, weeks[len(done) :], False)
    start_view = chain_view(run, run.prerank_paths)
    file, sha256 = week_model(start_view, R12_CHAIN, run.settings.chain.start_predicts)
    LOGGER.info("r12: starting from stage 3's model %s (sha256 %s)", file, sha256)
    return ChainStart(file, sha256, weeks, False)


def continue_chain(run: RankingRun) -> None:
    """R12's chain over F4, V1, V2 and V3 on the job's device (see the module docstring)."""
    view = chain_view(run, run.paths)
    torch_device(run.runtime)
    torch.set_num_threads(run.base.num_threads)
    continue_r12(view, r12_chain(run.lock), chain_start(run, view))
