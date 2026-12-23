"""A release that serves the LightGBM arm alone, end to end (v2-s6-m3; docs/mlops_v2.md §10).

No tick of m1 or m2 took this path, and on paper it stopped in three places. Here o8-publish's own
code publishes one (hmrec.tick_v2.publish.publish, nothing replaced): every check, the manifest, the
serving form, the pointer and the alert line; then the service's own loader reads it.

A made-up T4 tick of the served state s6m2-pipeline, whose customer list is cut to five customers:

    shards         S01 (customers 0, 1, 2), S02 (customers 3, 4); query_id = 170,000,000 + customer
    candidates     customer c has the articles c, c + 1, c + 2 (mod 6) with the scores 3, 2, 1
    served Top-2   by hand: c, c + 1 (mod 6)
    fallback       R1's list of a customer without an age (customer 4): the articles 5, 3

Every folder is written by commit_folder with the fields the steps record, and the LightGBM order,
the query lists, the shards' table, the trace and the checkpoints' copies by the steps' own writers.
"""

import json
from collections.abc import Callable
from dataclasses import dataclass
from io import BytesIO
from pathlib import Path
from types import SimpleNamespace
from typing import Any, cast

import polars as pl
import pytest
import yaml
from tick_v2_example import (
    IDENTITY,
    PIPELINE,
    PREPROCESS,
    PROJECT,
    SETTINGS,
    T4,
    bucket_root,
    checkpoint_bytes,
    commit,
    finish_unit,
    pipeline_state,
    state_paths,
    top_frame,
    write_processed,
    write_queries,
    write_shards_table,
)

from hmrec.csv_records import read_rows
from hmrec.paths import RecallDiagnosisPaths
from hmrec.r6_search.records import output_record
from hmrec.ranking.trace import SOURCES, carried, record_sha256, source_folders, table_sources
from hmrec.serving_release import load_current
from hmrec.tick_v2.close import order_rows
from hmrec.tick_v2.guard import TickPlan, decide
from hmrec.tick_v2.publish import PublishInputs, publish, read_pointer
from hmrec.tick_v2.release import CHECK_COLUMNS
from hmrec.tick_v2.settings import TickSettings, file_sha256, parse_tick_settings
from hmrec.tick_v2.steps_plain import decide as decide_order
from hmrec.tick_v2.steps_plain import lgb_alone_order
from hmrec.tick_v2.steps_torch import copy_bootstrap_checkpoint
from hmrec.tick_v2.view import TickView, TickWeek, chain_plans

BASE, TOP_K = 170_000_000, 2
SHARDS = {"S01": (0, 1, 2), "S02": (3, 4)}
WINDOW = ("V4", "T1", "T2", "T3")
AGES = {0: "A", 1: "A", 2: "A", 3: "A", 4: PREPROCESS.unknown_age_bucket}
CUSTOMERS = {customer: (f"customer-{customer}", age) for customer, age in AGES.items()}
SERVED = {customer: (customer % 6, (customer + 1) % 6) for customer in CUSTOMERS}
PART = "part-00000.parquet"
UNITS = ("c1-ingest", "c2-evaluate", "c3-samples", "c4-chain-r6", "c4-chain-r12", "o1-base",
         "o2-prerank", "o3-lgb", "o5-shard-s01", "o5-shard-s02", "o6-dcn-s01")  # fmt: skip


def small_settings() -> TickSettings:
    """configs/v2/tick.yaml with the pipeline's customer list cut to 5 customers in 2 shards."""
    raw = dict(SETTINGS.raw)
    full = dict(raw["modes"]["full-customer"])
    every = {**full["customer_lists"]["all"], "customers": 5, "shards": {"count": 2, "size": 3}}
    full["customer_lists"] = {**full["customer_lists"], "all": every}
    raw["modes"] = {**raw["modes"], "full-customer": full}
    return parse_tick_settings(raw)


def scores_frame(shard: str) -> pl.DataFrame:
    """The LightGBM scores of a shard's candidates (see the module docstring)."""
    rows = [(BASE + customer, (customer + step) % 6, 3.0 - step)
            for customer in SHARDS[shard] for step in range(3)]  # fmt: skip
    return pl.DataFrame({
        "query_id": pl.Series([row[0] for row in rows], dtype=pl.Int32),
        "article_idx": pl.Series([row[1] for row in rows], dtype=pl.Int32),
        "score": pl.Series([row[2] for row in rows], dtype=pl.Float32),
    })  # fmt: skip


def any_part(text: str) -> dict[str, bytes]:
    """A part whose content no check of a release reads."""
    return {PART: text.encode()}


@dataclass(frozen=True)
class Tick:
    """The made-up tick: its settings, guard's plan, its view, its work state and its bootstrap."""

    settings: TickSettings
    plan: TickPlan
    view: TickView
    work: RecallDiagnosisPaths
    boot: RecallDiagnosisPaths
    tmp_path: Path

    def publish(self, served: str) -> dict[str, Any]:
        """o8-publish with every part of it real."""
        state = pipeline_state(self.tmp_path, PIPELINE)
        inputs = PublishInputs(self.settings, PIPELINE, state, self.plan, IDENTITY, served,
                               bucket_root(self.tmp_path), PROJECT.project_root)  # fmt: skip
        return publish(inputs, self.view, {"flags": 0, "alerts": 0})


def write_models(tick: Tick, r12_names: str) -> None:
    """The bootstrap's checkpoints and samples, their copies, R5's fit, the pre-ranker and S2-f1.

    r12_names: The week R12's checkpoint names itself. Only "T3" is right; the copy refuses another,
    so such a file is put in place by hand, with the same record.
    """
    work, boot, window = tick.work, tick.boot, list(WINDOW)
    for chain, named in (("r6", "T3"), ("r12", r12_names)):
        files = {"T3.pt": checkpoint_bytes(chain, named)}
        commit(boot.chain_model_dir(chain, "T3"), files, {"predicts": "T4"})
        if named == "T3":
            copy_bootstrap_checkpoint(tick.view, chain)
        else:
            commit(work.chain_model_dir(chain, "T3"), files, {"predicts": "T4"})
    for week in WINDOW:
        commit(boot.prerank_output_dir(week, "samples"), any_part(week), {"fold": week})
        commit(boot.ranking_output_dir(week, "samples"), any_part(week), {"fold": week})
    commit(work.search_week_dir("T4") / "r5_factors", {"item_vectors.npy": b"fit"}, {"fold": "T4"})
    commit(work.prerank_search_dir("m0-models", "T4"), {"model.txt": b"pre"},
           {"training_weeks": window})  # fmt: skip
    commit(work.final_test_dir("lgb_model", "T4"), {"model.txt": b"trees"}, {"window": window})


def write_shard(tick: Tick, shard: str) -> None:
    """What o1-base and o5-shard commit of one shard, down to its LightGBM order."""
    work = tick.work
    write_queries(work, shard, SHARDS[shard], BASE)
    folders = source_folders(work, work, shard)
    for chain in ("r6", "r12"):
        model = {"model_sha256": file_sha256(work.chain_model_dir(chain, "T3") / "T3.pt")}
        commit(folders[chain], {"user_vectors.npy": f"{shard} {chain}".encode()}, model)
    fit = record_sha256(work.search_week_dir("T4") / "r5_factors")
    commit(folders["r5"], {"user_vectors.npy": shard.encode()},
           {"fold": shard, "fit_record_sha256": fit})  # fmt: skip
    commit(folders["r4"], {"neighbors.parquet": shard.encode()}, {"fold": shard})
    popular = {customer: (5, 3, 1) if customer == 4 else (0, 1, 2) for customer in SHARDS[shard]}
    commit(work.search_week_dir(shard) / "r1_popularity", {PART: top_frame(popular, BASE)},
           {"fold": shard})  # fmt: skip
    table = work.prerank_output_dir(shard, "table")
    commit(table, any_part(f"{shard} table"), {SOURCES: table_sources(folders)})
    commit(work.ranking_output_dir(shard, "wide"), any_part(f"{shard} wide"), carried(table))
    prerank = file_sha256(work.prerank_search_dir("m0-models", "T4") / "model.txt")
    commit(work.prerank_search_dir("m0-panels", shard), any_part(shard), {"model_sha256": prerank})
    trees = file_sha256(work.final_test_dir("lgb_model", "T4") / "model.txt")
    commit(work.final_test_dir("lgb_scores", shard), {PART: scores_frame(shard)},
           {"model_sha256": trees})  # fmt: skip
    lgb_alone_order(tick.view, shard)


def write_dcnv2(tick: Tick, shards: tuple[str, ...]) -> None:
    """C, and what o6-dcn commits of the given shards (its order is the LightGBM one here)."""
    work = tick.work
    model = commit(work.final_test_dir("dcn_model", "T4"), {"model.pt": b"c"},
                   {"window": list(WINDOW)})  # fmt: skip
    for shard in shards:
        commit(work.final_test_dir("dcn_scores", shard), {PART: scores_frame(shard)},
               {"model_sha256": file_sha256(model / "model.pt")})  # fmt: skip
        lists = {customer: SERVED[customer] for customer in SHARDS[shard]}
        commit(work.final_test_dir("top12-blend", shard), {PART: top_frame(lists, BASE)}, {})


def made_tick(tmp_path: Path, with_dcnv2: tuple[str, ...], r12_names: str = "T3") -> Tick:
    """The tick up to o7-decide; o6-dcn committed its outputs for the shards `with_dcnv2` only.

    r12_names: The week R12's checkpoint names itself (write_models).
    """
    settings, state = small_settings(), pipeline_state(tmp_path, PIPELINE)
    plan = decide(settings, PIPELINE, state, IDENTITY)
    work, boot = state_paths(tmp_path, plan.work_state), state_paths(tmp_path, f"{PIPELINE}-boot")
    week = TickWeek("T4", T4, "v2-s6-m2", plan.work_state, f"states/{PIPELINE}-boot", "",
                    dict.fromkeys(WINDOW, "boot"))  # fmt: skip
    lock = yaml.safe_load((PROJECT.project_root / "configs/v2/rank.lock.yaml").read_text("utf-8"))
    view = SimpleNamespace(
        tick=week, paths=work, run_id="test-run", lock=lock,
        settings=SimpleNamespace(windows={"T4": WINDOW}, chains=chain_plans(week, WINDOW),
                                 top_k=TOP_K),
        m0=SimpleNamespace(stage3=SimpleNamespace(preprocess=PREPROCESS)),
        state=lambda name: {"boot": boot}[name], week_state=lambda name: boot,
    )  # fmt: skip
    tick = Tick(settings, plan, cast(TickView, view), work, boot, tmp_path)
    write_processed(work, CUSTOMERS)
    write_queries(work, "T4", list(CUSTOMERS), BASE)
    write_shards_table(work, SHARDS, BASE)
    write_models(tick, r12_names)
    for shard in SHARDS:
        write_shard(tick, shard)
    if with_dcnv2:
        write_dcnv2(tick, with_dcnv2)
    for unit in UNITS:
        finish_unit(state, plan, unit)
    return tick


def alert_lines(capsys: pytest.CaptureFixture[str]) -> list[dict[str, Any]]:
    """The alert lines the process wrote."""
    lines = [line for line in capsys.readouterr().out.splitlines() if "hmrec_alert" in line]
    return [json.loads(line) for line in lines]


@pytest.mark.parametrize("with_dcnv2", [(), ("S01",)], ids=["no model", "one shard failed"])
def test_the_lightgbm_arm_alone_is_published_and_served(
    with_dcnv2: tuple[str, ...], tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    tick = made_tick(tmp_path, with_dcnv2)
    assert decide_order(tick.view, tuple(SHARDS)) == "lightgbm"
    outcome = tick.publish("lightgbm")
    assert outcome["published"] and outcome["state"] == "degraded", outcome
    (line,) = alert_lines(capsys)
    assert (line["hmrec_alert"], line["release"]) == ("release_degraded", "2020-09-16-a1")
    # The service's loader takes it, as it takes a published one, and answers with S2-f1's lists.
    state = pipeline_state(tmp_path, PIPELINE)
    loaded = load_current(state.root)
    assert (loaded.info.state, loaded.info.ranker) == ("degraded", "lightgbm")
    trees = file_sha256(tick.work.final_test_dir("lgb_model", "T4") / "model.txt")
    assert loaded.serving.record.description.ranker_sha256 == trees
    for customer, articles in SERVED.items():
        served, source = loaded.serving.recommend(f"customer-{customer}")
        assert served == tuple(f"{100 + article:010d}" for article in articles)
        assert source == "ranker"
    assert loaded.serving.recommend("nobody")[0] == ("0000000105", "0000000103")
    manifest = json.loads(state.manifest_file("2020-09-16-a1").read_text("utf-8"))
    assert set(manifest["models"]) == {"prerank", "lightgbm"}
    assert all("dcn" not in entry["key"] for entry in manifest["files"])


def test_the_same_tick_with_every_dcnv2_output_publishes_the_blend(tmp_path: Path) -> None:
    tick = made_tick(tmp_path, tuple(SHARDS))
    assert decide_order(tick.view, tuple(SHARDS)) == "blend"
    outcome = tick.publish("blend")
    assert outcome["published"] and outcome["state"] == "published", outcome
    loaded = load_current(pipeline_state(tmp_path, PIPELINE).root)
    assert (loaded.info.state, loaded.info.ranker) == ("published", "blend")


def commit_again(folder: Path, change: Callable[[dict[str, Any], dict[str, bytes]], None]) -> None:
    """Commit a folder again with a changed record or file (a made-up wrong output)."""
    record = output_record(folder)
    fields = {key: value for key, value in record.items() if key != "files"}
    files = {path.name: path.read_bytes() for path in folder.iterdir()}
    change(fields, files)
    for path in folder.iterdir():
        path.unlink()
    folder.rmdir()
    RecallDiagnosisPaths.r6_record_file(folder).unlink()
    commit(folder, files, fields)


def one_article_too_few(fields: dict[str, Any], files: dict[str, bytes]) -> None:
    """Customer 3's second served article is its first again (drill 3's doctored Top-12)."""
    top = pl.read_parquet(BytesIO(files[PART]))
    second = (pl.col("query_id") == BASE + 3) & (pl.col("rank") == 2)
    article = pl.when(second).then(SERVED[3][0]).otherwise(pl.col("article_idx"))
    doctored = BytesIO()
    top.with_columns(article.cast(pl.Int32).alias("article_idx")).write_parquet(doctored)
    files[PART] = doctored.getvalue()


def of_another_week(fields: dict[str, Any], files: dict[str, bytes]) -> None:
    """The panel was cut by another week's pre-ranker (drill 4)."""
    fields["model_sha256"] = "d" * 64


def of_another_checkpoint(fields: dict[str, Any], files: dict[str, bytes]) -> None:
    """seq_dot came from another checkpoint of R12 (drill 9, first form)."""
    fields[SOURCES]["r12"]["model_sha256"] = "f" * 64


@pytest.mark.parametrize(
    ("folder_of", "change", "failed"),
    [
        (lambda work: work.final_test_dir("top12-lightgbm-alone", "S02"), one_article_too_few,
         ["rows"]),
        (lambda work: work.prerank_search_dir("m0-panels", "S02"), of_another_week, ["models"]),
        # The wide table names the table it was made from, so the changed table breaks both.
        (lambda work: work.prerank_output_dir("S02", "table"), of_another_checkpoint, ["trace"]),
    ],
)  # fmt: skip
def test_a_wrong_output_refuses_the_release(
    folder_of: Callable[[RecallDiagnosisPaths], Path],
    change: Callable[[dict[str, Any], dict[str, bytes]], None],
    failed: list[str],
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
) -> None:
    tick = made_tick(tmp_path, ())
    commit_again(folder_of(tick.work), change)
    outcome = tick.publish("lightgbm")
    assert not outcome["published"] and outcome["failed"] == failed
    (line,) = alert_lines(capsys)
    assert line["hmrec_alert"] == "publish_refused"
    # Nothing was published: no pointer, no manifest, no serving form. The attempt is closed, so
    # the next run opens attempt 2 from nothing.
    state = pipeline_state(tmp_path, PIPELINE)
    assert read_pointer(state) is None and not state.release_dir("2020-09-16-a1").exists()
    assert (state.attempt_dir(T4, 1) / "refused.json").exists()
    assert decide(tick.settings, PIPELINE, state, IDENTITY).attempt == 2


def test_a_checkpoint_that_names_another_week_refuses_a_release_whose_records_agree(
    tmp_path: Path,
) -> None:
    # m4's drill 9b published such a release: an older checkpoint of R12 under the expected name,
    # and every record made from it. Every check of a record passes here too; the file says T2.
    tick = made_tick(tmp_path, (), r12_names="T2")
    outcome = tick.publish("lightgbm")
    assert not outcome["published"] and outcome["failed"] == ["chains"]
    state = pipeline_state(tmp_path, PIPELINE)
    rows = read_rows(state.results / "release_checks.csv", CHECK_COLUMNS)
    (row,) = [row for row in rows if row["check"] == "chains"]
    assert row["detail"].startswith(
        "r6's file names T3, expected T3; r12's file names T2, expected T3; problems: "
        '["r12\'s checkpoint chains/r12/T3/T3.pt names the week T2, and the tick expects T3"]'
    )
    assert read_pointer(state) is None


def test_the_next_tick_evaluates_the_one_order_a_degraded_week_made(tmp_path: Path) -> None:
    # c3-samples moved the closed week's buyers into the closing tick's work state; customers 0 and
    # 1 bought. Customer 0 bought article 1, its second: AP@12 = 1/2. Customer 1 bought article 1,
    # its first: 1. MAP@12 = 0.75.
    closing = state_paths(tmp_path, "s6m2-pipeline-20200923-a1")
    bought = {0: SERVED[0], 1: SERVED[1]}
    commit(closing.final_test_dir("top12-lightgbm-alone", "T4"), {PART: top_frame(bought, 0)}, {})
    pairs = pl.DataFrame({"query_id": [0, 1], "article_idx": [1, 1]})
    answers = SimpleNamespace(
        pairs=pairs,
        user_slices=pl.DataFrame({"query_id": [0, 1], "user_slice": ["regular", "regular"]}),
        article_slices=pairs.with_columns(pl.lit("known").alias("article_slice")),
    )
    rows = order_rows("T4", closing, cast(Any, answers))
    assert {row["name"] for row in rows} == {"lightgbm"}
    (every,) = [row for row in rows if row["slice"] == "all"]
    assert float(every["value"]) == 0.75
