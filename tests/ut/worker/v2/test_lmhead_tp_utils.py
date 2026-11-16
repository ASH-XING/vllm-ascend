# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""CPU regression tests for draft LM-head TP alignment and sampling."""

from types import SimpleNamespace
from unittest.mock import MagicMock

import pytest
import torch
from vllm.v1.worker.gpu.spec_decode.dflash.speculator import DFlashSpeculator as UpstreamDFlashSpeculator
from vllm.v1.worker.gpu.spec_decode.dspark.speculator import DSparkSpeculator as UpstreamDSparkSpeculator
from vllm.v1.worker.gpu.spec_decode.target_dependent_ar.speculator import (
    TargetDependentARSpeculator as UpstreamTargetDependentARSpeculator,
)

from vllm_ascend.worker.v2.spec_decode import lmhead_tp_utils
from vllm_ascend.worker.v2.spec_decode.dflash.speculator import AscendDFlashSpeculator
from vllm_ascend.worker.v2.spec_decode.dflash2.speculator import AscendDFlash2Speculator
from vllm_ascend.worker.v2.spec_decode.dspark.speculator import AscendDSparkSpeculator
from vllm_ascend.worker.v2.spec_decode.eagle.speculator import AscendEagleSpeculator
from vllm_ascend.worker.v2.spec_decode.gemma4.speculator import AscendGemma4Speculator
from vllm_ascend.worker.v2.spec_decode.lilicorr.speculator import AscendLiLiCorrSpeculator
from vllm_ascend.worker.v2.spec_decode.mtp.speculator import AscendMTPSpeculator
from vllm_ascend.worker.v2.spec_decode.multi_module_mtp.speculator import AscendMultiModuleMTPSpeculator
from vllm_ascend.worker.v2.spec_decode.standalone_ar.speculator import AscendStandaloneARSpeculator
from vllm_ascend.worker.v2.spec_decode.target_dependent_ar.speculator import AscendTargetDependentARSpeculator

MAX_REQS = 8
NUM_STEPS = 3
HIDDEN_SIZE = 4
VOCAB_SIZE = 5


def _speculator(cls=AscendMTPSpeculator):
    # Exercise production methods without loading weights or initializing NPUs.
    spec = cls.__new__(cls)
    spec.max_num_reqs = MAX_REQS
    spec.num_speculative_steps = NUM_STEPS
    spec.use_local_argmax_reduction = False
    spec.enable_adaptive_verification = False
    spec.use_fp64_gumbel = False
    spec.draft_watermarker = None
    spec.acceptance_estimator = None
    weight = torch.arange(HIDDEN_SIZE * VOCAB_SIZE, dtype=torch.float32).reshape(HIDDEN_SIZE, VOCAB_SIZE) / 10
    spec.model = SimpleNamespace(compute_logits=MagicMock(side_effect=lambda hidden: hidden @ weight))
    return spec, weight


@pytest.mark.parametrize(
    "speculator_cls,supported",
    [
        (AscendMTPSpeculator, True),
        (AscendEagleSpeculator, True),
        (AscendGemma4Speculator, True),
        (AscendDFlashSpeculator, True),
        (AscendDSparkSpeculator, True),
        # DFlash2's draft head call is collective-free and its candidate
        # top-k merge gathers over the lmhead-TP group on uniformly padded
        # draft-batch rows, so it is supported (head-level alignment).
        (AscendDFlash2Speculator, True),
        # LiLiCorr's draft collectives cannot be fed group-uniform rows yet.
        (AscendLiLiCorrSpeculator, False),
    ],
)
@pytest.mark.parametrize("draft_method", ["greedy", "probabilistic"])
def test_draft_sampling_support_scope(monkeypatch, speculator_cls, supported, draft_method):
    spec, _ = _speculator(speculator_cls)
    spec.speculative_config = SimpleNamespace(draft_sample_method=draft_method)
    monkeypatch.setattr(lmhead_tp_utils, "lmhead_tp_enable", lambda: True)
    if supported:
        spec._lmhead_tp_validate_draft_sampling()
    else:
        with pytest.raises(NotImplementedError, match=speculator_cls.__name__):
            spec._lmhead_tp_validate_draft_sampling()


@pytest.mark.parametrize("speculator_cls", [AscendStandaloneARSpeculator, AscendMultiModuleMTPSpeculator])
def test_unrelated_speculators_do_not_inherit_sampling_hook(speculator_cls):
    assert not issubclass(speculator_cls, lmhead_tp_utils.LmheadTPDraftSamplingMixin)


# ---------------------------------------------------------------------------
# Per-step draft LM-head capacity publish.
#
# The DP-synced rows ride the target's query basis, while draft heads sample
# a different row basis per request. The publish must convert between the
# bases, never copy the synced max blindly: the 8-die A/B logged MTP
# cap=2048 on prefill-chunk steps (token basis fed to a request-basis head)
# and DFlash overshooting every head call by 8/7 (query basis vs sampling
# basis).


def _publish_spec(cls):
    # A speculator shell with a plain lm_head, for mixin publish tests.
    spec = cls.__new__(cls)
    spec.max_num_reqs = MAX_REQS
    spec.num_speculative_steps = NUM_STEPS
    spec._lmhead_tp_uniform_num_reqs = None
    spec.model = SimpleNamespace(lm_head=SimpleNamespace())
    return spec


def _mtp_publish_spec(stash):
    # An MTP shell with one shared-head layer, for request-basis publish
    # tests.
    head = SimpleNamespace()
    spec = AscendMTPSpeculator.__new__(AscendMTPSpeculator)
    spec.max_num_reqs = MAX_REQS
    spec.num_speculative_steps = NUM_STEPS
    spec._lmhead_tp_uniform_num_reqs = stash
    spec.model = SimpleNamespace(
        model=SimpleNamespace(
            num_mtp_layers=1,
            layers={"0": SimpleNamespace(shared_head=SimpleNamespace(head=head))},
        )
    )
    return spec, head


def _stub_mtp_upstream(monkeypatch):
    monkeypatch.setattr("vllm_ascend.worker.v2.spec_decode.mtp.speculator.lmhead_tp_enable", lambda: True)
    monkeypatch.setattr(UpstreamTargetDependentARSpeculator, "_run_model", lambda self, *a, **k: None)


def test_publish_converts_query_basis_to_sampling_rows(monkeypatch):
    # The draft head samples num_speculative_steps rows per request while
    # the synced rows ride the (k+1)-query basis: 40 synced rows on 5
    # requests must publish 5*7=35, not 40.
    spec = _publish_spec(AscendDFlashSpeculator)
    spec.num_speculative_steps = 7
    spec.num_query_per_req = 8
    monkeypatch.setattr(lmhead_tp_utils, "lmhead_tp_enable", lambda: True)
    spec._lmhead_tp_publish_draft_capacity(torch.tensor([40], dtype=torch.int32), tokens_per_req=8, rows_per_req=7)
    assert spec.model.lm_head._lmhead_tp_dynamic_capacity == 35


def test_publish_without_rows_per_req_keeps_synced_rows(monkeypatch):
    # rows_per_req defaults to tokens_per_req: heads that consume the synced
    # rows as-is keep the raw synced max (upstream DSpark builds
    # num_query_per_req == num_speculative_steps, where the conversion is
    # the identity).
    spec = _publish_spec(AscendDFlashSpeculator)
    monkeypatch.setattr(lmhead_tp_utils, "lmhead_tp_enable", lambda: True)
    spec._lmhead_tp_publish_draft_capacity(torch.tensor([40], dtype=torch.int32), tokens_per_req=8)
    assert spec.model.lm_head._lmhead_tp_dynamic_capacity == 40


def test_publish_rejects_synced_rows_not_whole_requests(monkeypatch):
    spec = _publish_spec(AscendDFlashSpeculator)
    monkeypatch.setattr(lmhead_tp_utils, "lmhead_tp_enable", lambda: True)
    with pytest.raises(ValueError, match="not divisible by tokens_per_req"):
        spec._lmhead_tp_publish_draft_capacity(torch.tensor([41], dtype=torch.int32), tokens_per_req=8, rows_per_req=7)


def test_dflash_run_model_publishes_converted_capacity(monkeypatch):
    # _run_model must hand the mixin the head's sampling basis: the DFlash
    # head consumes num_reqs * num_speculative_steps rows per rank, so a
    # raw-sync publish overshoots by num_query_per_req/num_speculative_steps
    # (the A/B run logged a constant 8:7 (cap,rows) mismatch on every call).
    spec = _publish_spec(AscendDFlashSpeculator)
    spec.num_speculative_steps = 7
    spec.num_query_per_req = 8
    monkeypatch.setattr(lmhead_tp_utils, "lmhead_tp_enable", lambda: True)
    monkeypatch.setattr(UpstreamDFlashSpeculator, "_run_model", lambda self, *a, **k: None)
    spec._run_model(40, None, None, torch.tensor([40], dtype=torch.int32))
    assert spec.model.lm_head._lmhead_tp_dynamic_capacity == 35


def test_dspark_run_model_publishes_converted_capacity(monkeypatch):
    # DSpark publishes through the shared mixin path with the same basis
    # conversion its private copy implemented.
    spec = _publish_spec(AscendDSparkSpeculator)
    spec.num_speculative_steps = 7
    spec.num_query_per_req = 8
    monkeypatch.setattr(lmhead_tp_utils, "lmhead_tp_enable", lambda: True)
    monkeypatch.setattr(UpstreamDSparkSpeculator, "_run_model", lambda self, *a, **k: None)
    spec._run_model(56, None, None, torch.tensor([28, 40], dtype=torch.int32))
    assert spec.model.lm_head._lmhead_tp_dynamic_capacity == 35


def test_mtp_prefill_chunk_publishes_request_basis(monkeypatch):
    # P0-5: the MTP draft-prefill sync rides the target's prefill-chunk
    # token basis (up to max_num_scheduled_tokens, e.g. 2048) while each
    # MTP layer samples one row per request. The publish must use the
    # stashed DP-agreed request count, not the raw synced max (the A/B run
    # published cap=2048 and real batches tripped the head guard).
    spec, head = _mtp_publish_spec(stash=5)
    _stub_mtp_upstream(monkeypatch)
    spec._run_model(2048, None, None, torch.full((4,), 2048, dtype=torch.int32))
    assert head._lmhead_tp_dynamic_capacity == 5


def test_mtp_decode_substeps_stay_request_scaled(monkeypatch):
    # Decode sub-steps already sync one row per request; the request basis
    # must survive unchanged (a //num_speculative_steps "fix" would
    # publish 5//3=1 and trip the head guard on every decode step).
    spec, head = _mtp_publish_spec(stash=5)
    _stub_mtp_upstream(monkeypatch)
    spec._run_model(5, None, None, torch.full((4,), 5, dtype=torch.int32))
    assert head._lmhead_tp_dynamic_capacity == 5


def test_mtp_publish_without_stash_clamps_to_max_reqs(monkeypatch):
    # Capture clears the stash; the no-stash fallback must clamp the synced
    # rows to the static bound so a graph can never bake a
    # prefill-chunk-scale head shape (the phase-2 FULL-graph regression
    # suspect).
    spec, head = _mtp_publish_spec(stash=None)
    _stub_mtp_upstream(monkeypatch)
    spec._run_model(2048, None, None, torch.full((4,), 2048, dtype=torch.int32))
    assert head._lmhead_tp_dynamic_capacity == MAX_REQS


def test_mtp_publish_ignores_stale_stash(monkeypatch):
    # A stash exceeding the round's synced rows is stale (a valid request
    # count can never exceed it); the clamp path must ignore it.
    spec, head = _mtp_publish_spec(stash=MAX_REQS + 1)
    _stub_mtp_upstream(monkeypatch)
    spec._run_model(5, None, None, torch.full((4,), 5, dtype=torch.int32))
    assert head._lmhead_tp_dynamic_capacity == 5


def test_mtp_static_capacity_uses_mtp_layer_basis(monkeypatch):
    # P0-1: the static inject must ride the num_mtp_layers basis (one head
    # row per request per layer), not the autoregressive (k+1) basis — the
    # MAX_REQS-req NUM_STEPS-step 1-layer static was (NUM_STEPS+1)x loose.
    target_head = SimpleNamespace()
    target_model = SimpleNamespace(modules=lambda: [target_head])
    layer = SimpleNamespace(shared_head=SimpleNamespace(head=target_head))
    draft_model = SimpleNamespace(
        lm_head=target_head,
        model=SimpleNamespace(num_mtp_layers=1, layers={"0": layer}),
    )
    spec = AscendMTPSpeculator.__new__(AscendMTPSpeculator)
    spec.max_num_reqs = MAX_REQS
    spec.num_speculative_steps = NUM_STEPS
    monkeypatch.setattr("vllm_ascend.worker.v2.spec_decode.mtp.speculator.lmhead_tp_enable", lambda: True)
    monkeypatch.setattr(
        AscendTargetDependentARSpeculator,
        "load_draft_model",
        lambda self, target_model, target_attn_layer_names: draft_model,
    )
    spec.load_draft_model(target_model, set())
    decoupled = draft_model.model.layers["0"].shared_head.head
    assert decoupled is not target_head
    assert decoupled.lmhead_tp_capacity == MAX_REQS
