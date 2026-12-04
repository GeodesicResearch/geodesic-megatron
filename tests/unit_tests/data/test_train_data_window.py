# Copyright (c) 2025, NVIDIA CORPORATION.  All rights reserved.
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

"""Where a run reads its training data from, and how large that dataset is.

A resumed run normally continues inside the dataset it was reading: the dataset holds every sample of
the run and the sampler starts at ``consumed_train_samples``. With ``checkpoint.reset_data_position``
the resumed run reads a fresh dataset from its first sample, sized to the iterations it still has to
run, which is how one run of a chain reads exactly one pass over its own data blend. With
``checkpoint.data_origin_step`` the window starts at that step, so the jobs of one pass share it.
"""

import pytest

from megatron.bridge.data.loaders import (
    _build_mimo_train_valid_test_data_loaders,
    build_train_valid_test_datasets,
    get_train_data_window,
)
from megatron.bridge.data.samplers import MegatronPretrainingSampler
from megatron.bridge.training.state import TrainState
from tests.unit_tests.training.test_config import (
    create_test_checkpoint_config,
    create_test_config_container,
    create_test_gpt_config,
    create_test_training_config,
    restore_get_world_size_safe,
)


GBS = 256


@pytest.fixture
def make_config():
    """Build a real ConfigContainer; restore the world-size hook the helper patches afterwards."""
    restores = []

    def _make(*, reset_data_position, train_iters=None, train_samples=None, data_origin_step=None):
        train = create_test_training_config(
            global_batch_size=GBS, micro_batch_size=1, train_iters=train_iters, train_samples=train_samples
        )
        checkpoint = create_test_checkpoint_config(
            reset_data_position=reset_data_position, data_origin_step=data_origin_step
        )
        cfg, original, module = create_test_config_container(
            world_size_override=1,
            model_config=create_test_gpt_config(),
            train_config=train,
            checkpoint_config=checkpoint,
        )
        restores.append((original, module))
        return cfg

    yield _make
    for original, module in restores:
        restore_get_world_size_safe(original, module)


def _resumed(step: int, consumed: int) -> TrainState:
    state = TrainState()
    state.step = step
    state.consumed_train_samples = consumed
    return state


def test_reset_data_position_defaults_off():
    """The option is opt-in: a plain CheckpointConfig resumes where it stopped."""
    assert create_test_checkpoint_config().reset_data_position is False


def test_plain_resume_continues_inside_the_whole_run_dataset(make_config):
    cfg = make_config(reset_data_position=False, train_iters=2000)
    assert get_train_data_window(cfg, _resumed(step=1000, consumed=1000 * GBS)) == (2000 * GBS, 1000 * GBS)


def test_reset_resume_reads_a_fresh_dataset_of_the_remaining_iterations(make_config):
    cfg = make_config(reset_data_position=True, train_iters=2000)
    assert get_train_data_window(cfg, _resumed(step=1000, consumed=1000 * GBS)) == (1000 * GBS, 0)


def test_reset_without_a_resume_is_the_whole_run(make_config):
    """The first run of a chain loads weights only (step 0), so the flag changes nothing there."""
    cfg = make_config(reset_data_position=True, train_iters=715)
    assert get_train_data_window(cfg, _resumed(step=0, consumed=0)) == (715 * GBS, 0)


def test_reset_counts_the_remaining_samples_under_sample_based_training(make_config):
    cfg = make_config(reset_data_position=True, train_samples=10 * GBS)
    assert get_train_data_window(cfg, _resumed(step=4, consumed=4 * GBS)) == (6 * GBS, 0)


def test_reset_refuses_a_resume_with_nothing_left_to_read(make_config):
    """A run resumed at or past its end has no data to read; that is a configuration error, not 0 samples."""
    cfg = make_config(reset_data_position=True, train_iters=1000)
    with pytest.raises(ValueError, match="nothing left to train"):
        get_train_data_window(cfg, _resumed(step=1000, consumed=1000 * GBS))


ORIGIN, PASS_STEPS = 1000, 30
# The first steps of three jobs of one pass: a chain of links, each resuming from the save of the one before.
JOB_STARTS = (ORIGIN, ORIGIN + 11, ORIGIN + 23)


def _job_samples(window: int, first: int, steps: int) -> list[int]:
    """The samples that one job reads in ``steps`` steps: the real pretraining sampler over the window from ``first``,
    one global batch a step on one data-parallel rank."""
    sampler = MegatronPretrainingSampler(
        total_samples=window, consumed_samples=first, micro_batch_size=GBS, data_parallel_rank=0, data_parallel_size=1
    )
    batches = []
    for batch in sampler:
        if len(batches) == steps:
            break
        batches.append(batch)
    return [index for batch in batches for index in batch]


def test_data_origin_step_defaults_unset():
    assert create_test_checkpoint_config().data_origin_step is None


def test_data_origin_step_needs_the_reset():
    """A plain resume reads no window, so an origin without the reset would be ignored; the config refuses it."""
    with pytest.raises(ValueError, match="reset_data_position"):
        create_test_checkpoint_config(data_origin_step=ORIGIN).finalize()


def test_data_origin_step_refuses_a_negative_step():
    with pytest.raises(ValueError, match="negative"):
        create_test_checkpoint_config(reset_data_position=True, data_origin_step=-1).finalize()


def test_origin_gives_the_jobs_of_a_pass_one_window_read_once_in_order(make_config):
    """Three jobs of one pass build the same dataset and together read each of its samples once, in order."""
    cfg = make_config(reset_data_position=True, train_iters=ORIGIN + PASS_STEPS, data_origin_step=ORIGIN)
    ends = (*JOB_STARTS[1:], ORIGIN + PASS_STEPS)
    windows, read = set(), []
    for start, end in zip(JOB_STARTS, ends):
        window, first = get_train_data_window(cfg, _resumed(step=start, consumed=start * GBS))
        windows.add(window)
        read += _job_samples(window, first, end - start)
    assert windows == {PASS_STEPS * GBS}
    assert read == list(range(PASS_STEPS * GBS))


def test_without_an_origin_a_later_job_rereads_a_smaller_window_from_its_start(make_config):
    """Unanchored, the second job of a pass builds a smaller dataset (another shuffle) and starts at its sample 0."""
    cfg = make_config(reset_data_position=True, train_iters=ORIGIN + PASS_STEPS)
    second = JOB_STARTS[1]
    assert get_train_data_window(cfg, _resumed(step=second, consumed=second * GBS)) == (
        (ORIGIN + PASS_STEPS - second) * GBS,
        0,
    )


def test_origin_counts_samples_under_sample_based_training(make_config):
    cfg = make_config(reset_data_position=True, train_samples=(ORIGIN + PASS_STEPS) * GBS, data_origin_step=ORIGIN)
    step = ORIGIN + 7
    assert get_train_data_window(cfg, _resumed(step=step, consumed=step * GBS)) == (PASS_STEPS * GBS, 7 * GBS)


def test_origin_past_the_resumed_step_is_refused(make_config):
    """A job that resumed before the origin, or started from scratch because its load found nothing, reads no window."""
    cfg = make_config(reset_data_position=True, train_iters=ORIGIN + PASS_STEPS, data_origin_step=ORIGIN)
    with pytest.raises(ValueError, match="past the resumed step"):
        get_train_data_window(cfg, _resumed(step=0, consumed=0))


def test_origin_refuses_a_ramped_global_batch(make_config):
    """The window counts whole global batches from the origin, which a ramped batch size would miscount."""
    cfg = make_config(reset_data_position=True, train_iters=ORIGIN + PASS_STEPS, data_origin_step=ORIGIN)
    cfg.train.rampup_batch_size = [32, 32, 1000]
    with pytest.raises(ValueError, match="rampup_batch_size"):
        get_train_data_window(cfg, _resumed(step=ORIGIN, consumed=ORIGIN * GBS))


def test_origin_refuses_a_job_at_the_end_of_its_pass(make_config):
    cfg = make_config(reset_data_position=True, train_iters=ORIGIN + PASS_STEPS, data_origin_step=ORIGIN)
    end = ORIGIN + PASS_STEPS
    with pytest.raises(ValueError, match="nothing left to train"):
        get_train_data_window(cfg, _resumed(step=end, consumed=end * GBS))


def test_training_split_is_built_at_the_window_size(make_config):
    """The datasets provider receives the window's size for the training split, the run's for the others."""
    cfg = make_config(reset_data_position=True, train_iters=2000)
    received = []

    # The provider is the caller-supplied dataset factory; recording its arguments is the behaviour under test.
    def provider(train_valid_test_num_samples, dataset_config):
        received.append(train_valid_test_num_samples)
        return None, None, None

    build_train_valid_test_datasets(cfg, provider, train_samples=1000 * GBS)
    build_train_valid_test_datasets(cfg, provider, train_samples=None)
    window, whole_run = received
    assert window[0] == 1000 * GBS
    assert whole_run[0] == 2000 * GBS
    assert window[1:] == whole_run[1:]


def test_mimo_loaders_refuse_a_data_position_reset(make_config):
    """The MIMO loaders position their own data; ignoring the flag there would silently re-read old data."""
    cfg = make_config(reset_data_position=True, train_iters=2000)
    with pytest.raises(NotImplementedError, match="reset_data_position"):
        _build_mimo_train_valid_test_data_loaders(
            cfg=cfg,
            train_state=_resumed(step=1000, consumed=1000 * GBS),
            build_train_valid_test_datasets_provider=None,
            dp_group=None,
        )
