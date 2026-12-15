from aoe_guided_lingbot.length_sampler import LengthBucketSampler


def test_same_length_batches_are_step_aligned_and_reproducible():
    lengths = [3, 8, 7, 4, 8, 7, 3, 3, 3, 3, 8, 7, 4]
    visited = set()
    for rank in range(2):
        sampler = LengthBucketSampler(lengths, batch_size=4, num_replicas=2, rank=rank, accumulation_steps=2)
        indices = list(sampler)
        assert len(indices) == len(sampler) == 16
        assert indices == list(sampler)
        for start in range(0, len(indices), 4):
            assert len({lengths[i] for i in indices[start : start + 4]}) == 1
        visited.update(indices)
        sampler.set_epoch(1)
        assert list(sampler) != indices
    assert visited == set(range(len(lengths)))
