import numpy as np

from gould_2026.estimator import ArrayWithTime, GeneratorDataSource, StreamingEstimator


class RecordingEstimator(StreamingEstimator):
    def __init__(self):
        super().__init__()
        self.seen_times = []

    def _step(self, data, stream, return_output_stream):
        self.seen_times.append(data.t)
        if return_output_stream:
            return data, stream
        return data


def test_offline_run_stops_before_processing_samples_after_exit_time():
    estimator = RecordingEstimator()
    source = ArrayWithTime(np.arange(4).reshape(-1, 1), [0, 1, 2, 3])

    estimator.offline_run_on(source, convinient_return=False, exit_time=1)

    assert estimator.seen_times == [0, 1]


def test_offline_run_accepts_stream_zero_as_convenient_return():
    estimator = RecordingEstimator()
    source = ArrayWithTime(np.arange(2).reshape(-1, 1), [0, 1])

    output = estimator.offline_run_on(source, convinient_return=0)

    np.testing.assert_array_equal(output, [[0], [1]])
    np.testing.assert_array_equal(output.t, [0, 1])


def test_empty_generator_source_is_exhausted_without_error():
    source = GeneratorDataSource(iter(()))

    assert source.next_sample_time() == float("inf")
    try:
        next(source)
    except StopIteration:
        pass
    else:
        raise AssertionError("an empty source should be exhausted")
