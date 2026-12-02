import live_backends as lb


def _ids(predicate):
    return {backend for backend, adapter in lb.LIVE_BACKENDS.items() if predicate(adapter)}


def test_only_faster_whisper_reads_the_vad_filter():
    assert _ids(lambda a: a.supports_vad) == {lb.LIVE_BACKEND_FW}


def test_auto_language_is_offered_only_where_the_adapter_reads_it():
    assert _ids(lambda a: a.supports_auto_language) == {lb.LIVE_BACKEND_FW, lb.LIVE_BACKEND_QWEN}


def test_word_timestamps_come_from_faster_whisper_and_parakeet():
    assert _ids(lb.reports_word_timestamps) == {lb.LIVE_BACKEND_FW, lb.LIVE_BACKEND_PARAKEET}
