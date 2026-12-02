"""Tests for streaming synthesis over HTTP (api.py stream + server.py chunked)."""

from voice_studio.server import encode_chunked


class TestEncodeChunked:
    def test_frames_each_chunk(self):
        assert encode_chunked([b"hello", b"world"]) == (
            b"5\r\nhello\r\n5\r\nworld\r\n0\r\n\r\n"
        )

    def test_hex_sizes(self):
        assert encode_chunked([b"x" * 255]) == b"ff\r\n" + b"x" * 255 + b"\r\n0\r\n\r\n"

    def test_empty_chunks_skipped(self):
        assert encode_chunked([b"a", b"", b"b"]) == b"1\r\na\r\n1\r\nb\r\n0\r\n\r\n"

    def test_no_chunks_is_just_terminator(self):
        assert encode_chunked([]) == b"0\r\n\r\n"

    def test_lazy_generator(self):
        seen: list[int] = []

        def gen():
            for index in range(3):
                seen.append(index)
                yield f"chunk{index}".encode()

        body = encode_chunked(gen())
        assert seen == [0, 1, 2]
        assert body.count(b"\r\n") == 8  # 3 frames * 2 + terminator's 2
