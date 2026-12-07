# BSD 3-Clause License; see https://github.com/scikit-hep/uproot/blob/main/LICENSE

"""
Redirects in the HTTP sources: credentials stay with their origin, relative
locations are resolved, and redirect cycles end with an error.
"""

import base64
import http.client
import urllib.parse

import pytest

from tests.test_1830_cov_io_http import (  # noqa: F401 (fixture)
    DATA,
    nothing_is_left_open,
    read_chunks,
    respond_content_length,
    respond_multipart,
    respond_single_range,
    respond_status,
    serve,
)
from uproot.source.http import (
    _origin,
    get_num_bytes,
    HTTPSource,
    max_redirects,
    MultithreadedHTTPSource,
)

TOKEN = "Basic " + base64.b64encode(b"user:secret").decode()


def with_credentials(url):
    return url.replace("http://", "http://user:secret@")


def read_num_bytes(url):
    return get_num_bytes(url, urllib.parse.urlparse(url), 30) == len(DATA)


def read_chunk(url):
    with MultithreadedHTTPSource(url, num_workers=1, use_threads=False) as source:
        return source.chunk(4, 8).raw_data.tobytes() == DATA[4:8]


def read_multipart(url):
    with HTTPSource(url, use_threads=False) as source:
        chunks, _ = read_chunks(source, [(0, 10), (20, 30)])
        return [x.raw_data.tobytes() for x in chunks] == [DATA[0:10], DATA[20:30]]


# each way of reading, with how the server that is redirected to answers it
READERS = {
    "num_bytes": (read_num_bytes, "HEAD", respond_content_length),
    "chunk": (read_chunk, "GET", respond_single_range),
    "multipart": (read_multipart, "GET", respond_multipart),
}


def answer(method, respond):
    return {"head": respond} if method == "HEAD" else {"get": respond}


@pytest.mark.parametrize("reader", READERS.values(), ids=READERS.keys())
def test_credentials_are_not_sent_to_another_origin(reader):
    read, method, respond = reader
    with serve(**answer(method, respond)) as target:
        with serve(
            **answer(method, respond_status(302, Location=target.url))
        ) as server:
            assert read(with_credentials(server.url))

    assert [x[2].get("Authorization") for x in server.requests] == [TOKEN]
    assert [x[2].get("Authorization") for x in target.requests] == [None]


@pytest.mark.parametrize("reader", READERS.values(), ids=READERS.keys())
def test_relative_location_on_the_same_origin_keeps_credentials(reader):
    read, method, respond = reader

    def redirect_once(handler):
        if handler.path == "/file.root":
            respond_status(301, Location="moved/file.root")(handler)
        else:
            respond(handler)

    with serve(**answer(method, redirect_once)) as server:
        assert read(with_credentials(server.url))

    assert [x[:2] for x in server.requests] == [
        (method, "/file.root"),
        (method, "/moved/file.root"),
    ]
    assert [x[2].get("Authorization") for x in server.requests] == [TOKEN, TOKEN]


@pytest.mark.parametrize("reader", READERS.values(), ids=READERS.keys())
def test_redirect_cycle_is_an_error(reader):
    read, method, _ = reader
    with serve(**answer(method, respond_status(307, Location="file.root"))) as server:
        with pytest.raises(
            http.client.HTTPException,
            match=f"redirected more than {max_redirects} times\nfor URL ",
        ):
            read(server.url)

    assert len(server.requests) == max_redirects + 1


@pytest.mark.parametrize("reader", READERS.values(), ids=READERS.keys())
def test_credentials_in_the_location_are_sent_to_its_origin(reader):
    read, method, respond = reader
    with serve(**answer(method, respond)) as target:
        with serve(
            **answer(method, respond_status(302, Location=with_credentials(target.url)))
        ) as server:
            assert read(server.url)

    assert [x[2].get("Authorization") for x in server.requests] == [None]
    assert [x[2].get("Authorization") for x in target.requests] == [TOKEN]


def answer_garbage(handler):
    # http.client closes the connection itself on a ConnectionError, not on this
    handler.wfile.write(b"garbage\r\n\r\n")
    handler.close_connection = True


@pytest.mark.parametrize("reader", READERS.values(), ids=READERS.keys())
def test_failed_redirect_closes_its_connection(reader):
    # nothing_is_left_open turns an unclosed connection into an error
    read, method, _ = reader
    with serve(**answer(method, answer_garbage)) as target:
        with serve(
            **answer(method, respond_status(302, Location=target.url))
        ) as server:
            with pytest.raises(http.client.BadStatusLine):
                read(server.url)


@pytest.mark.parametrize("reader", READERS.values(), ids=READERS.keys())
def test_location_with_an_invalid_port_is_an_http_error(reader):
    read, method, _ = reader
    location = "http://localhost:99999/file.root"
    with serve(**answer(method, respond_status(302, Location=location))) as server:
        with pytest.raises(
            http.client.HTTPException,
            match=f"invalid location {location!r}.*\nfor URL {server.url}",
        ):
            read(server.url)


def test_origin():
    parse = urllib.parse.urlparse
    assert _origin(parse("https://Example.org/a")) == _origin(
        parse("https://example.org:443/b")
    )
    assert _origin(parse("http://example.org/a")) == _origin(
        parse("http://example.org:80/b")
    )
    assert _origin(parse("https://example.org/a")) != _origin(
        parse("http://example.org/a")
    )
    assert _origin(parse("http://example.org/a")) != _origin(
        parse("http://example.org:8080/a")
    )
