"""Minimal LingBot websocket client without importing the training package."""

from __future__ import annotations

import functools
import logging
import time
from typing import Any

import msgpack
import numpy as np
import websockets.sync.client

LOGGER = logging.getLogger(__name__)


# Input is a serializable object; output is its msgpack-compatible representation.
def pack_array(value: Any) -> Any:
    if isinstance(value, (np.ndarray, np.generic)) and value.dtype.kind in ("V", "O", "c"):
        raise ValueError(f"Unsupported dtype: {value.dtype}")
    if isinstance(value, np.ndarray):
        return {
            b"__ndarray__": True,
            b"data": value.tobytes(),
            b"dtype": value.dtype.str,
            b"shape": value.shape,
        }
    if isinstance(value, np.generic):
        return {
            b"__npgeneric__": True,
            b"data": value.item(),
            b"dtype": value.dtype.str,
        }
    return value


# Input is a decoded msgpack dictionary; output restores NumPy values when marked.
def unpack_array(value: dict[bytes, Any]) -> Any:
    if b"__ndarray__" in value:
        return np.ndarray(
            buffer=value[b"data"],
            dtype=np.dtype(value[b"dtype"]),
            shape=value[b"shape"],
        )
    if b"__npgeneric__" in value:
        return np.dtype(value[b"dtype"]).type(value[b"data"])
    return value


Packer = functools.partial(msgpack.Packer, default=pack_array)
unpackb = functools.partial(msgpack.unpackb, object_hook=unpack_array)


class WebsocketClientPolicy:
    """Communicate with a LingBot inference server using its native protocol."""

    # Inputs are server coordinates; output is a connected policy client.
    def __init__(self, host: str = "0.0.0.0", port: int | None = None, api_key: str | None = None) -> None:
        self._uri = f"ws://{host}"
        if port is not None:
            self._uri += f":{port}"
        self._packer = Packer()
        self._api_key = api_key
        self._ws, self._server_metadata = self._wait_for_server()

    # Input is no data; output is the server metadata dictionary.
    def get_server_metadata(self) -> dict[str, Any]:
        return self._server_metadata

    # Input is the configured URI; output is a live connection and server metadata.
    def _wait_for_server(self) -> tuple[websockets.sync.client.ClientConnection, dict[str, Any]]:
        LOGGER.info("Waiting for server at %s...", self._uri)
        while True:
            try:
                headers = {"Authorization": f"Api-Key {self._api_key}"} if self._api_key else None
                connection = websockets.sync.client.connect(
                    self._uri,
                    compression=None,
                    max_size=None,
                    additional_headers=headers,
                    ping_interval=None,
                    close_timeout=10,
                )
                metadata = unpackb(connection.recv())
                if not isinstance(metadata, dict):
                    raise TypeError(f"Expected server metadata dictionary, got {type(metadata).__name__}")
                return connection, metadata
            except (ConnectionError, OSError):
                LOGGER.info("Still waiting for server...")
                time.sleep(5)

    # Input is a native LingBot observation dictionary; output is the server prediction dictionary.
    def infer(self, observation: dict[str, Any]) -> dict[str, Any]:
        self._ws.send(self._packer.pack(observation))
        response = self._ws.recv()
        if isinstance(response, str):
            raise RuntimeError(f"Error in inference server:\n{response}")  # noqa: TRY004
        prediction = unpackb(response)
        if not isinstance(prediction, dict):
            raise TypeError(f"Expected prediction dictionary, got {type(prediction).__name__}")
        return prediction

    # Input is no data; output resets the server policy state.
    def reset(self) -> None:
        self.infer({"reset": True})
