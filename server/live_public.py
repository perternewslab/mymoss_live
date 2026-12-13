"""An HTTPS entrance that a phone can open directly, without an SSH tunnel.

Browsers only hand out the microphone on HTTPS pages, and the gateway itself
listens on loopback. Setting ``LIVE_PUBLIC_PORT`` adds a second way in:

    phone ──► 0.0.0.0:LIVE_PUBLIC_PORT (front door)
                 ├─ TLS bytes  ──► the same application over HTTPS on a loopback port
                 └─ plain HTTP ──► "301, come back with https"

The entrance serves the web page and its WebSocket and nothing else: no
operator API, no background tasks. Whoever opens it needs the access code in
``data/live-gateway/public.key``.

The certificate is issued by a private authority created on first use, because
a public one cannot be obtained for a bare IP address and a mapped port. A
browser therefore warns once. Android browsers continue after "proceed".
iOS only allows the WebSocket once the authority (served at ``/ca.crt``) has
been installed and trusted on the phone.
"""

import asyncio
import ipaddress
import os
import secrets
import subprocess
from contextlib import suppress
from dataclasses import dataclass
from pathlib import Path
from urllib.parse import urlsplit

from .config import env

ALPHABET = "0123456789ABCDEFGHJKMNPQRSTVWXYZ"  # Crockford base32: no I, L, O, U
LEAF_DAYS = 397  # the longest lifetime every phone still accepts
RENEW_SECONDS = 30 * 86400


@dataclass(frozen=True)
class Entrance:
    port: int  # loopback port of the HTTPS server; requests arriving there came through the front door
    bind: int  # the public port the front door listens on
    origin: str  # what the phone's address bar shows, e.g. https://203.0.113.5:30155
    host: str
    code: str
    certificate: Path
    key: Path
    authority: Path

    def link(self):
        return f"{self.origin}/#k={self.code}"


def normalize(code):
    """Access codes are typed on phones: ignore case, spaces and dashes, and forgive the look-alikes."""
    text = "".join(ch for ch in str(code).upper() if ch.isalnum())
    return text.translate(str.maketrans("ILOU", "110V"))


def access_code(path):
    """The code that opens the entrance. Created once, readable only by the service."""
    path = Path(path)
    if not path.exists():
        raw = "".join(secrets.choice(ALPHABET) for _ in range(16))  # 80 bits
        descriptor = os.open(path, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o600)
        with os.fdopen(descriptor, "w", encoding="ascii") as handle:
            handle.write("-".join(raw[i : i + 4] for i in range(0, 16, 4)))
    return path.read_text("ascii").strip()


def public_origin(port):
    """The address a phone uses to reach `port`: configured, or read from the hosting platform's port mapping."""
    configured = env("LIVE_PUBLIC_URL")
    if configured:
        parts = urlsplit(configured)
        if parts.scheme != "https" or not parts.hostname:
            raise ValueError("LIVE_PUBLIC_URL must look like https://host:port")
        return f"https://{parts.netloc}"
    address, mapped = os.getenv("PUBLIC_IPADDR"), os.getenv(f"VAST_TCP_PORT_{port}")
    if address and mapped:
        return f"https://{address}:{mapped}"
    raise ValueError("Set LIVE_PUBLIC_URL to the https://host:port that reaches LIVE_PUBLIC_PORT from outside")


def _openssl(*arguments, folder):
    subprocess.run(["openssl", *arguments], cwd=folder, check=True, capture_output=True, timeout=60)


def certificate(folder, hostname):
    """A private authority and a server certificate for `hostname`, created or renewed as needed.

    The authority is kept for ten years so that a phone which trusted it once keeps working when the
    server certificate is renewed or the address changes.
    """
    folder = Path(folder)
    folder.mkdir(parents=True, exist_ok=True, mode=0o700)
    authority, chain, key, issued = folder / "ca.crt", folder / "server.crt", folder / "server.key", folder / "host.txt"
    if not authority.exists():
        _openssl("genpkey", "-algorithm", "EC", "-pkeyopt", "ec_paramgen_curve:P-256", "-out", "ca.key", folder=folder)
        _openssl(
            "req", "-x509", "-new", "-key", "ca.key", "-sha256", "-days", "3650", "-out", "ca.crt",
            "-subj", "/O=Xiaoya Live/CN=Xiaoya Live private authority",
            "-addext", "basicConstraints=critical,CA:TRUE,pathlen:0",
            "-addext", "keyUsage=critical,keyCertSign,cRLSign",
            folder=folder,
        )  # fmt: skip
        (folder / "ca.key").chmod(0o600)
    fresh = chain.exists() and key.exists() and issued.exists() and issued.read_text("ascii").strip() == hostname
    if fresh:
        check = subprocess.run(
            ["openssl", "x509", "-checkend", str(RENEW_SECONDS), "-noout", "-in", "server.crt"],
            cwd=folder, capture_output=True, timeout=30,
        )  # fmt: skip
        fresh = check.returncode == 0
    if not fresh:
        try:
            ipaddress.ip_address(hostname)
            name = "IP:" + hostname
        except ValueError:
            name = "DNS:" + hostname
        (folder / "leaf.cnf").write_text(
            "basicConstraints=critical,CA:FALSE\nkeyUsage=critical,digitalSignature\n"
            f"extendedKeyUsage=serverAuth\nsubjectAltName={name}\n",
            "ascii",
        )
        _openssl("genpkey", "-algorithm", "EC", "-pkeyopt", "ec_paramgen_curve:P-256", "-out", "server.key", folder=folder)
        _openssl("req", "-new", "-key", "server.key", "-subj", f"/CN={hostname}", "-out", "server.csr", folder=folder)
        _openssl(
            "x509", "-req", "-in", "server.csr", "-CA", "ca.crt", "-CAkey", "ca.key", "-CAcreateserial",
            "-days", str(LEAF_DAYS), "-sha256", "-extfile", "leaf.cnf", "-out", "leaf.crt",
            folder=folder,
        )  # fmt: skip
        chain.write_bytes((folder / "leaf.crt").read_bytes() + authority.read_bytes())
        key.chmod(0o600)
        issued.write_text(hostname, "ascii")
    return chain, key, authority


def configure(home, inner_port):
    """The entrance described by the environment, or None when it is switched off."""
    value = env("LIVE_PUBLIC_PORT")
    if not value:
        return None
    bind = int(value)
    origin = public_origin(bind)
    parts = urlsplit(origin)
    chain, key, authority = certificate(Path(home) / "tls", parts.hostname)
    return Entrance(inner_port, bind, origin, parts.netloc, access_code(Path(home) / "public.key"), chain, key, authority)


class FrontDoor:
    """One public port for both schemes.

    A phone user who types the address without "https://" would otherwise meet a dead connection. TLS is
    passed through untouched to the HTTPS server; anything else gets a redirect to the https address.
    """

    def __init__(self, bind, inner, origin, host="0.0.0.0", limit=256):
        self.bind, self.inner, self.origin, self.host = bind, inner, origin, host
        self.slots = asyncio.Semaphore(limit)
        self.server = None

    async def start(self):
        self.server = await asyncio.start_server(self._client, self.host, self.bind)
        return self

    async def close(self):
        if self.server is not None:
            self.server.close()
            with suppress(Exception):
                await asyncio.wait_for(self.server.wait_closed(), 2)

    async def _client(self, reader, writer):
        if self.slots.locked():
            writer.close()
            return
        async with self.slots:
            try:
                first = await asyncio.wait_for(reader.read(1), 10)
                if first == b"\x16":  # a TLS handshake record
                    await self._pass_through(first, reader, writer)
                elif first:
                    await self._redirect(first, reader, writer)
            except (OSError, asyncio.IncompleteReadError):  # includes timeouts
                pass
            finally:
                writer.close()

    async def _redirect(self, first, reader, writer):
        head = first
        with suppress(TimeoutError, asyncio.LimitOverrunError, asyncio.IncompleteReadError):
            head += await asyncio.wait_for(reader.readuntil(b"\r\n"), 3)
        parts = head.split(b" ")
        path = parts[1].decode("ascii", "ignore") if len(parts) >= 3 else "/"
        if not path.startswith("/") or path.startswith("//") or len(path) > 512 or any(ch in path for ch in "\r\n\\"):
            path = "/"
        writer.write(
            f"HTTP/1.1 301 Moved Permanently\r\nLocation: {self.origin}{path}\r\n"
            "Content-Length: 0\r\nConnection: close\r\n\r\n".encode("ascii")
        )
        await writer.drain()

    async def _pass_through(self, first, reader, writer):
        upstream_reader, upstream_writer = await asyncio.open_connection("127.0.0.1", self.inner)
        upstream_writer.write(first)

        async def pump(source, sink):
            try:
                while data := await source.read(65536):
                    sink.write(data)
                    await sink.drain()
            except OSError:
                pass
            finally:
                with suppress(OSError, RuntimeError):
                    if sink.can_write_eof():
                        sink.write_eof()

        tasks = [asyncio.create_task(pump(reader, upstream_writer)), asyncio.create_task(pump(upstream_reader, writer))]
        try:
            # When either side is done the other gets a moment to flush, then the pair is closed together.
            await asyncio.wait(tasks, return_when=asyncio.FIRST_COMPLETED)
            await asyncio.wait(tasks, timeout=5)
        finally:
            for task in tasks:
                task.cancel()
            upstream_writer.close()


if __name__ == "__main__":
    # Printed for the operator by `deploy/gpu.sh phone`. Read-only: the running gateway owns the key and certificate.
    # The link carries the access code: treat it like a password.
    from .config import DATA

    listening, code = env("LIVE_PUBLIC_PORT"), DATA / "live-gateway" / "public.key"
    if not listening:
        print("off")
    elif not code.exists():
        print("starting")
    else:
        print(f"{public_origin(int(listening))}/#k={code.read_text('ascii').strip()}")
