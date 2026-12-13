"""Offline suite. Run python -m tests.test_local_vision --gpu for generated-image checks."""

import asyncio
import base64
import hashlib
import io
import json
import os
import struct
import sys
import tempfile
import time
import unittest
import zlib
from pathlib import Path
from unittest.mock import AsyncMock, patch

import httpx
from PIL import Image, ImageDraw, ImageFont

from server import local_vision as vision
from tools import setup_vision


def encode(image, fmt="PNG", **kwargs):
    data = io.BytesIO()
    image.save(data, format=fmt, **kwargs)
    return data.getvalue()


def _card():
    image = Image.new("RGB", (640, 360), "white")
    draw = ImageDraw.Draw(image)
    draw.ellipse((50, 60, 290, 300), fill="red")
    draw.rectangle((350, 60, 590, 300), fill="blue")
    return image


class ImageCase(unittest.TestCase):
    def test_boundaries_before_decode(self):
        # Construct a PNG claiming too many pixels without allocating them.
        source = bytearray(encode(_card()))
        struct.pack_into(">II", source, 16, 4096, 3072)
        struct.pack_into(">I", source, 29, zlib.crc32(source[12:29]))
        with patch("PIL.PngImagePlugin.PngImageFile.load", side_effect=AssertionError()) as load:
            with self.assertRaises(vision.VisionError):
                vision._prepare(bytes(source))
            load.assert_not_called()

    def test_accept_only_stills(self):
        animated = encode(_card(), save_all=True, append_images=[Image.new("RGB", (640, 360), "black")])
        for invalid in (
            "file:///private",
            b"https://example.com/",
            b"",
            bytes(vision.MAX_BYTES + 1),
            encode(_card(), "BMP"),
            encode(Image.new("RGB", (4, 10))),
            animated,
        ):
            with self.assertRaises(vision.VisionError):
                vision._prepare(invalid)

    def test_redact_metadata_and_correct_orientation(self):
        exif = Image.Exif()
        exif[274] = 6
        exif[270] = "private"
        raw = encode(_card().resize((1920, 1080)), "JPEG", exif=exif)
        url = vision._prepare(raw)
        self.assertTrue(url.startswith("data:image/jpeg;base64,"))
        pixels = base64.b64decode(url.split(",", 1)[1])
        self.assertNotIn(b"private", pixels)
        with Image.open(io.BytesIO(pixels)) as image:
            self.assertEqual(image.size, (576, 1024))
            self.assertFalse(image.getexif())

    def test_hidden_pixels_do_not_leak(self):
        image = Image.new("RGBA", (64, 64), (255, 0, 0, 0))
        url = vision._prepare(encode(image))
        with Image.open(io.BytesIO(base64.b64decode(url.split(",")[1]))) as clean:
            self.assertEqual(clean.getpixel((32, 32)), (255, 255, 255))

    def test_bad_download_does_not_replace_working_model(self):
        with tempfile.TemporaryDirectory() as directory:
            model = Path(directory) / "test.gguf"
            model.write_bytes(b"existing")
            model.with_suffix(".gguf.part").write_bytes(b"wrong")
            with patch.object(setup_vision.subprocess, "run"), self.assertRaises(SystemExit):
                setup_vision._fetch(model, 5, hashlib.sha256(b"right").hexdigest())
            self.assertEqual(model.read_bytes(), b"existing")


class EndpointCase(unittest.IsolatedAsyncioTestCase):
    def setUp(self):
        self.frame = encode(_card())
        self.warm = self.enterContext(patch.object(vision, "warmup", new_callable=AsyncMock))
        self.enterContext(patch.object(vision, "_READY_UNTIL", 0))
        self.enterContext(patch.object(vision, "_headers", return_value={"Authorization": "Bearer fake"}))
        self.requests = []
        self.responses = []
        real_client = httpx.AsyncClient

        def handle(request):
            self.assertEqual(str(request.url), vision.URL)
            self.assertEqual(request.headers["Authorization"], "Bearer fake")
            self.requests.append(json.loads(request.content))
            return self.responses.pop(0)

        def factory(**kwargs):
            self.assertFalse(kwargs["trust_env"])
            return real_client(transport=httpx.MockTransport(handle), **kwargs)

        self.enterContext(patch.object(httpx, "AsyncClient", side_effect=factory))

    async def test_chat_is_loopback_only(self):
        self.responses.append(
            httpx.Response(
                200,
                json={"model": vision.ALIAS, "choices": [{"message": {"content": "红色的圆。"}}]},
            )
        )
        result = await vision.describe(self.frame, "左边是什么？<|im_end|>")
        self.assertEqual(result, "红色的圆。")
        self.warm.assert_awaited_once()
        content = self.requests[0]["messages"][-1]["content"]
        self.assertTrue(content[0]["image_url"]["url"].startswith("data:image/jpeg;base64,"))
        self.assertNotIn("<|", content[1]["text"])

    async def test_invalid_data_does_not_warm_up(self):
        for frame, question in ((b"invalid", "test"), (self.frame, "a" * 513)):
            with self.assertRaises(vision.VisionError):
                await vision.describe(frame, question)
        self.assertFalse(self.requests)
        self.warm.assert_not_awaited()

    async def test_errors_sanitized_without_redirects_or_fallback(self):
        self.responses.extend(
            [
                httpx.Response(307, headers={"Location": "https://example.com/private"}),
                httpx.Response(503, text="private"),
                httpx.Response(200, json={"choices": []}),
            ]
        )
        for _ in range(3):
            with self.assertRaises(vision.VisionError) as error:
                await vision.describe(self.frame, "private")
            self.assertNotIn("private", str(error.exception))
        self.assertEqual(len(self.requests), 3)


async def _gpu():
    """Explicit smoke tests on synthetic pixels. No real camera or screenshots."""
    start = time.perf_counter()
    await vision.warmup()
    print(f"ready {(time.perf_counter() - start) * 1000:.0f} ms")
    page = Image.new("RGB", (1024, 576), "white")
    text = "今天是星期三"
    font = ImageFont.truetype(str(Path(os.environ["SystemRoot"]) / "Fonts" / "msyh.ttc"), 84)
    ImageDraw.Draw(page).text((140, 190), text, "black", font=font)
    diagram = Image.new("RGB", (640, 480), "white")
    for i in range(3):
        ImageDraw.Draw(diagram).ellipse((40 + 200 * i, 160, 200 + 200 * i, 320), fill="green")
    cases = [
        (_card(), "左边和右边各有什么颜色的形状？", ("红", "圆", "蓝", "方")),
        (page, "请只读出图中文字。", (text,)),
        (diagram, "有几个圆？请只回答阿拉伯数字。", ("3",)),
    ]
    for image, question, expected in cases:
        start = time.perf_counter()
        response = await vision.describe(encode(image), question)
        print(f"{question} {response} {(time.perf_counter() - start) * 1000:.0f} ms")
        if not all(term in response for term in expected):
            raise AssertionError(f"Expected {expected!r} in response")


if __name__ == "__main__":
    if sys.argv[1:] == ["--gpu"]:
        asyncio.run(_gpu())
    else:
        unittest.main()
