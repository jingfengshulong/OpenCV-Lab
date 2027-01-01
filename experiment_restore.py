"""Read only OpenCV Lab's stored, single-volume packet format; never extract files."""

import io
import json
import stat
import struct
import zipfile

from engine import pipeline, validate_recipe
from experiment import MAX_RECIPE_BYTES, MAX_ZIP_BYTES
from operators import MASK_KEYS, OPS
from runtime import MAX_BYTES, decode

REQUIRED = {
    "input.png",
    "recipe.json",
    "result.png",
    "lab.py",
    "report.json",
    "requirements.txt",
    "README.txt",
}
ALLOWED = REQUIRED | {"template.png", "mask.png"}
LIMITS = {
    "input.png": MAX_BYTES,
    "template.png": MAX_BYTES,
    "recipe.json": MAX_RECIPE_BYTES,
}


def bad():
    return ValueError(
        "不是完整的 OpenCV Lab 实验包，请使用「下载实验包 ZIP」的原始文件"
    )


def object_pairs(pairs):
    result = dict(pairs)
    if len(result) != len(pairs):
        raise ValueError("配方不能包含重复字段")
    return result


def unpack(data):
    # Bound the actual central-directory byte range *before* ZipFile parses entries.
    if not 22 <= len(data) <= MAX_ZIP_BYTES:
        raise bad()
    sig, disk, start, count, total, size, offset, comment = struct.unpack_from(
        "<4s4H2IH", data, len(data) - 22
    )
    if (
        sig != b"PK\x05\x06"
        or data[-42:-38]
        == b"PK\x06\x07"  # do not let ZipFile override bounds via ZIP64
        or disk
        or start
        or comment
        or count != total
        or not len(REQUIRED) <= total <= len(ALLOWED)
        or size > 2048
        or offset + size != len(data) - 22
    ):
        raise bad()
    members = {}
    try:
        with zipfile.ZipFile(io.BytesIO(data)) as z:
            infos = z.infolist()
            names = {entry.orig_filename for entry in infos}
            if (
                len(infos) != total
                or len(names) != total
                or not REQUIRED <= names <= ALLOWED
            ):
                raise bad()
            end = 0
            for entry in infos:
                name = entry.orig_filename
                mode = entry.external_attr >> 16
                if (
                    entry.header_offset != end
                    or entry.compress_type != zipfile.ZIP_STORED
                    or entry.flag_bits
                    or entry.extra
                    or entry.comment
                    or entry.volume
                    or stat.S_IFMT(mode) not in (0, stat.S_IFREG)
                    or entry.external_attr & 0x10
                    or entry.compress_size != entry.file_size
                    or not 0 < entry.file_size <= LIMITS.get(name, MAX_ZIP_BYTES)
                ):
                    raise bad()
                # Require local and central records to describe the same stored member.
                sig, _, flags, method, _, _, crc, packed, raw, n, x = (
                    struct.unpack_from("<4s5H3I2H", data, end)
                )
                if (sig, flags, method, crc, packed, raw, n, x) != (
                    b"PK\x03\x04",
                    0,
                    0,
                    entry.CRC,
                    entry.file_size,
                    entry.file_size,
                    len(name),
                    0,
                ):
                    raise bad()
                end += 30 + n + entry.file_size
                if end > offset:
                    raise bad()
                with z.open(entry) as member:
                    if name in LIMITS:
                        members[name] = member.read()
                    else:
                        # CRC-check but do not parse, display, or execute companion files.
                        while member.read(65536):
                            pass
            if end != offset:
                raise bad()
    except (
        OSError,
        UnicodeError,
        RuntimeError,
        struct.error,
        zipfile.BadZipFile,
    ) as exc:
        raise bad() from exc
    return members, names


def read_packet(data):
    members, names = unpack(data)
    try:
        obj = json.loads(
            members["recipe.json"].decode(), object_pairs_hook=object_pairs
        )
        steps = validate_recipe(obj)
    except (UnicodeError, RecursionError, json.JSONDecodeError) as exc:
        raise ValueError("实验包内配方 JSON 无法读取") from exc
    has_ref = any(s["enabled"] and OPS[s["op"]]["external"] for s in steps)
    has_mask = any(s["enabled"] and s["op"] in MASK_KEYS for s in steps)
    if has_ref != ("template.png" in names) or has_mask != ("mask.png" in names):
        raise ValueError("实验包中的参考图或掩码与配方不符")

    def image(name):
        data = members[name]
        if not data.startswith(b"\x89PNG\r\n\x1a\n"):
            raise ValueError("实验包内的输入须为 PNG")
        return decode(data)

    source = image("input.png")
    ref = image("template.png") if has_ref else None
    # A syntactically valid recipe can still fail for this particular input size.
    pipeline(source[0], steps, template_image=ref[0] if ref else None)
    return steps, source, ref
