import base64
import io
import json
import mimetypes
import secrets
import threading
from collections import OrderedDict
from pathlib import Path
from time import perf_counter

import cv2
from fastapi import FastAPI, Request
from fastapi.exceptions import RequestValidationError
from fastapi.responses import JSONResponse, Response
from fastapi.staticfiles import StaticFiles
from starlette.concurrency import run_in_threadpool
from starlette.middleware.trustedhost import TrustedHostMiddleware

from engine import calls_for, implementation, pipeline, script, validate_recipe
from experiment import MAX_ZIP_BYTES, make_packet
from experiment_restore import read_packet
from gallery import CATALOG, demo_refs, render_card
from operators import ATLAS_KEYS, EXTRA_KEYS, MASK_KEYS, OPS, PAIR_KEYS, SHAPE_KEYS
from preview_cache import PreviewCache
from reference_cache import ReferenceCache
from runtime import MAX_BYTES, decode, png
from sample import DEMOS

# Windows may register .js as text/plain, which nosniff blocks in browsers.
mimetypes.add_type("text/javascript", ".js")

app = FastAPI(docs_url=None, redoc_url=None, openapi_url=None)
app.add_middleware(TrustedHostMiddleware, allowed_hosts=["localhost", "127.0.0.1"])
cache = OrderedDict()
preview_cache = PreviewCache()
templates = ReferenceCache()
lock = threading.Lock()
packet_gate = threading.Lock()
samples = {k: build() for k, (_, build) in DEMOS.items()}
sample = samples["sample"]
references = demo_refs(samples)


def error(msg, code=400):
    return JSONResponse({"error": msg}, status_code=code)


@app.exception_handler(RequestValidationError)
async def invalid_request(_request: Request, _exc: RequestValidationError):
    # FastAPI's default validation response echoes the invalid input. A wrong
    # top-level JSON value can contain NaN/Infinity (including exponent
    # overflow), so serializing that response itself can otherwise raise 500.
    # Recipe/parameter validation inside endpoints still returns detailed errors.
    return error("请求 JSON 格式或对象类型无效", 422)


@app.middleware("http")
async def protect(request: Request, call_next):
    if request.method == "POST":
        if request.headers.get("x-lab") != "1" or request.headers.get(
            "origin", str(request.base_url).rstrip("/")
        ) != str(request.base_url).rstrip("/"):
            return error("仅允许本机页面请求", 403)
        cap = (
            MAX_BYTES if request.url.path in ("/api/upload", "/api/template") else 65536
        )
        if request.url.path == "/api/experiment/restore":
            cap = MAX_ZIP_BYTES
        if request.url.path == "/api/compare-image":
            cap = MAX_BYTES + 65536 + 1
        size = request.headers.get("content-length", "")
        if (
            not size.isdigit()
            or len(size) > 9
            or int(size) > cap
            or "transfer-encoding" in request.headers
        ):
            return error("请求过大或缺少长度", 413)
    res = await call_next(request)
    res.headers.update(
        {
            "Cache-Control": "no-store",
            "Content-Security-Policy": "default-src 'self'; img-src 'self' data: blob:; style-src 'self' 'unsafe-inline'; object-src 'none'; frame-ancestors 'none'; base-uri 'none'",
            "Referrer-Policy": "no-referrer",
            "X-Content-Type-Options": "nosniff",
        }
    )
    return res


def picture(a):
    return {
        "width": a.shape[1],
        "height": a.shape[0],
        "type": "灰度" if a.ndim == 2 else ("BGRA" if a.shape[2] == 4 else "BGR"),
        "url": "data:image/png;base64," + base64.b64encode(png(a)).decode(),
    }


@app.get("/api/init")
def init():
    return {
        "ops": [
            {
                **o,
                "implementation": implementation(o["id"]),
                "calls": calls_for(o["id"]),
                "added": o["id"]
                in EXTRA_KEYS + PAIR_KEYS + MASK_KEYS + SHAPE_KEYS + ATLAS_KEYS,
            }
            for o in OPS.values()
        ],
        "version": cv2.__version__,
        "gallery": {**CATALOG, "refs": {k: v[0] for k, v in references.items()}},
        "sample": picture(sample),
        "examples": [{"key": k, "title": title} for k, (title, _) in DEMOS.items()],
    }


def upload_image(data, is_template=False):
    with lock:
        a, note = decode(data)
        token = secrets.token_urlsafe(24)
        response = JSONResponse({"token": token, "image": picture(a), "note": note})
        if is_template:
            templates.put(token, a)
        else:
            store_source(token, a)
        return response


def store_source(token, image, protect=None):
    cache[token] = image
    if len(cache) > 4:
        old = next(k for k in cache if k != protect)
        del cache[old]
        preview_cache.discard_source(old)


@app.post("/api/template")
@app.post("/api/upload")
async def upload(request: Request):
    try:
        return await run_in_threadpool(
            upload_image, await request.body(), request.url.path == "/api/template"
        )
    except ValueError as exc:
        return error(str(exc))
    except (cv2.error, OSError, OverflowError):
        return error("请检查格式和尺寸。静态图最长边 4096，最多 4,194,304 像素")


@app.post("/api/recall")
def recall(body: dict):
    """只允许使用由本进程生成的随机引用恢复图片，不接受文件路径。"""
    key = body.get("token")
    is_ref = body.get("kind") == "template"
    with lock:
        image = reference_image(key) if is_ref else source_image(key)
        if image is None:
            return error(
                "参考图缓存已失效，请重新上传参考图"
                if is_ref
                else "图片缓存已失效，请重新上传",
                404,
            )
        return JSONResponse({"token": key, "image": picture(image)})


@app.post("/api/recipe")
def check_recipe(body: dict):
    try:
        return {"version": 1, "steps": validate_recipe(body)}
    except ValueError as exc:
        return error(str(exc))


@app.post("/api/gallery")
def gallery(body: dict):
    # 与主预览共用计算锁，一张卡片异常不会影响其他卡片。
    with lock:
        try:
            src, out, meta = render_card(body, samples, references, cache, templates)
            return JSONResponse({**meta, "input": picture(src), "image": picture(out)})
        except ValueError as exc:
            return error(str(exc))
        except (cv2.error, ArithmeticError):
            return error("该尺寸或内容无法生成缩略图，请改用推荐样例")


def source_image(token):
    if type(token) is not str:
        return None
    return samples[token] if token in samples else cache.get(token)


def reference_image(token):
    if type(token) is not str:
        return None
    return references[token][1] if token in references else templates.get(token)


def recipe_reference(body, steps):
    # Unrelated single-image previews must not keep a stale token alive.
    if not any(s["enabled"] and OPS[s["op"]]["external"] for s in steps):
        return None, False
    token = body.get("template")
    image = reference_image(token)
    return image, image is None and type(token) is str


def restore_experiment(data, current_source=None, current_reference=None):
    with lock:
        steps, source, ref = read_packet(data)

        def asset(item):
            return {
                "token": secrets.token_urlsafe(24),
                "image": picture(item[0]),
                "note": item[1],
            }

        subject = asset(source)
        patch = asset(ref) if ref else None
        # Finish all decoding, processing, encoding and JSON serialization before publication.
        response = JSONResponse({"steps": steps, "source": subject, "reference": patch})
        if patch:
            templates.put(patch["token"], ref[0], protect=current_reference)
        store_source(subject["token"], source[0], protect=current_source)
        return response


@app.post("/api/experiment/restore")
async def import_experiment(request: Request):
    # Limit concurrent packet buffers and enforce the bound on actual received bytes too.
    if not packet_gate.acquire(blocking=False):
        return error("另一个实验包正在恢复，请稍后重试", 429)
    try:
        with io.BytesIO() as buf:
            async for chunk in request.stream():
                if buf.tell() + len(chunk) > MAX_ZIP_BYTES:
                    return error("实验包不能超过 48 MiB", 413)
                buf.write(chunk)
            return await run_in_threadpool(
                restore_experiment,
                buf.getvalue(),
                request.headers.get("x-lab-current-source"),
                request.headers.get("x-lab-current-reference"),
            )
    except ValueError as exc:
        return error(str(exc))
    except (cv2.error, OSError, ArithmeticError):
        return error("无法恢复实验包，请检查输入尺寸与配方参数")
    finally:
        packet_gate.release()


@app.post("/api/experiment")
def export_experiment(body: dict):
    with lock:
        a = source_image(body.get("token"))
        if a is None:
            return error("原图已失效，请重新导入", 404)
        try:
            steps = validate_recipe(body.get("recipe"))
            patch, expired = recipe_reference(body, steps)
            if expired:
                return error("参考图缓存已失效，请重新上传参考图")
            data = make_packet(a, steps, patch)
            return Response(
                data,
                media_type="application/zip",
                headers={
                    "Content-Disposition": 'attachment; filename="opencv-experiment.zip"'
                },
            )
        except ValueError as exc:
            return error(str(exc))
        except cv2.error:
            return error("OpenCV 无法处理此输入，请检查图像尺寸和参数")


def thumbnail(a):
    h, w = a.shape[:2]
    if max(h, w) <= 640:
        return a
    scale = 640 / max(h, w)
    return cv2.resize(
        a,
        (max(1, round(w * scale)), max(1, round(h * scale))),
        interpolation=cv2.INTER_AREA,
    )


def compare_image(body):
    # A single bounded JSON line + original file bytes (no base64 or shared upload cache).
    split = body.find(b"\n", 0, 65537)
    if split < 0:
        raise ValueError("缺少配方或配方超过 64 KiB")
    try:
        config = json.loads(body[:split])
    except (UnicodeError, ValueError, RecursionError) as exc:
        raise ValueError("配方不是有效 JSON") from exc
    if not isinstance(config, dict):
        raise ValueError("对照请求格式无效")
    steps = validate_recipe(config.get("recipe"))
    with lock:
        patch, expired = recipe_reference(config, steps)
        src, _ = decode(body[split + 1 :])
        before = picture(thumbnail(src))
        out, _, _ = pipeline(
            src, steps, template_image=patch, reference_expired=expired
        )
        return {
            "input": before,
            "inputFrame": {"width": src.shape[1], "height": src.shape[0]},
            "image": picture(thumbnail(out)),
            "frame": {"width": out.shape[1], "height": out.shape[0]},
        }


@app.post("/api/compare-image")
async def compare_file(request: Request):
    try:
        return await run_in_threadpool(compare_image, await request.body())
    except ValueError as exc:
        return error(str(exc))
    except (cv2.error, OSError, ArithmeticError):
        return error("无法处理此图片，请检查格式、尺寸和参数")


def stage_image(a):
    """Encode immediately; never retain a full-size pipeline intermediate."""
    h, w = a.shape[:2]
    if max(h, w) > 256:
        scale = 256 / max(h, w)
        a = cv2.resize(
            a,
            (max(1, round(w * scale)), max(1, round(h * scale))),
            interpolation=cv2.INTER_AREA,
        )
    return {"width": w, "height": h, "thumbnail": picture(a)}


@app.post("/api/step-previews")
def step_previews(body: dict):
    with lock:
        a = source_image(body.get("token"))
        if a is None:
            return error("原图已失效，请重新导入", 404)
        try:
            steps = validate_recipe(body.get("recipe"))
        except ValueError as exc:
            return error(str(exc))
        images = [stage_image(a)]
        # Entry zero is the source. A disabled step references the preceding image:
        # no repeated encoding or transfer, even for 16 consecutive disabled steps.
        frames = [0]

        def collect(i, image):
            if steps[i]["enabled"]:
                images.append(stage_image(image))
            frames.append(len(images) - 1)

        warning = None
        patch, expired = recipe_reference(body, steps)
        try:
            pipeline(
                a,
                steps,
                template_image=patch,
                reference_expired=expired,
                observe=collect,
            )
        except ValueError as exc:
            warning = str(exc)
        return JSONResponse({"images": images, "frames": frames, "warning": warning})


@app.post("/api/render")
def render(body: dict):
    with lock:
        try:
            a = source_image(body.get("token"))
            if a is None:
                return error("原图已失效，请重新导入", 404)
            steps = validate_recipe(body.get("recipe"))
            focus = body.get("focus", -1)
            if type(focus) is not int or not -1 <= focus < len(steps):
                return error("所选步骤无效")
            compact = body.get("thumbnail", False)
            if type(compact) is not bool:
                return error("缩略图参数无效")
            # A scan supplies its varied step separately: focus controls the
            # optional stepCode/mask response and ordinary thumbnails omit it.
            # An absent/ambiguous hint leaves the old uncached path untouched.
            scan_focus = body.get("scanFocus")
            scan = (
                compact
                and body.get("preview", -1) == -1
                and focus == -1
                and type(scan_focus) is int
                and 0 < scan_focus < len(steps)
            )
            start = perf_counter()
            patch, expired = recipe_reference(body, steps)
            capture = {}
            out, details, warning = pipeline(
                a,
                steps,
                body.get("preview", -1),
                patch,
                reference_expired=expired,
                capture=capture
                if not compact and focus >= 0 and steps[focus]["op"] in MASK_KEYS
                else None,
                # An uploaded/expired token not used by the recipe does not
                # affect single-image pixels or its cache key. recipe_reference
                # has not touched its LRU; actual/missing external references,
                # disabled steps and masks still cannot use a cached plan.
                preview_cache=preview_cache
                if (not compact or scan) and patch is None and not expired
                else None,
                source_token=body.get("token"),
                focus=scan_focus if scan else focus,
            )
            ms = round((perf_counter() - start) * 1000, 2)
            shown = body.get("preview", -1)
            subset = steps if shown == -1 else steps[: shown + 1]
            frame = {
                "width": out.shape[1],
                "height": out.shape[0],
                "channels": 1 if out.ndim == 2 else out.shape[2],
            }
            if compact:
                out = thumbnail(out)
            full = script(steps) if not warning else None
            return JSONResponse(
                {
                    "image": picture(out),
                    "mask": picture(capture["mask"]) if capture else None,
                    "frame": frame,
                    "previewCode": script(subset) if len(subset) < len(steps) else None,
                    "stepCode": script([steps[focus]])
                    if focus >= 0 and focus < len(details) and steps[focus]["enabled"]
                    else None,
                    "ms": ms,
                    "code": full,
                    "details": details,
                    "warning": warning,
                }
            )
        except ValueError as exc:
            return error(str(exc))
        except cv2.error:
            return error("OpenCV 无法处理此输入，请检查图像尺寸和参数")


app.mount("/recipes", StaticFiles(directory=Path(__file__).parent / "recipes"))
app.mount("/", StaticFiles(directory=Path(__file__).parent / "static", html=True))

if __name__ == "__main__":
    import uvicorn

    uvicorn.run(app, host="127.0.0.1", port=8765, proxy_headers=False)
