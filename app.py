import base64
import json
import mimetypes
import secrets
import threading
from collections import OrderedDict
from pathlib import Path
from time import perf_counter

import cv2
from fastapi import FastAPI, Request
from fastapi.responses import JSONResponse
from fastapi.staticfiles import StaticFiles
from starlette.concurrency import run_in_threadpool
from starlette.middleware.trustedhost import TrustedHostMiddleware

from engine import calls_for, implementation, pipeline, script, validate_recipe
from gallery import CATALOG, demo_refs, render_card
from operators import ATLAS_KEYS, EXTRA_KEYS, MASK_KEYS, OPS, PAIR_KEYS, SHAPE_KEYS
from runtime import MAX_BYTES, decode, png
from sample import DEMOS

# Windows may register .js as text/plain, which nosniff blocks in browsers.
mimetypes.add_type("text/javascript", ".js")

app = FastAPI(docs_url=None, redoc_url=None, openapi_url=None)
app.add_middleware(TrustedHostMiddleware, allowed_hosts=["localhost", "127.0.0.1"])
cache = OrderedDict()
templates = OrderedDict()
lock = threading.Lock()
samples = {k: build() for k, (_, build) in DEMOS.items()}
sample = samples["sample"]
references = demo_refs(samples)


def error(msg, code=400):
    return JSONResponse({"error": msg}, status_code=code)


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
        store = templates if is_template else cache
        store[token] = a
        if len(store) > (2 if is_template else 4):
            store.popitem(last=False)
        return JSONResponse({"token": token, "image": picture(a), "note": note})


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
    store = templates if body.get("kind") == "template" else cache
    with lock:
        if store is templates and type(key) is str and key in references:
            return JSONResponse({"token": key, "image": picture(references[key][1])})
        if type(key) is str and key in samples and store is cache:
            return JSONResponse({"token": key, "image": picture(samples[key])})
        if type(key) is not str or key not in store:
            return error("图片缓存已失效，请重新上传", 404)
        return JSONResponse({"token": key, "image": picture(store[key])})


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


def reference_image(ref):
    if type(ref) is not str:
        return None
    return references[ref][1] if ref in references else templates.get(ref)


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
        patch = reference_image(config.get("template"))
        src, _ = decode(body[split + 1 :])
        before = picture(thumbnail(src))
        out, _, _ = pipeline(src, steps, template_image=patch)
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


@app.post("/api/render")
def render(body: dict):
    with lock:
        try:
            token = body.get("token")
            if type(token) is not str or (token not in samples and token not in cache):
                return error("原图已失效，请重新导入", 404)
            a = samples[token] if token in samples else cache[token]
            steps = validate_recipe(body.get("recipe"))
            focus = body.get("focus", -1)
            if type(focus) is not int or not -1 <= focus < len(steps):
                return error("所选步骤无效")
            compact = body.get("thumbnail", False)
            if type(compact) is not bool:
                return error("缩略图参数无效")
            start = perf_counter()
            patch = reference_image(body.get("template"))
            capture = {}
            out, details, warning = pipeline(
                a,
                steps,
                body.get("preview", -1),
                patch,
                capture=capture if not compact else None,
                focus=focus,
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
