"""
مولد تصویر هوش مصنوعی — Gradio 6 frontend + Cloudflare Workers AI backend.

ساختار فایل:
  1) CONFIG          : تنظیمات از متغیرهای محیطی (سمت سرور)
  2) BACKEND         : ارتباط با ریلهٔ Cloudflare Worker (بدون هیچ کد Gradio)
  3) FRONTEND        : رابط Gradio، استایل و رویدادها

هیچ مدلی به‌صورت محلی اجرا نمی‌شود و هیچ تصویر جایگزینی نمایش داده نمی‌شود.
"""

from __future__ import annotations

import base64
import binascii
import io
import os
import random
import re
import time
import uuid
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from pathlib import Path

import gradio as gr
import httpx
from PIL import Image, UnidentifiedImageError

# =============================================================================
# 1) CONFIG  —  همهٔ مقادیر از متغیرهای محیطی خوانده می‌شوند
# =============================================================================
#
# حالت A (پیشنهادی): ریلهٔ Cloudflare Worker شما
#   WORKER_URL         آدرس کامل Worker، مثلاً https://my-relay.example.workers.dev
#   WORKER_AUTH_TOKEN  (اختیاری) اگر Worker شما توکن می‌خواهد؛ به‌صورت Bearer ارسال می‌شود
#
#   >>> فرمت درخواست/پاسخ مورد انتظار ریله در README.md توضیح داده شده است. <<<
#   >>> اگر فرمت ریلهٔ شما فرق دارد، فقط تابع _call_relay را تغییر دهید.   <<<
#
# حالت B: فراخوانی مستقیم API رسمی Cloudflare (بدون Worker)
#   CF_ACCOUNT_ID, CF_API_TOKEN
#
WORKER_URL = os.getenv("WORKER_URL", "").strip()
WORKER_AUTH_TOKEN = os.getenv("WORKER_AUTH_TOKEN", "").strip()
CF_ACCOUNT_ID = os.getenv("CF_ACCOUNT_ID", "").strip()
CF_API_TOKEN = os.getenv("CF_API_TOKEN", "").strip()

MODEL_ID = "@cf/black-forest-labs/flux-1-schnell"
REQUEST_TIMEOUT = float(os.getenv("REQUEST_TIMEOUT", "90"))  # ثانیه
STEPS = int(os.getenv("STEPS", "4"))  # flux-1-schnell: حداکثر 8
MAX_PROMPT_CHARS = 2000
MAX_IMAGES_IN_SESSION = 40

OUTPUT_DIR = Path(os.getenv("OUTPUT_DIR", "generated_images")).resolve()
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

ASPECT_RATIOS: dict[str, tuple[int, int]] = {
    "1:1": (1024, 1024),
    "16:9": (1024, 576),
    "9:16": (576, 1024),
    "4:3": (1024, 768),
}


# =============================================================================
# 2) BACKEND  —  تولید تصویر در ابر (مستقل از Gradio)
# =============================================================================
class BackendError(Exception):
    """خطایی با پیام فارسی که مستقیم به کاربر نمایش داده می‌شود."""


@dataclass(frozen=True)
class GenerationRequest:
    prompt: str
    ratio: str
    seed: int


def backend_mode() -> str | None:
    if WORKER_URL:
        return "relay"
    if CF_ACCOUNT_ID and CF_API_TOKEN:
        return "direct"
    return None


def _extract_image_bytes(response: httpx.Response) -> bytes:
    """پاسخ را به بایت‌های تصویر تبدیل می‌کند؛ هر فرمت نامعتبر خطا می‌دهد."""
    ctype = response.headers.get("content-type", "").lower()
    if ctype.startswith("image/"):
        return response.content

    try:
        data = response.json()
    except ValueError as exc:
        raise BackendError("پاسخ سرور قابل خواندن نبود (JSON معتبر نیست).") from exc

    if isinstance(data, dict) and data.get("success") is False:
        errors = data.get("errors") or data.get("error") or ""
        raise BackendError(f"سرویس خطا برگرداند: {str(errors)[:200]}")

    b64 = None
    if isinstance(data, dict):
        b64 = data.get("image")
        if b64 is None and isinstance(data.get("result"), dict):
            b64 = data["result"].get("image")
    if not isinstance(b64, str) or not b64:
        raise BackendError("پاسخ سرور شامل تصویر نبود.")

    b64 = re.sub(r"^data:image/[a-zA-Z+]+;base64,", "", b64)
    try:
        return base64.b64decode(b64, validate=False)
    except (binascii.Error, ValueError) as exc:
        raise BackendError("دادهٔ تصویر دریافتی خراب است.") from exc


def _fit_to_ratio_and_png(raw: bytes, size: tuple[int, int]) -> bytes:
    """اعتبارسنجی تصویر، برش مرکزی به نسبت انتخابی (اگر مدل نسبت را رعایت نکرده) و ذخیره به PNG."""
    try:
        img = Image.open(io.BytesIO(raw))
        img.load()
    except (UnidentifiedImageError, OSError) as exc:
        raise BackendError("فایل دریافتی یک تصویر معتبر نیست.") from exc

    img = img.convert("RGB")
    target_w, target_h = size
    target_ratio = target_w / target_h
    w, h = img.size
    if abs((w / h) - target_ratio) > 0.02:
        if (w / h) > target_ratio:
            new_w = int(h * target_ratio)
            left = (w - new_w) // 2
            img = img.crop((left, 0, left + new_w, h))
        else:
            new_h = int(w / target_ratio)
            top = (h - new_h) // 2
            img = img.crop((0, top, w, top + new_h))

    out = io.BytesIO()
    img.save(out, format="PNG", optimize=True)
    return out.getvalue()


def _call_relay(client: httpx.Client, req: GenerationRequest, size: tuple[int, int]) -> httpx.Response:
    """
    قرارداد ریلهٔ Worker (قابل تغییر مطابق Worker شما):
      POST {WORKER_URL}
      Content-Type: application/json
      Authorization: Bearer <WORKER_AUTH_TOKEN>   (فقط اگر تنظیم شده باشد)
      Body: {"prompt": str, "steps": int, "width": int, "height": int, "seed": int}
    """
    headers = {"Content-Type": "application/json"}
    if WORKER_AUTH_TOKEN:
        headers["Authorization"] = f"Bearer {WORKER_AUTH_TOKEN}"
    payload = {
        "prompt": req.prompt,
        "steps": STEPS,
        "width": size[0],
        "height": size[1],
        "seed": req.seed,
    }
    return client.post(WORKER_URL, json=payload, headers=headers)


def _call_direct(client: httpx.Client, req: GenerationRequest, size: tuple[int, int]) -> httpx.Response:
    """API رسمی Cloudflare Workers AI (فقط prompt و steps ارسال می‌شود؛ نسبت با برش اعمال می‌شود)."""
    url = f"https://api.cloudflare.com/client/v4/accounts/{CF_ACCOUNT_ID}/ai/run/{MODEL_ID}"
    headers = {"Authorization": f"Bearer {CF_API_TOKEN}"}
    return client.post(url, json={"prompt": req.prompt, "steps": STEPS}, headers=headers)


def generate_image(req: GenerationRequest) -> Path:
    """تصویر را تولید و به‌صورت PNG ذخیره می‌کند. در هر خطا BackendError می‌دهد."""
    mode = backend_mode()
    if mode is None:
        raise BackendError(
            "اتصال به سرویس تولید تصویر تنظیم نشده است. "
            "متغیر محیطی WORKER_URL (یا CF_ACCOUNT_ID و CF_API_TOKEN) را تعریف کنید."
        )

    size = ASPECT_RATIOS[req.ratio]
    timeout = httpx.Timeout(REQUEST_TIMEOUT, connect=10.0)

    try:
        with httpx.Client(timeout=timeout, follow_redirects=True) as client:
            resp = _call_relay(client, req, size) if mode == "relay" else _call_direct(client, req, size)
    except httpx.TimeoutException as exc:
        raise BackendError(f"زمان انتظار ({int(REQUEST_TIMEOUT)} ثانیه) به پایان رسید. دوباره تلاش کنید.") from exc
    except httpx.ConnectError as exc:
        raise BackendError("اتصال به سرور برقرار نشد. اینترنت یا آدرس Worker را بررسی کنید.") from exc
    except httpx.HTTPError as exc:
        raise BackendError("خطای شبکه هنگام ارتباط با سرور رخ داد.") from exc

    code = resp.status_code
    if code == 429:
        raise BackendError("تعداد درخواست‌ها زیاد است (محدودیت نرخ). کمی صبر کنید و دوباره تلاش کنید.")
    if code in (401, 403):
        raise BackendError("دسترسی رد شد. توکن سمت سرور نادرست یا منقضی است.")
    if code == 404:
        raise BackendError("آدرس سرویس پیدا نشد (404). WORKER_URL را بررسی کنید.")
    if code in (502, 503, 504):
        raise BackendError("سرویس موقتاً در دسترس نیست. چند لحظه بعد دوباره تلاش کنید.")
    if code >= 400:
        raise BackendError(f"سرور خطا برگرداند (کد {code}).")

    png = _fit_to_ratio_and_png(_extract_image_bytes(resp), size)
    path = OUTPUT_DIR / f"img_{int(time.time())}_{uuid.uuid4().hex[:8]}.png"
    path.write_bytes(png)
    return path


# =============================================================================
# 3) FRONTEND  —  Gradio 6
# =============================================================================
CSS = """
@import url('https://fonts.googleapis.com/css2?family=Vazirmatn:wght@300;400;600;800&display=swap');

:root { --violet:#8b5cf6; --blue:#38bdf8; --bg:#0a0a16; }
.gradio-container, .gradio-container * { font-family:'Vazirmatn','Tahoma',sans-serif !important; }
.gradio-container {
  direction: rtl; max-width: 1200px !important; margin: auto;
  background:
    radial-gradient(900px 500px at 85% -10%, rgba(139,92,246,.28), transparent 60%),
    radial-gradient(800px 500px at 0% 10%, rgba(56,189,248,.20), transparent 60%),
    var(--bg) !important;
}
body { background: var(--bg) !important; }
.hero { text-align:center; padding: 28px 8px 10px; }
.hero h1 {
  font-size: clamp(1.8rem, 4vw, 2.8rem); font-weight: 800; margin: 0 0 8px;
  background: linear-gradient(90deg, var(--violet), var(--blue));
  -webkit-background-clip: text; background-clip: text; color: transparent;
}
.hero p { color:#a5a8c4; margin:0; }
.glass {
  background: rgba(255,255,255,.05) !important;
  border: 1px solid rgba(255,255,255,.12) !important;
  border-radius: 20px !important;
  backdrop-filter: blur(16px); -webkit-backdrop-filter: blur(16px);
  box-shadow: 0 10px 40px rgba(0,0,0,.35);
  padding: 16px !important;
  transition: border-color .25s ease, transform .25s ease;
}
.glass:hover { border-color: rgba(139,92,246,.5) !important; }
textarea, input { direction: rtl; text-align: right; }
#prompt textarea { font-size: 1.05rem; line-height: 1.8; }
button { transition: transform .15s ease, box-shadow .25s ease, filter .25s ease !important; }
button:hover { transform: translateY(-1px); }
#gen-btn {
  background: linear-gradient(90deg, var(--violet), var(--blue)) !important;
  color:#fff !important; border:none !important; font-weight:800; font-size:1.05rem;
  box-shadow: 0 8px 30px rgba(139,92,246,.45);
}
#gen-btn:hover { filter: brightness(1.12); box-shadow: 0 10px 38px rgba(56,189,248,.5); }
.status { padding:10px 14px; border-radius:14px; font-size:.95rem; line-height:1.7; }
.status.idle  { background:rgba(255,255,255,.04); color:#a5a8c4; }
.status.busy  { background:rgba(139,92,246,.15); color:#d8ccff; border:1px solid rgba(139,92,246,.4); }
.status.ok    { background:rgba(34,197,94,.12);  color:#9af0b9; border:1px solid rgba(34,197,94,.35); }
.status.err   { background:rgba(239,68,68,.12);  color:#ffb3b3; border:1px solid rgba(239,68,68,.4); }
.bar { height:6px; border-radius:6px; margin-top:8px; overflow:hidden; background:rgba(255,255,255,.08); }
.bar > i { display:block; height:100%; width:40%;
  background: linear-gradient(90deg, var(--violet), var(--blue));
  animation: slide 1.2s ease-in-out infinite; }
@keyframes slide { 0%{margin-right:-40%} 100%{margin-right:100%} }
footer { display:none !important; }
@media (max-width: 768px) {
  .glass { padding: 12px !important; border-radius: 16px !important; }
  .hero { padding-top: 18px; }
}
"""

THEME = gr.themes.Base(
    primary_hue="violet",
    secondary_hue="sky",
    neutral_hue="slate",
).set(
    body_background_fill="#0a0a16",
    body_text_color="#e8e9f7",
    block_background_fill="transparent",
    input_background_fill="rgba(255,255,255,.06)",
    input_border_color="rgba(255,255,255,.15)",
    button_secondary_background_fill="rgba(255,255,255,.08)",
    button_secondary_text_color="#e8e9f7",
)


def status_html(kind: str, text: str, busy: bool = False) -> str:
    bar = '<div class="bar"><i></i></div>' if busy else ""
    return f'<div class="status {kind}">{text}{bar}</div>'


def fa_digits(value: str) -> str:
    return value.translate(str.maketrans("0123456789", "۰۱۲۳۴۵۶۷۸۹"))


def _run(prompt: str, ratio: str, images: list[str], seed: int | None):
    """مولّد مشترک بین «تولید» و «تولید دوباره». خروجی: gallery, state, status, download, last_params."""
    images = list(images or [])
    prompt = (prompt or "").strip()
    last = {"prompt": prompt, "ratio": ratio}
    no_dl = gr.DownloadButton(value=None, interactive=False)

    if not prompt:
        yield images, images, status_html("err", "لطفاً ابتدا توضیح تصویر را بنویسید."), no_dl, last
        return
    if len(prompt) > MAX_PROMPT_CHARS:
        yield images, images, status_html("err", f"متن بیش از حد طولانی است (حداکثر {fa_digits(str(MAX_PROMPT_CHARS))} کاراکتر)."), no_dl, last
        return
    if ratio not in ASPECT_RATIOS:
        yield images, images, status_html("err", "نسبت تصویر نامعتبر است."), no_dl, last
        return

    seed = seed if seed is not None else random.randint(0, 2**31 - 1)
    req = GenerationRequest(prompt=prompt, ratio=ratio, seed=seed)

    start = time.monotonic()
    with ThreadPoolExecutor(max_workers=1) as pool:
        future = pool.submit(generate_image, req)
        while not future.done():
            elapsed = fa_digits(f"{time.monotonic() - start:.1f}")
            yield images, images, status_html("busy", f"در حال تولید تصویر… {elapsed} ثانیه", busy=True), no_dl, last
            time.sleep(0.4)
        try:
            path = future.result()
        except BackendError as exc:
            elapsed = fa_digits(f"{time.monotonic() - start:.1f}")
            yield images, images, status_html("err", f"❌ {exc} (پس از {elapsed} ثانیه)"), no_dl, last
            return
        except Exception:  # خطای پیش‌بینی‌نشده؛ هرگز تصویر جعلی نشان نمی‌دهیم
            yield images, images, status_html("err", "❌ خطای غیرمنتظره‌ای رخ داد. دوباره تلاش کنید."), no_dl, last
            return

    images = ([str(path)] + images)[:MAX_IMAGES_IN_SESSION]
    elapsed = fa_digits(f"{time.monotonic() - start:.1f}")
    yield (
        images,
        images,
        status_html("ok", f"✅ تصویر در {elapsed} ثانیه ساخته شد."),
        gr.DownloadButton(value=str(path), interactive=True),
        last,
    )


def on_generate(prompt, ratio, images):
    yield from _run(prompt, ratio, images, seed=None)


def on_regenerate(last, prompt, ratio, images):
    if last and last.get("prompt"):
        prompt, ratio = last["prompt"], last["ratio"]
    yield from _run(prompt, ratio, images, seed=None)


def on_select(evt: gr.SelectData, images):
    if images and 0 <= evt.index < len(images):
        return gr.DownloadButton(value=images[evt.index], interactive=True)
    return gr.DownloadButton(value=None, interactive=False)


def initial_status() -> str:
    if backend_mode() is None:
        return status_html(
            "err",
            "⚠️ اتصال به سرویس تنظیم نشده است. متغیر محیطی <code>WORKER_URL</code> را تعریف کنید (راهنما در README.md).",
        )
    return status_html("idle", "آماده تولید تصویر. توضیح خود را بنویسید.")


def build_ui() -> gr.Blocks:
    with gr.Blocks(title="مولد تصویر هوش مصنوعی") as demo:
        gr.HTML(
            '<div class="hero"><h1>✦ مولد تصویر هوش مصنوعی</h1>'
            "<p>هر تصویری را که تصور می‌کنید توصیف کنید — تولید ابری با FLUX.1 schnell</p></div>"
        )

        images_state = gr.State([])
        last_state = gr.State({})

        with gr.Row(equal_height=False):
            with gr.Column(scale=5, elem_classes="glass"):
                prompt = gr.Textbox(
                    label="توضیح تصویر",
                    placeholder="مثلاً: یک گربهٔ فضانورد روی ماه، سبک نقاشی دیجیتال، نور نئونی…  (فارسی یا English)",
                    lines=6,
                    max_lines=12,
                    rtl=True,
                    elem_id="prompt",
                )
                ratio = gr.Radio(
                    choices=list(ASPECT_RATIOS.keys()),
                    value="1:1",
                    label="نسبت تصویر",
                )
                with gr.Row():
                    gen_btn = gr.Button("✦ تولید تصویر", variant="primary", elem_id="gen-btn", scale=3)
                    regen_btn = gr.Button("🔄 تولید دوباره", scale=2)
                    clear_btn = gr.Button("🗑️ پاک کردن", scale=1)
                status = gr.HTML(initial_status())

            with gr.Column(scale=7, elem_classes="glass"):
                gallery = gr.Gallery(
                    label="گالری تصاویر (این نشست)",
                    columns=2,
                    height=520,
                    object_fit="contain",
                    interactive=False,
                    preview=False,
                )
                download = gr.DownloadButton("⬇️ دانلود PNG تصویر انتخاب‌شده", value=None, interactive=False)

        outputs = [gallery, images_state, status, download, last_state]
        gen_btn.click(on_generate, [prompt, ratio, images_state], outputs, concurrency_limit=2)
        prompt.submit(on_generate, [prompt, ratio, images_state], outputs, concurrency_limit=2)
        regen_btn.click(on_regenerate, [last_state, prompt, ratio, images_state], outputs, concurrency_limit=2)
        clear_btn.click(lambda: "", None, prompt)
        gallery.select(on_select, images_state, download)

    return demo


def main() -> None:
    demo = build_ui()
    demo.queue(max_size=8)
    demo.launch(
        server_name=os.getenv("HOST", "127.0.0.1"),
        server_port=int(os.getenv("PORT", "7860")),
        css=CSS,
        theme=THEME,
        allowed_paths=[str(OUTPUT_DIR)],
    )


if __name__ == "__main__":
    main()
