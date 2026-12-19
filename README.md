# مولد تصویر هوش مصنوعی

رابط Gradio برای تولید تصویر با Cloudflare Workers AI از طریق Worker اختصاصی.

## نصب وابستگی‌ها

```powershell
py -m pip install -r requirements.txt
```

## تنظیم توکن

در همان پنجره PowerShell که برنامه را اجرا می‌کنی:

```powershell
$env:RELAY_TOKEN = "YOUR_RELAY_TOKEN"
```

مقدار `YOUR_RELAY_TOKEN` باید دقیقاً با Secret با نام `RELAY_TOKEN` در Cloudflare Worker یکسان باشد. توکن را در GitHub یا داخل کد قرار نده.

## اجرای برنامه

```powershell
py app.py
```

سپس مرورگر را در این آدرس باز کن:

http://127.0.0.1:7860

آدرس Worker به‌صورت پیش‌فرض در برنامه تنظیم شده است. برای تغییر آن می‌توانی متغیر محیطی `WORKER_URL` را تنظیم کنی.
