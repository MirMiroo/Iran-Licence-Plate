import os
import urllib.request
import zipfile

# لینک‌های دانلود فایل‌های زیپ را از گیت‌هاب خود جایگزین کنید
# پس از ساخت یک Release در گیت‌هاب، لینک مستقیم فایل‌ها را در اینجا قرار دهید
ASSETS = {
    "datasets.zip": "https://github.com/MirMiroo/Iran-Licence-Plate/releases/download/1.0.0/datasets.zip",
    "runs.zip": "https://github.com/MirMiroo/Iran-Licence-Plate/releases/download/1.0.0/runs.zip"
}

def download_file(url, filename):
    print(f"[*] در حال دانلود {filename} از {url} ...")
    try:
        urllib.request.urlretrieve(url, filename)
        print(f"[+] دانلود {filename} با موفقیت انجام شد.")
    except Exception as e:
        print(f"[-] خطا در دانلود {filename}: {e}")
        return False
    return True

def extract_zip(filename, extract_to="."):
    print(f"[*] در حال استخراج {filename} ...")
    try:
        with zipfile.ZipFile(filename, 'r') as zip_ref:
            zip_ref.extractall(extract_to)
        print(f"[+] استخراج {filename} با موفقیت انجام شد.")
    except Exception as e:
        print(f"[-] خطا در استخراج {filename}: {e}")
        return False
    return True

def main():
    print("=== شروع فرآیند دانلود و آماده‌سازی فایل‌های حجیم پروژه ===")
    
    for filename, url in ASSETS.items():
        if not os.path.exists(filename):
            success = download_file(url, filename)
            if not success:
                print("عملیات متوقف شد.")
                return
        else:
            print(f"[*] فایل {filename} از قبل وجود دارد، نیازی به دانلود مجدد نیست.")
            
        # استخراج فایل زیپ در پوشه فعلی
        extract_zip(filename)
        
        # اختیاری: می‌توانید فایل زیپ را بعد از استخراج پاک کنید تا فضا اشغال نکند
        # os.remove(filename)

    print("\n[+] عملیات با موفقیت به پایان رسید! پوشه‌های datasets و runs آماده هستند.")

if __name__ == "__main__":
    main()
