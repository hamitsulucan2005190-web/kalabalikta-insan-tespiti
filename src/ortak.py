# ===================================================================
# ORTAK YARDIMCI KOD — üç notebook'ta da birebir aynıdır. DEĞİŞTİRMEYİN.
# Ne yapar? Veriyi indirir, CrowdHuman etiketlerini COCO biçimine çevirir,
# eğitim/doğrulama/test ayrımını yapar, mAP hesaplar, NMS / Soft-NMS uygular.
# ===================================================================
import os, sys, io, json, time, math, random, hashlib, zipfile, shutil, platform, csv, contextlib
from pathlib import Path
from collections import defaultdict
import numpy as np
import torch
import torchvision
from PIL import Image

SEED = 42                      # tüm rastgelelik bu tohumdan gelir (tekrarlanabilirlik)
HF_REPO = "ShantyCam/crowdhuman"  # CrowdHuman'ın Hugging Face kopyası (orijinal dosyalar)
VAL_GORUNTU = 1000             # train'den ayrılan DOĞRULAMA görüntü sayısı (yaklaşık)
KISA_KENAR, UZUN_KENAR = 640, 1066   # tüm modeller için AYNI girdi boyutu
IGNORE = -1                    # "yok say" bölgelerinin etiketi
MAX_DET = 300                  # görüntü başına en fazla tespit (iki modelde de aynı)
SMOKE = os.environ.get("CH_SMOKE") == "1"   # yalnızca kod testi için küçük mod

def tohum_ayarla(seed=SEED):
    random.seed(seed); np.random.seed(seed); torch.manual_seed(seed)
    if torch.cuda.is_available(): torch.cuda.manual_seed_all(seed)

def dizinler():
    kaggle = Path("/kaggle/working").exists()
    work = Path("/kaggle/working") if kaggle else Path(os.environ.get("CALISMA", "calisma")).resolve()
    data = Path(os.environ.get("CH_DATA", "/tmp/crowdhuman" if kaggle else str(work / "veri")))
    work.mkdir(parents=True, exist_ok=True); data.mkdir(parents=True, exist_ok=True)
    return work, data

def ortam_bilgisi():
    b = {"python": platform.python_version(), "isletim_sistemi": platform.platform(),
         "torch": torch.__version__, "torchvision": torchvision.__version__,
         "cuda": torch.version.cuda, "cudnn": torch.backends.cudnn.version() if torch.cuda.is_available() else None,
         "cpu_sayisi": os.cpu_count()}
    try:
        import transformers; b["transformers"] = transformers.__version__
    except Exception: pass
    try:
        import pycocotools; b["pycocotools"] = getattr(pycocotools, "__version__", "kurulu")
    except Exception: pass
    if torch.cuda.is_available():
        p = torch.cuda.get_device_properties(0)
        b["gpu"] = p.name; b["gpu_bellek_GB"] = round(p.total_memory / 1024**3, 1); b["gpu_sayisi"] = torch.cuda.device_count()
    else:
        b["gpu"] = "yok (CPU)"
    return b

# ---------------------------------------------------------------- VERİ
def _bul(kokler, ad):
    for k in kokler:
        if not k.exists(): continue
        for p in k.rglob(ad):
            return p
    return None

def veriyi_getir(data):
    """CrowdHuman dosyalarını bulur; yoksa Hugging Face'ten indirir ve zip'leri açar.
    Döndürür: (annotation_train.odgt yolu, annotation_val.odgt yolu, {ID: görüntü yolu})"""
    kokler = []
    if os.environ.get("CH_SOURCE"): kokler.append(Path(os.environ["CH_SOURCE"]))
    kokler += [Path("/kaggle/input"), data]
    tr, va = _bul(kokler, "annotation_train.odgt"), _bul(kokler, "annotation_val.odgt")
    if tr is None or va is None:
        print("Veri bulunamadı -> Hugging Face'ten indiriliyor (~11 GB, 5-15 dk sürebilir)...")
        free = shutil.disk_usage(data).free / 1024**3
        print(f"Boş disk: {free:.0f} GB")
        from huggingface_hub import hf_hub_download
        raw = data / "raw"; raw.mkdir(exist_ok=True)
        for f in ["annotation_train.odgt", "annotation_val.odgt", "CrowdHuman_train01.zip",
                  "CrowdHuman_train02.zip", "CrowdHuman_train03.zip", "CrowdHuman_val.zip"]:
            bitti = data / (f + ".tamam")
            if bitti.exists(): continue
            t = time.time()
            p = Path(hf_hub_download(HF_REPO, f, repo_type="dataset", local_dir=str(raw)))
            if f.endswith(".zip"):
                with zipfile.ZipFile(p) as z: z.extractall(data / "images")
                p.unlink()
            bitti.touch(); print(f"  {f} hazır ({time.time()-t:.0f} sn)")
        shutil.rmtree(raw / ".cache", ignore_errors=True)
        tr, va = raw / "annotation_train.odgt", raw / "annotation_val.odgt"
    # görüntü dizini: tüm .jpg'ler (Kaggle girdisi zip içeriyorsa açılır)
    kaynak_kok = tr.parent
    for z in list(kaynak_kok.rglob("CrowdHuman_*.zip")):
        bitti = data / (z.name + ".tamam")
        if not bitti.exists():
            print("Açılıyor:", z.name)
            with zipfile.ZipFile(z) as zz: zz.extractall(data / "images")
            bitti.touch()
    indeks = {}
    for kok in {kaynak_kok, data / "images"}:
        if not kok.exists(): continue
        for dp, _, fs in os.walk(kok):
            for f in fs:
                if f.lower().endswith(".jpg"): indeks[f[:-4]] = os.path.join(dp, f)
    print(f"Bulunan görüntü: {len(indeks)} | train etiketi: {tr} | val etiketi: {va}")
    return tr, va, indeks

def odgt_oku(yol):
    with open(yol) as f:
        return [json.loads(l) for l in f if l.strip()]

def grup(id_):
    # CrowdHuman ID'si "273271,c9db000d5146c15" biçimindedir. Virgülden önceki önek bir SAHNE değil,
    # verinin toplandığı PARTİdir (yalnızca 10 farklı değer var ve resmî val de aynı önekleri içerir).
    # Bu yüzden ayrımı önek bazında değil, önek içinde KATMANLI rastgele örnekleme ile yapıyoruz.
    return id_.split(",")[0]

AYRIM_SURUMU = "v2-onek-katmanli-rastgele"

def grup_ayrimi(kayitlar, n_val=VAL_GORUNTU, seed=SEED):
    """Doğrulama = her önekten, o önekin payı kadar rastgele görüntü (toplam ~n_val).
    Böylece doğrulama dağılımı eğitimle aynı kalır. Her görüntü yalnızca bir ayrımdadır."""
    gruplar = defaultdict(list)
    for r in kayitlar: gruplar[grup(r["ID"])].append(r)
    rng = random.Random(seed); n_top = len(kayitlar)
    val, tr = [], []
    for k in sorted(gruplar):
        g = sorted(gruplar[k], key=lambda r: r["ID"]); rng.shuffle(g)
        n = round(n_val * len(g) / n_top)
        val += g[:n]; tr += g[n:]
    return tr, val

def _kesisim(a, b):  # a,b: [x,y,w,h]
    x1, y1 = max(a[0], b[0]), max(a[1], b[1])
    x2, y2 = min(a[0]+a[2], b[0]+b[2]), min(a[1]+a[3], b[1]+b[3])
    return max(0, x2-x1) * max(0, y2-y1)

def coco_yap(kayitlar, indeks):
    """CrowdHuman (odgt) -> COCO. Tam-beden kutusu (fbox) kullanılır, görüntü sınırına kırpılır.
    'mask' etiketli bölgeler ve ignore=1 kişiler iscrowd=1 olur (değerlendirmede yok sayılır)."""
    images, anns, eksik = [], [], 0
    for r in kayitlar:
        if r["ID"] not in indeks: eksik += 1; continue
        with Image.open(indeks[r["ID"]]) as im: W, H = im.size
        iid = len(images) + 1
        images.append({"id": iid, "file_name": r["ID"] + ".jpg", "ch_id": r["ID"], "width": W, "height": H})
        for g in r.get("gtboxes", []):
            x, y, w, h = g["fbox"]
            ign = g.get("tag") != "person" or g.get("extra", {}).get("ignore", 0) == 1
            x1, y1, x2, y2 = max(0, x), max(0, y), min(W, x+w), min(H, y+h)
            if x2-x1 < 1 or y2-y1 < 1: continue
            vis = 1.0
            if g.get("vbox") and w*h > 0: vis = min(1.0, _kesisim(g["vbox"], g["fbox"]) / (w*h))
            anns.append({"id": len(anns)+1, "image_id": iid, "category_id": 1,
                         "bbox": [x1, y1, x2-x1, y2-y1], "area": (x2-x1)*(y2-y1),
                         "iscrowd": int(ign), "vis": round(vis, 3), "tam_boy": h})
    if eksik: print(f"UYARI: görüntüsü bulunamayan {eksik} kayıt atlandı")
    return {"images": images, "annotations": anns, "categories": [{"id": 1, "name": "person"}]}

def ayrimlari_hazirla(work, data):
    """train.json / val.json / test.json üretir (resmî val = TEST). Her oturumda aynı sonucu verir."""
    ann_dir = work / "ann"; ann_dir.mkdir(exist_ok=True)
    tr_yol, va_yol, indeks = veriyi_getir(data)
    surum = ann_dir / "AYRIM_SURUMU.txt"
    if surum.exists() and surum.read_text() == AYRIM_SURUMU and all((ann_dir / f"{s}.json").exists() for s in ["train", "val", "test"]):
        print("COCO etiketleri zaten var, yeniden kullanılıyor.")
    else:
        tr_all, te = odgt_oku(tr_yol), odgt_oku(va_yol)
        tr, va = grup_ayrimi(tr_all, n_val=15 if SMOKE else VAL_GORUNTU)
        if SMOKE: tr, va, te = tr[:8], va[:4], te[:4]
        for ad, k in [("train", tr), ("val", va), ("test", te)]:
            with open(ann_dir / f"{ad}.json", "w") as f: json.dump(coco_yap(k, indeks), f)
        with open(ann_dir / "ayrim_manifesti.csv", "w", newline="") as f:
            w = csv.writer(f); w.writerow(["ayrim", "crowdhuman_id", "grup"])
            for ad, k in [("egitim", tr), ("dogrulama", va), ("test", te)]:
                for r in k: w.writerow([ad, r["ID"], grup(r["ID"])])
        surum.write_text(AYRIM_SURUMU)
    ozet = {}
    for s in ["train", "val", "test"]:
        d = json.load(open(ann_dir / f"{s}.json"))
        ids = sorted(i["ch_id"] for i in d["images"])
        ozet[s] = {"goruntu": len(d["images"]), "grup": len({grup(i) for i in ids}),
                   "kisi": sum(1 for a in d["annotations"] if not a["iscrowd"]),
                   "yok_say": sum(1 for a in d["annotations"] if a["iscrowd"]),
                   "parmak_izi": hashlib.md5("|".join(ids).encode()).hexdigest()[:10]}
    ozet["ayrim_surumu"] = AYRIM_SURUMU
    ozet["ortak_goruntu_train_val"] = len({i["ch_id"] for i in json.load(open(ann_dir / "train.json"))["images"]} &
                                          {i["ch_id"] for i in json.load(open(ann_dir / "val.json"))["images"]})
    print(json.dumps(ozet, indent=1, ensure_ascii=False))
    return ann_dir, indeks, ozet

class CrowdDataset(torch.utils.data.Dataset):
    """Görüntüyü okur, kısa kenar 640 / uzun kenar en fazla 1066 olacak şekilde küçültür,
    kutuları aynı oranla ölçekler. Eğitimde %50 yatay çevirme (tek veri artırma)."""
    def __init__(self, coco_json, indeks, egitim=False, yok_say_dahil=False, limit=None):
        d = json.load(open(coco_json))
        self.images = d["images"][:limit] if limit else d["images"]
        self.anns = defaultdict(list)
        for a in d["annotations"]: self.anns[a["image_id"]].append(a)
        self.indeks, self.egitim, self.yok_say_dahil = indeks, egitim, yok_say_dahil
    def __len__(self): return len(self.images)
    def __getitem__(self, i):
        info = self.images[i]
        im = Image.open(self.indeks[info["ch_id"]])
        W, H = im.size
        s = min(KISA_KENAR / min(W, H), UZUN_KENAR / max(W, H))
        nw, nh = max(1, round(W*s)), max(1, round(H*s))
        im.draft("RGB", (nw, nh))
        im = im.convert("RGB").resize((nw, nh), Image.BILINEAR)
        kutular, etiketler = [], []
        for a in self.anns[info["id"]]:
            if a["iscrowd"] and not self.yok_say_dahil: continue
            x, y, w, h = a["bbox"]
            kutular.append([x*s, y*s, (x+w)*s, (y+h)*s]); etiketler.append(IGNORE if a["iscrowd"] else 1)
        b = torch.tensor(kutular, dtype=torch.float32).reshape(-1, 4)
        t = torchvision.transforms.functional.to_tensor(im)
        if self.egitim and random.random() < 0.5:
            t = t.flip(-1); b = torch.stack([nw - b[:, 2], b[:, 1], nw - b[:, 0], b[:, 3]], 1)
        return t, {"boxes": b, "labels": torch.tensor(etiketler, dtype=torch.int64),
                   "image_id": info["id"], "olcek": s}

def topla(batch): return tuple(zip(*batch))

def worker_init(wid):
    s = torch.initial_seed() % 2**32; random.seed(s); np.random.seed(s)

# ---------------------------------------------------------------- DEĞERLENDİRME
def coco_degerlendir(gt_json, tespitler, img_ids=None):
    """mAP50 ve mAP50-95 (COCO protokolü, görüntü başına en fazla 300 tespit).
    iscrowd=1 (yok say) bölgelerine düşen tespitler ceza almaz."""
    from pycocotools.coco import COCO
    from pycocotools.cocoeval import COCOeval
    with contextlib.redirect_stdout(io.StringIO()):
        gt = COCO(str(gt_json))
        if not tespitler:
            return {"mAP50": 0.0, "mAP50_95": 0.0, "mAP75": 0.0, "AP_kucuk": 0.0, "AR300": 0.0}
        dt = gt.loadRes(tespitler)
        E = COCOeval(gt, dt, "bbox"); E.params.maxDets = [1, 10, MAX_DET]
        if img_ids is not None: E.params.imgIds = list(img_ids)
        E.evaluate(); E.accumulate(); E.summarize()
    P, R, T = E.eval["precision"], E.eval["recall"], E.params.iouThrs   # P: [IoU, recall, sınıf, alan, maxDet]
    def ort(x):
        x = x[x > -1]; return round(float(x.mean()), 4) if x.size else -1.0
    t50, t75 = int(np.argmin(abs(T - 0.5))), int(np.argmin(abs(T - 0.75)))
    return {"mAP50": ort(P[t50, :, :, 0, -1]), "mAP50_95": ort(P[:, :, :, 0, -1]), "mAP75": ort(P[t75, :, :, 0, -1]),
            "AP_kucuk": ort(P[:, :, :, 1, -1]), "AR300": ort(R[:, :, 0, -1])}

def coco_bicimine(ham, max_det=MAX_DET):
    """ham: {image_id: (kutular xyxy [N,4], skorlar [N])} -> COCO tespit listesi"""
    out = []
    for iid, (b, s) in ham.items():
        o = np.argsort(-s)[:max_det]
        for k in o:
            x1, y1, x2, y2 = b[k]
            out.append({"image_id": int(iid), "category_id": 1, "score": float(s[k]),
                        "bbox": [float(x1), float(y1), float(x2-x1), float(y2-y1)]})
    return out

def klasik_nms(ham, iou=0.5):
    out = {}
    for iid, (b, s) in ham.items():
        if len(s) == 0: out[iid] = (b, s); continue
        k = torchvision.ops.nms(torch.as_tensor(b), torch.as_tensor(s), iou).numpy()[:MAX_DET]
        out[iid] = (b[k], s[k])
    return out

def soft_nms_tek(b, s, sigma=0.5, esik=0.01):
    """Gaussian Soft-NMS (Bodla vd., 2017): örtüşen kutuyu SİLMEK yerine skorunu
    exp(-IoU^2/sigma) ile düşürür. Kalabalıkta gerçek komşu insanı kurtarmayı amaçlar."""
    b = torch.as_tensor(b, dtype=torch.float32).clone(); s = torch.as_tensor(s, dtype=torch.float32).clone()
    kb, ks = [], []
    while s.numel() and len(ks) < MAX_DET:
        i = int(torch.argmax(s))
        if s[i] < esik: break
        kb.append(b[i].clone()); ks.append(float(s[i]))
        m = torch.ones_like(s, dtype=torch.bool); m[i] = False
        bi = b[i:i+1]; b, s = b[m], s[m]
        if not s.numel(): break
        iou = torchvision.ops.box_iou(bi, b)[0]
        s = s * torch.exp(-(iou ** 2) / sigma)
        k = s >= esik; b, s = b[k], s[k]
    if not ks: return np.zeros((0, 4), np.float32), np.zeros(0, np.float32)
    return torch.stack(kb).numpy(), np.array(ks, np.float32)

def soft_nms(ham, sigma=0.5):
    return {iid: soft_nms_tek(b, s, sigma) if len(s) else (b, s) for iid, (b, s) in ham.items()}

def ham_kaydet(ham, yol):
    np.savez_compressed(yol, **{f"b{k}": v[0].astype(np.float32) for k, v in ham.items()},
                        **{f"s{k}": v[1].astype(np.float32) for k, v in ham.items()})

def ham_yukle(yol):
    z = np.load(yol); ids = sorted({int(k[1:]) for k in z.files})
    return {i: (z[f"b{i}"], z[f"s{i}"]) for i in ids}

# ---------------------------------------------------------------- KAYIT
def sonuc_ekle(work, satir):
    """Her ölçümü sonuclar.csv'ye bir satır olarak ekler (deney kaydı)."""
    yol = work / "sonuclar.csv"; yeni = not yol.exists()
    alanlar = ["deney", "model", "aciklama", "ayrim", "nms", "mAP50", "mAP50_95", "mAP75", "AP_kucuk", "AR300",
               "parametre_M", "gecikme_ms_b1", "gpu_bellek_cikarim_MB", "gpu_bellek_egitim_MB",
               "egitim_dk", "epoch", "tohum", "cihaz", "zaman"]
    satir = {**{k: "" for k in alanlar}, **satir, "zaman": time.strftime("%Y-%m-%d %H:%M")}
    with open(yol, "a", newline="") as f:
        w = csv.DictWriter(f, fieldnames=alanlar, extrasaction="ignore")
        if yeni: w.writeheader()
        w.writerow(satir)
    print("KAYIT:", {k: satir[k] for k in ["deney", "ayrim", "nms", "mAP50", "mAP50_95"]})

def egri_ciz(log_csv, png, baslik):
    import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
    rows = list(csv.DictReader(open(log_csv)))
    if not rows: return
    ep = [int(r["epoch"]) for r in rows]
    fig, ax = plt.subplots(1, 2, figsize=(10, 3.5))
    ax[0].plot(ep, [float(r["egitim_kaybi"]) for r in rows], "o-"); ax[0].set_title("Eğitim kaybı (↓)"); ax[0].set_xlabel("epoch")
    ax[1].plot(ep, [float(r["val_mAP50"]) for r in rows], "o-", label="mAP50")
    ax[1].plot(ep, [float(r["val_mAP50_95"]) for r in rows], "s-", label="mAP50-95")
    ax[1].set_title("Doğrulama mAP (↑)"); ax[1].set_xlabel("epoch"); ax[1].legend()
    fig.suptitle(baslik); fig.tight_layout(); fig.savefig(png, dpi=150); plt.close(fig)

def cihaz():
    return torch.device("cuda" if torch.cuda.is_available() else "cpu")

def cosine_warmup(opt, toplam, warmup):
    def f(it):
        if it < warmup: return 0.001 + 0.999 * it / max(1, warmup)
        p = (it - warmup) / max(1, toplam - warmup)
        return 0.01 + 0.99 * 0.5 * (1 + math.cos(math.pi * min(1.0, p)))
    return torch.optim.lr_scheduler.LambdaLR(opt, f)
