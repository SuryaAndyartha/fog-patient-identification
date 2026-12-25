#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
label_patient.py - Alat bantu pelabelan manual identitas pasien (Tahap 1, FOG Parkinson)

Untuk setiap video, alat ini mengambil N cuplikan frame pada waktu tetap
    t_k = k * T / (N + 1),  k = 1..N
dibulatkan ke kelipatan --stride (default 2, supaya sama dengan frame yang
diproses deteksi di Tahap 2). Labeler lalu menandai kotak mana yang pasien.

Dua mode (otomatis):
  * Dengan cache deteksi (--det-cache): kotak hasil deteksi ditampilkan dan
    labeler cukup mengklik kotak pasien (atau menekan angka 1-9).
  * Tanpa cache: labeler menggambar kotak pasien dengan klik-tarik.
  Klik-tarik selalu bisa dipakai untuk kotak manual, misalnya saat pasien
  tidak terdeteksi.

Format cache deteksi (satu file per video: <video_id>.npz):
  det_frame  (K,)    int    indeks frame tiap deteksi
  det_boxes  (K, 4)  float  x1, y1, x2, y2 dalam piksel asli
  det_scores (K,)    float  skor deteksi (opsional)
  Kolom det_idx di CSV = urutan deteksi DI DALAM frame tersebut (0-based),
  mengikuti urutan kemunculannya di file .npz.

Keluaran: CSV, satu baris per (video, frame). File disimpan ulang setiap kali
satu label diterima, jadi aman dihentikan kapan saja lalu dilanjutkan.

Tombol:
  klik kiri          pilih kotak deteksi di bawah kursor
  klik-tarik kiri    gambar kotak manual
  1-9                pilih kotak deteksi bernomor
  Enter / Spasi      simpan label, lanjut ke cuplikan berikutnya
  Backspace / b      kembali ke cuplikan sebelumnya
  n                  tandai "tidak_ada" (pasien tidak terlihat di frame)
  o                  ubah status terlihat <-> terhalang_sebagian
  x                  hapus pilihan di cuplikan ini
  v                  putar klip +/- --clip-s detik di sekitar frame (tombol apa saja = berhenti)
  c                  tulis catatan (diketik di terminal)
  g                  tinjau semua potongan pasien video ini
  s                  lewati ke video berikutnya
  h                  tampilkan/sembunyikan bantuan
  q / Esc            keluar (label yang sudah disimpan tetap aman)

Contoh:
  python label_patient.py --videos data/videos --out labels/patient_labels.csv
  python label_patient.py --videos data/videos --out labels/patient_labels.csv \
      --det-cache cache/det --min-score 0.3

Kebutuhan: pip install opencv-python numpy   (ffprobe opsional, untuk FPS akurat)
"""

import argparse
import csv
import getpass
import json
import os
import subprocess
import sys
import tempfile
import time
from collections import Counter
from datetime import datetime
from pathlib import Path

import cv2
import numpy as np

VIDEO_EXTS = {".mp4", ".avi", ".mov", ".mkv", ".m4v", ".mpg", ".mpeg", ".wmv"}
STATUSES = ("terlihat", "terhalang_sebagian", "tidak_ada")
FIELDS = ["video_id", "frame_idx", "t_sec", "fps", "width", "height",
          "x1", "y1", "x2", "y2", "status", "sumber", "det_idx",
          "labeler", "waktu_label", "catatan"]
WIN = "Label pasien"

C_DET = (255, 200, 0)      # kotak deteksi (BGR)
C_SEL = (0, 220, 0)        # kotak pasien terpilih
C_MAN = (255, 0, 255)      # kotak manual
C_WARN = (0, 140, 255)


# ----------------------------------------------------------------------------
# Utilitas video
# ----------------------------------------------------------------------------

def probe_video(path):
    """Kembalikan (fps, n_frames). Utamakan ffprobe, cadangan OpenCV."""
    fps = nb = None
    try:
        r = subprocess.run(
            ["ffprobe", "-v", "error", "-select_streams", "v:0",
             "-show_entries", "stream=avg_frame_rate,nb_frames",
             "-of", "json", str(path)],
            capture_output=True, text=True, timeout=60)
        s = json.loads(r.stdout)["streams"][0]
        num, den = (float(x) for x in s.get("avg_frame_rate", "0/1").split("/"))
        if num > 0 and den > 0:
            fps = num / den
        nb_s = str(s.get("nb_frames", ""))
        if nb_s.isdigit() and int(nb_s) > 0:
            nb = int(nb_s)
    except (FileNotFoundError, subprocess.SubprocessError, KeyError,
            IndexError, ValueError, json.JSONDecodeError):
        pass

    cap = cv2.VideoCapture(str(path))
    if not cap.isOpened():
        raise IOError(f"tidak bisa membuka video {path}")
    if fps is None:
        fps = cap.get(cv2.CAP_PROP_FPS)
    if nb is None:
        nb = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    cap.release()
    if not fps or fps <= 0 or fps > 1000:
        print(f"  [peringatan] FPS tidak valid untuk {Path(path).name}, memakai 30.")
        fps = 30.0
    return float(fps), int(nb)


def select_frames(n_total, n_samples, stride):
    """Indeks frame di t_k = k*T/(N+1), dibulatkan ke kelipatan stride."""
    if n_total <= 0:
        return []
    last = ((n_total - 1) // stride) * stride
    out = []
    for k in range(1, n_samples + 1):
        f = int(round(k * n_total / (n_samples + 1) / stride)) * stride
        f = min(max(f, 0), last)
        if f not in out:
            out.append(f)
    return out


def read_frames(path, targets):
    """Baca frame target secara berurutan (akurat, tidak bergantung seek).
    Kembalikan (dict frame->gambar, jumlah frame yang terbaca)."""
    want = sorted(set(targets))
    got = {}
    cap = cv2.VideoCapture(str(path))
    i = j = 0
    while j < len(want):
        if not cap.grab():
            break
        if i == want[j]:
            ok, fr = cap.retrieve()
            if ok:
                got[i] = fr
            j += 1
        i += 1
    cap.release()
    return got, i


def load_video_frames(path, n_samples, stride):
    fps, nb = probe_video(path)
    targets = select_frames(nb, n_samples, stride)
    got, n_read = read_frames(path, targets)
    if len(got) < len(targets) and 0 < n_read < nb:
        # Metadata melebihkan jumlah frame; pilih ulang dengan jumlah sebenarnya.
        print(f"  [info] jumlah frame sebenarnya {n_read} (metadata {nb}); memilih ulang cuplikan.")
        targets = select_frames(n_read, n_samples, stride)
        got, _ = read_frames(path, targets)
    return fps, [(f, got[f]) for f in targets if f in got]


def load_detections(cache_dir, video_id, frame_ids):
    """Kembalikan dict frame -> (boxes Kx4, scores K), atau None jika tidak ada cache."""
    if cache_dir is None:
        return None
    p = Path(cache_dir) / f"{video_id}.npz"
    if not p.exists():
        print(f"  [info] cache deteksi {p} tidak ada; mode manual.")
        return None
    d = np.load(p)
    fr = d["det_frame"].astype(int)
    bx = d["det_boxes"].astype(float).reshape(-1, 4)
    sc = d["det_scores"].astype(float) if "det_scores" in d.files else np.ones(len(fr))
    return {f: (bx[fr == f], sc[fr == f]) for f in frame_ids}


# ----------------------------------------------------------------------------
# Penyimpanan label
# ----------------------------------------------------------------------------

class LabelStore:
    def __init__(self, path):
        self.path = Path(path)
        self.rows = {}
        if self.path.exists():
            with open(self.path, newline="", encoding="utf-8") as fh:
                for r in csv.DictReader(fh):
                    self.rows[(r["video_id"], int(r["frame_idx"]))] = r

    def get(self, vid, f):
        return self.rows.get((vid, f))

    def count(self, vid):
        return sum(1 for (v, _) in self.rows if v == vid)

    def put(self, row):
        self.rows[(row["video_id"], int(row["frame_idx"]))] = row
        self.save()

    def save(self):
        self.path.parent.mkdir(parents=True, exist_ok=True)
        fd, tmp = tempfile.mkstemp(dir=self.path.parent, suffix=".tmp")
        with os.fdopen(fd, "w", newline="", encoding="utf-8") as fh:
            w = csv.DictWriter(fh, fieldnames=FIELDS, extrasaction="ignore")
            w.writeheader()
            for key in sorted(self.rows):
                w.writerow(self.rows[key])
        os.replace(tmp, self.path)   # atomik: CSV tidak pernah setengah tertulis


def empty_label():
    return {"box": None, "status": "terlihat", "sumber": "", "det_idx": None, "catatan": ""}


def label_from_row(r):
    box = None
    if str(r.get("x1", "")).strip() != "":
        box = tuple(float(r[k]) for k in ("x1", "y1", "x2", "y2"))
    di = str(r.get("det_idx", "")).strip()
    sumber = r.get("sumber", "")
    return {"box": box,
            "status": r.get("status") or "terlihat",
            "sumber": "" if sumber == "none" else sumber,
            "det_idx": int(di) if di.isdigit() else None,
            "catatan": r.get("catatan", "")}


# ----------------------------------------------------------------------------
# Gambar
# ----------------------------------------------------------------------------

def put_text(img, text, org, scale=0.55, color=(255, 255, 255), thick=1):
    cv2.putText(img, text, org, cv2.FONT_HERSHEY_SIMPLEX, scale, (0, 0, 0), thick + 2, cv2.LINE_AA)
    cv2.putText(img, text, org, cv2.FONT_HERSHEY_SIMPLEX, scale, color, thick, cv2.LINE_AA)


HELP_LINES = [
    "klik: pilih kotak | klik-tarik: kotak manual | 1-9: pilih kotak bernomor",
    "Enter/Spasi: simpan & lanjut | Backspace/b: kembali | x: hapus pilihan",
    "n: tidak_ada | o: terhalang_sebagian | v: putar klip | c: catatan",
    "g: tinjau potongan | s: lewati video | q/Esc: keluar | h: tutup bantuan",
]

SHORT_STATUS = {"terlihat": "ok", "terhalang_sebagian": "terhalang", "tidak_ada": "tidak ada"}


# ----------------------------------------------------------------------------
# Sesi pelabelan satu video
# ----------------------------------------------------------------------------

class VideoSession:
    def __init__(self, path, store, args, vi, nv):
        self.path = Path(path)
        self.vid = self.path.stem
        self.store, self.args, self.vi, self.nv = store, args, vi, nv
        self.fps, self.frames = load_video_frames(self.path, args.n_frames, args.stride)
        if not self.frames:
            raise IOError("tidak ada frame yang terbaca")
        self.h, self.w = self.frames[0][1].shape[:2]
        self.s = min(args.max_w / self.w, args.max_h / self.h, 1.0)
        self.det = load_detections(args.det_cache, self.vid, [f for f, _ in self.frames])

        self.labels, self.saved = [], []
        for f, _ in self.frames:
            r = store.get(self.vid, f)
            self.labels.append(label_from_row(r) if r else empty_label())
            self.saved.append(r is not None)
        self.k = next((i for i, ok in enumerate(self.saved) if not ok), 0)

        self.drag0 = self.drag1 = None
        self.show_help = False
        self.msg, self.msg_until = "", 0.0

    # --- status -------------------------------------------------------------
    @property
    def complete(self):
        return all(self.saved)

    @property
    def lab(self):
        return self.labels[self.k]

    def flash(self, text, sec=2.5):
        self.msg, self.msg_until = text, time.time() + sec

    def edited(self):
        self.saved[self.k] = False

    def dets_here(self):
        """Daftar (box, skor, det_idx asli) di atas --min-score untuk cuplikan aktif."""
        if self.det is None:
            return []
        boxes, scores = self.det.get(self.frames[self.k][0], (np.zeros((0, 4)), np.zeros(0)))
        return [(boxes[j], float(scores[j]), j) for j in range(len(boxes))
                if scores[j] >= self.args.min_score]

    # --- interaksi ----------------------------------------------------------
    def set_det(self, box, j):
        self.lab.update(box=tuple(float(v) for v in box), sumber="deteksi", det_idx=int(j))
        if self.lab["status"] == "tidak_ada":
            self.lab["status"] = "terlihat"
        self.edited()

    def click_select(self, x, y):
        hits = [(b, j) for b, _, j in self.dets_here()
                if b[0] <= x <= b[2] and b[1] <= y <= b[3]]
        if not hits:
            self.flash("Tidak ada kotak di titik itu. Klik-tarik untuk kotak manual.")
            return
        # Kotak bertumpuk (pasien + pendamping): ambil yang terkecil.
        b, j = min(hits, key=lambda h: (h[0][2] - h[0][0]) * (h[0][3] - h[0][1]))
        self.set_det(b, j)

    def select_number(self, n):
        d = self.dets_here()
        if 1 <= n <= len(d):
            self.set_det(d[n - 1][0], d[n - 1][2])
        else:
            self.flash(f"Tidak ada kotak nomor {n}.")

    def on_mouse(self, ev, x, y, flags, _param):
        if ev == cv2.EVENT_LBUTTONDOWN:
            self.drag0 = self.drag1 = (x, y)
        elif ev == cv2.EVENT_MOUSEMOVE and self.drag0 is not None:
            self.drag1 = (x, y)
        elif ev == cv2.EVENT_LBUTTONUP and self.drag0 is not None:
            x0, y0 = self.drag0
            self.drag0 = self.drag1 = None
            if abs(x - x0) < 6 and abs(y - y0) < 6:
                self.click_select(x / self.s, y / self.s)
                return
            x1, x2 = sorted((x0 / self.s, x / self.s))
            y1, y2 = sorted((y0 / self.s, y / self.s))
            x1, x2 = max(0.0, x1), min(float(self.w - 1), x2)
            y1, y2 = max(0.0, y1), min(float(self.h - 1), y2)
            if x2 - x1 < 5 or y2 - y1 < 5:
                return
            self.lab.update(box=(x1, y1, x2, y2), sumber="manual", det_idx=None)
            if self.lab["status"] == "tidak_ada":
                self.lab["status"] = "terlihat"
            self.edited()

    def toggle_absent(self):
        if self.lab["status"] == "tidak_ada":
            self.lab["status"] = "terlihat"
        else:
            self.lab.update(status="tidak_ada", box=None, sumber="", det_idx=None)
        self.edited()

    def toggle_occluded(self):
        if self.lab["box"] is None:
            self.flash("Pilih kotak dulu.")
            return
        self.lab["status"] = ("terhalang_sebagian" if self.lab["status"] == "terlihat"
                              else "terlihat")
        self.edited()

    def clear(self):
        note = self.lab["catatan"]
        self.labels[self.k] = empty_label()
        self.lab["catatan"] = note
        self.edited()

    def add_note(self):
        f = self.frames[self.k][0]
        print(f"\nCatatan untuk {self.vid} frame {f} (Enter kosong = hapus catatan):")
        try:
            txt = input("> ").strip().replace("\n", " ")
        except EOFError:
            txt = ""
        self.lab["catatan"] = txt
        self.edited()
        self.flash("Catatan diperbarui. Tekan Enter untuk menyimpan.")

    def accept(self):
        lab = self.lab
        if lab["box"] is None and lab["status"] != "tidak_ada":
            self.flash("Pilih/gambar kotak pasien dulu, atau tekan n jika tidak terlihat.")
            return False
        f = self.frames[self.k][0]
        box = [f"{v:.1f}" for v in lab["box"]] if lab["box"] else ["", "", "", ""]
        row = {
            "video_id": self.vid, "frame_idx": f, "t_sec": f"{f / self.fps:.3f}",
            "fps": f"{self.fps:.4f}", "width": self.w, "height": self.h,
            "x1": box[0], "y1": box[1], "x2": box[2], "y2": box[3],
            "status": lab["status"],
            "sumber": lab["sumber"] or "none",
            "det_idx": "" if lab["det_idx"] is None else lab["det_idx"],
            "labeler": self.args.labeler,
            "waktu_label": datetime.now().isoformat(timespec="seconds"),
            "catatan": lab["catatan"],
        }
        try:
            self.store.put(row)
        except OSError as e:
            self.flash(f"GAGAL menyimpan ({e.__class__.__name__}). CSV sedang dibuka program lain?", 4)
            return False
        self.saved[self.k] = True
        return True

    # --- tampilan -----------------------------------------------------------
    def scaled(self, img):
        if self.s >= 1.0:
            return img.copy()
        return cv2.resize(img, (int(self.w * self.s), int(self.h * self.s)),
                          interpolation=cv2.INTER_AREA)

    def render(self):
        f, img = self.frames[self.k]
        disp = self.scaled(img)
        s, lab = self.s, self.lab
        dets = self.dets_here()

        for n, (b, sc, j) in enumerate(dets, start=1):
            p = (np.asarray(b) * s).astype(int)
            chosen = lab["sumber"] == "deteksi" and lab["det_idx"] == j
            col = C_SEL if chosen else C_DET
            cv2.rectangle(disp, (p[0], p[1]), (p[2], p[3]), col, 3 if chosen else 1)
            put_text(disp, f"{n} ({sc:.2f})", (p[0] + 3, p[1] + 18), 0.5, col)

        if lab["box"] is not None:
            p = (np.asarray(lab["box"]) * s).astype(int)
            col = C_MAN if lab["sumber"] == "manual" else C_SEL
            cv2.rectangle(disp, (p[0], p[1]), (p[2], p[3]), col, 3)
            tag = "PASIEN" + (" (manual)" if lab["sumber"] == "manual" else "")
            put_text(disp, tag, (p[0], max(16, p[1] - 6)), 0.6, col, 2)

        if self.drag0 is not None and self.drag1 is not None:
            cv2.rectangle(disp, self.drag0, self.drag1, C_MAN, 1)

        # Header
        H, W = disp.shape[:2]
        ov = disp.copy()
        cv2.rectangle(ov, (0, 0), (W, 78), (0, 0, 0), -1)
        disp = cv2.addWeighted(ov, 0.6, disp, 0.4, 0)
        put_text(disp, f"{self.vid}  [video {self.vi + 1}/{self.nv}]  cuplikan {self.k + 1}/{len(self.frames)}"
                       f"  frame {f}  t={f / self.fps:.2f}s", (8, 22), 0.55)
        if self.det is None:
            mode = "mode manual (klik-tarik)"
        else:
            mode = f"{len(dets)} deteksi"
        state = "TERSIMPAN" if self.saved[self.k] else "belum disimpan"
        put_text(disp, f"status: {lab['status']}  |  {mode}  |  {state}", (8, 46), 0.5,
                 C_SEL if self.saved[self.k] else C_WARN)
        for i, ok in enumerate(self.saved):           # titik progres
            c = (14 + 18 * i, 64)
            cv2.circle(disp, c, 6, C_SEL if ok else (90, 90, 90), -1)
            if i == self.k:
                cv2.circle(disp, c, 8, (255, 255, 255), 1)

        if lab["status"] == "tidak_ada":
            put_text(disp, "PASIEN TIDAK ADA DI FRAME", (W // 2 - 170, H // 2), 0.8, (0, 0, 255), 2)
        if lab["catatan"]:
            put_text(disp, f"catatan: {lab['catatan'][:80]}", (8, 100), 0.5, (200, 255, 255))

        # Bantuan / pesan
        if self.show_help:
            y0 = H - 22 * len(HELP_LINES) - 10
            ov = disp.copy()
            cv2.rectangle(ov, (0, y0 - 18), (W, H), (0, 0, 0), -1)
            disp = cv2.addWeighted(ov, 0.65, disp, 0.35, 0)
            for i, line in enumerate(HELP_LINES):
                put_text(disp, line, (8, y0 + 22 * i), 0.5)
        else:
            put_text(disp, "h: bantuan", (8, H - 10), 0.45, (220, 220, 220))
        if time.time() < self.msg_until:
            put_text(disp, self.msg, (8, H - 40), 0.6, (0, 255, 255), 2)
        return disp

    def play_clip(self):
        """Putar klip di sekitar cuplikan untuk konteks (strap IMU, tugas berputar).
        Seek OpenCV bisa meleset beberapa frame; klip ini hanya untuk konteks."""
        f0 = self.frames[self.k][0]
        half = int(round(self.args.clip_s * self.fps))
        start, end = max(0, f0 - half), f0 + half
        delay = max(1, int(1000 / self.fps))
        cap = cv2.VideoCapture(str(self.path))
        stop = False
        while not stop:
            cap.set(cv2.CAP_PROP_POS_FRAMES, start)
            f, n_read = start, 0
            while f <= end:
                ok, fr = cap.read()
                if not ok:
                    break
                n_read += 1
                disp = self.scaled(fr)
                if self.lab["box"] is not None:
                    p = (np.asarray(self.lab["box"]) * self.s).astype(int)
                    cv2.rectangle(disp, (p[0], p[1]), (p[2], p[3]), C_SEL, 3 if f == f0 else 1)
                put_text(disp, f"KLIP  t={(f - f0) / self.fps:+.2f}s  (tombol apa saja = berhenti)",
                         (8, 24), 0.6, (0, 255, 255) if f == f0 else (255, 255, 255), 2)
                cv2.imshow(WIN, disp)
                if cv2.waitKey(delay) != -1:
                    stop = True
                    break
                f += 1
            if n_read == 0:
                break
        cap.release()

    def build_montage(self):
        tw, th, cols = 200, 300, 4
        n = len(self.frames)
        rows = (n + cols - 1) // cols
        canvas = np.full((40 + rows * (th + 30) + 30, cols * tw, 3), 30, np.uint8)
        put_text(canvas, "Apakah semua potongan orang yang SAMA?", (8, 26), 0.6)
        for k, (f, img) in enumerate(self.frames):
            r, c = divmod(k, cols)
            x0, y0 = c * tw, 40 + r * (th + 30)
            lab = self.labels[k]
            tile = np.full((th, tw, 3), 50, np.uint8)
            if lab["box"] is not None:
                x1, y1, x2, y2 = lab["box"]
                px, py = 0.15 * (x2 - x1), 0.10 * (y2 - y1)
                a, b = max(0, int(x1 - px)), max(0, int(y1 - py))
                cc, d = min(self.w, int(x2 + px)), min(self.h, int(y2 + py))
                crop = img[b:d, a:cc]
                if crop.size:
                    sc = min(tw / crop.shape[1], th / crop.shape[0])
                    cr = cv2.resize(crop, (max(1, int(crop.shape[1] * sc)), max(1, int(crop.shape[0] * sc))))
                    oy, ox = (th - cr.shape[0]) // 2, (tw - cr.shape[1]) // 2
                    tile[oy:oy + cr.shape[0], ox:ox + cr.shape[1]] = cr
            else:
                put_text(tile, "tidak ada" if lab["status"] == "tidak_ada" else "belum dilabel",
                         (10, th // 2), 0.55)
            col = C_SEL if self.saved[k] else C_WARN
            cv2.rectangle(tile, (0, 0), (tw - 1, th - 1), col, 2)
            canvas[y0:y0 + th, x0:x0 + tw] = tile
            put_text(canvas, f"{k + 1}: t={f / self.fps:.1f}s {SHORT_STATUS.get(lab['status'], '')}",
                     (x0 + 6, y0 + th + 20), 0.5, col)
        put_text(canvas, "Enter: video berikutnya | 1-9: perbaiki cuplikan | b: kembali | q: keluar",
                 (8, canvas.shape[0] - 10), 0.5, (220, 220, 220))
        if canvas.shape[1] > self.args.max_w:
            sc = self.args.max_w / canvas.shape[1]
            canvas = cv2.resize(canvas, None, fx=sc, fy=sc, interpolation=cv2.INTER_AREA)
        return canvas

    def review(self):
        img = self.build_montage()
        while True:
            cv2.imshow(WIN, img)
            key = cv2.waitKey(50)
            if key == -1:
                continue
            key &= 0xFF
            if key in (13, 10, 32):
                if not self.complete:
                    self.k = next(i for i, ok in enumerate(self.saved) if not ok)
                    self.flash("Masih ada cuplikan yang belum disimpan.")
                    return "edit"
                return "next"
            if ord("1") <= key <= ord("9") and key - ord("1") < len(self.frames):
                self.k = key - ord("1")
                return "edit"
            if key in (8, 127, ord("b")):
                return "edit"
            if key in (ord("q"), 27):
                return "quit"
            if key == ord("s"):
                return "next"

    # --- loop utama ---------------------------------------------------------
    def run(self):
        cv2.setMouseCallback(WIN, self.on_mouse)
        while True:
            cv2.imshow(WIN, self.render())
            key = cv2.waitKey(20)
            if key == -1:
                continue
            key &= 0xFF
            if key in (13, 10, 32):
                if self.accept():
                    if self.k < len(self.frames) - 1:
                        self.k += 1
                    else:
                        res = self.review()
                        if res != "edit":
                            return res
            elif key in (8, 127, ord("b")):
                self.k = max(0, self.k - 1)
            elif key == ord("n"):
                self.toggle_absent()
            elif key == ord("o"):
                self.toggle_occluded()
            elif key == ord("x"):
                self.clear()
            elif ord("1") <= key <= ord("9"):
                self.select_number(key - ord("0"))
            elif key == ord("v"):
                self.play_clip()
            elif key == ord("c"):
                self.add_note()
            elif key == ord("g"):
                res = self.review()
                if res != "edit":
                    return res
            elif key == ord("s"):
                return "next"
            elif key == ord("h"):
                self.show_help = not self.show_help
            elif key in (ord("q"), 27):
                return "quit"


# ----------------------------------------------------------------------------
# Main
# ----------------------------------------------------------------------------

def collect_videos(items):
    out = []
    for it in items:
        p = Path(it)
        if p.is_dir():
            out += [q for q in sorted(p.rglob("*")) if q.suffix.lower() in VIDEO_EXTS]
        elif p.is_file():
            out.append(p)
        else:
            print(f"[peringatan] tidak ditemukan: {p}")
    seen = {}
    for q in out:
        if q.stem in seen:
            sys.exit(f"Nama video ganda: {q} dan {seen[q.stem]}. video_id (nama file tanpa ekstensi) harus unik.")
        seen[q.stem] = q
    return out


def print_summary(store, videos, n_frames):
    st = Counter(r["status"] for r in store.rows.values())
    src = Counter(r["sumber"] for r in store.rows.values())
    done = sum(store.count(v.stem) >= n_frames for v in videos)
    print("\n=== Ringkasan ===")
    print(f"Video lengkap   : {done}/{len(videos)}")
    print(f"Total label     : {len(store.rows)}")
    print("Status          : " + ", ".join(f"{k}={v}" for k, v in st.items()))
    print("Sumber kotak    : " + ", ".join(f"{k}={v}" for k, v in src.items()))
    print(f"File            : {store.path}")


def main():
    ap = argparse.ArgumentParser(description="Pelabelan manual identitas pasien per cuplikan frame.")
    ap.add_argument("--videos", nargs="+", required=True, help="folder video dan/atau file video")
    ap.add_argument("--out", default="patient_labels.csv", help="file CSV keluaran")
    ap.add_argument("--det-cache", default=None, help="folder cache deteksi <video_id>.npz (opsional)")
    ap.add_argument("--n-frames", type=int, default=8, help="jumlah cuplikan per video")
    ap.add_argument("--stride", type=int, default=2, help="cuplikan dibulatkan ke kelipatan ini")
    ap.add_argument("--min-score", type=float, default=0.0, help="skor minimum kotak yang ditampilkan")
    ap.add_argument("--max-w", type=int, default=1400, help="lebar tampilan maksimum (piksel)")
    ap.add_argument("--max-h", type=int, default=850, help="tinggi tampilan maksimum (piksel)")
    ap.add_argument("--clip-s", type=float, default=2.0, help="setengah durasi klip konteks (detik)")
    ap.add_argument("--labeler", default=getpass.getuser(), help="nama labeler (disimpan di CSV)")
    ap.add_argument("--redo", action="store_true", help="buka juga video yang sudah lengkap")
    ap.add_argument("--only", default=None, help="hanya video yang namanya mengandung teks ini")
    args = ap.parse_args()

    videos = collect_videos(args.videos)
    if args.only:
        videos = [v for v in videos if args.only in v.stem]
    if not videos:
        sys.exit("Tidak ada video.")
    store = LabelStore(args.out)
    print(f"{len(videos)} video, {len(store.rows)} label sudah ada di {args.out}")

    cv2.namedWindow(WIN, cv2.WINDOW_AUTOSIZE)
    try:
        for vi, path in enumerate(videos):
            if not args.redo and store.count(path.stem) >= args.n_frames:
                continue
            print(f"[{vi + 1}/{len(videos)}] {path.name}")
            try:
                sess = VideoSession(path, store, args, vi, len(videos))
            except Exception as e:  # noqa: BLE001
                print(f"  [lewati] {e}")
                continue
            if sess.complete and not args.redo:
                continue
            if sess.run() == "quit":
                break
    finally:
        cv2.destroyAllWindows()
        print_summary(store, videos, args.n_frames)


if __name__ == "__main__":
    main()
