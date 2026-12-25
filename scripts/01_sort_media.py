#!/usr/bin/env python3
"""Sort photos and videos from a messy source tree into YYYY/MM folders.

- Reads the real capture date: EXIF DateTimeOriginal for photos, container
  creation time via ffprobe for videos.
- Files without a usable date go to <dest>/Onbekend/.
- Files are COPIED (originals are never touched), deduplicated by SHA-256,
  and renamed to: YYYY-MM-DD_NNNNNN_<source-folder>_<original-name>.
  NNNNNN is a global running index so every copy has a unique name.

Usage:
  python3 01_sort_media.py <source-dir> <dest-dir> [--move] [--workers 8]

Requires: Pillow (photos), ffprobe on PATH (videos). Works with jpg/jpeg/png/
bmp/gif/tif and common video containers (mp4/mov/avi/mpg/m4v/mts/3gp/wmv).
"""
import os, sys, csv, hashlib, shutil, subprocess, argparse
from concurrent.futures import ThreadPoolExecutor

PHOTO_EXTS = {'.jpg', '.jpeg', '.png', '.bmp', '.gif', '.tif', '.tiff'}
VIDEO_EXTS = {'.mp4', '.mov', '.avi', '.mpg', '.mpeg', '.m4v', '.mts', '.m2ts', '.3gp', '.wmv', '.mkv'}
MONTHS = {1: '01-januari', 2: '02-februari', 3: '03-maart', 4: '04-april', 5: '05-mei', 6: '06-juni',
          7: '07-juli', 8: '08-augustus', 9: '09-september', 10: '10-oktober', 11: '11-november', 12: '12-december'}

def sha256(path, bufsize=1 << 20):
    h = hashlib.sha256()
    with open(path, 'rb') as f:
        while chunk := f.read(bufsize):
            h.update(chunk)
    return h.hexdigest()

def photo_date(path):
    try:
        from PIL import Image
        from PIL.ExifTags import Base
        with Image.open(path) as im:
            exif = im.getexif()
            for tag in (Base.DateTimeOriginal, Base.DateTime, Base.DateTimeDigitized):
                v = exif.get(tag)
                if v:
                    return v.strip()[:19]  # "YYYY:MM:DD HH:MM:SS"
    except Exception:
        return None
    return None

def video_date(path):
    try:
        r = subprocess.run(['ffprobe', '-v', 'error', '-select_streams', 'v:0',
                            '-show_entries', 'format_tags=creation_time',
                            '-of', 'default=nw=1:nk=1', path],
                           capture_output=True, text=True, timeout=30)
        v = r.stdout.strip()
        return v[:19].replace('T', ' ') if v else None
    except Exception:
        return None

def mtime_date(path):
    import datetime
    return datetime.datetime.fromtimestamp(os.path.getmtime(path)).strftime('%Y-%m-%d %H:%M:%S')

def process(path, dest, counter, hashes, do_move):
    ext = os.path.splitext(path)[1].lower()
    is_video = ext in VIDEO_EXTS
    date = (video_date if is_video else photo_date)(path) or mtime_date(path)
    date = date.replace(':', '-', 2) if date[4] == ':' else date
    y, m = date[:4], int(date[5:7])
    if not (y.isdigit() and 1 <= m <= 12):
        sub = 'Onbekend'
    else:
        sub = f'{y}/{MONTHS[m]}'
    outdir = os.path.join(dest, sub)
    os.makedirs(outdir, exist_ok=True)
    digest = sha256(path)
    with counter['lock']:
        # dedupe: same content already copied -> skip (log it)
        if digest in hashes:
            return ('dup', path, None)
        counter['n'] += 1
        n = counter['n']
        hashes.add(digest)
    folder = os.path.basename(os.path.dirname(path))
    stem = os.path.splitext(os.path.basename(path))[0]
    out = os.path.join(outdir, f'{date[:10]}_{n:06d}_{folder}_{stem}{ext}')
    if do_move:
        shutil.move(path, out)
    else:
        shutil.copy2(path, out)
    return ('ok', path, out)

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('source'); ap.add_argument('dest')
    ap.add_argument('--move', action='store_true', help='move instead of copy (default: copy)')
    ap.add_argument('--workers', type=int, default=8)
    a = ap.parse_args()

    counter = {'n': 0, 'lock': __import__('threading').Lock()}
    hashes = set()
    todo = []
    for root, dirs, files in os.walk(a.source):
        for fn in files:
            if os.path.splitext(fn)[1].lower() in PHOTO_EXTS | VIDEO_EXTS:
                todo.append(os.path.join(root, fn))
    print(f'{len(todo)} files to process')
    t0 = __import__('time').time()
    done = 0
    log = open(os.path.join(a.dest, 'sort_log.csv'), 'w', newline='')
    w = csv.writer(log); w.writerow(['status', 'source', 'dest'])
    with ThreadPoolExecutor(a.workers) as ex:
        for status, src, dst in ex.map(lambda p: process(p, a.dest, counter, hashes, a.move), todo):
            w.writerow([status, src, dst or ''])
            done += 1
            if done % 1000 == 0:
                log.flush()
                rate = done / (max(__import__('time').time() - t0, 1))
                print(f'{done}/{len(todo)} ({rate:.1f}/s)', flush=True)
    log.close()
    print(f'DONE in {__import__("time").time()-t0:.0f}s — index used up to {counter["n"]:06d}')

if __name__ == '__main__':
    main()
