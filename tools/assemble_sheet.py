#!/usr/bin/env python3
"""スプライトシート組み込みスクリプト（手順書 工程6）

生成シート1枚を入力に、以下を一括で行う:
  1. 背景処理: 透過でなければ指定色（既定 #00FF00）を抜いて透過化する
  2. コマ切り分け: 不透明ピクセルの列分布からキャラの塊を自動検出して切り出す
  3. 実測: 各コマの範囲・足元・足裏中心を測る（頭の高さは --heads で渡した場合のみ）
  4. 縮尺: シート全体への一律倍率のみ（既定 = セル高さ / 画像高さ）。コマごとの個別調整はしない
  5. 配置: 足裏の中心をアンカーに合わせてセルへ配置する
  6. チェック: はみ出し・足元y・内容範囲を数え直す
  7. 出力: コマ別セル、透過シート、市松シート、実測レポート(measure.md)

使い方:
  python3 assemble_sheet.py INPUT.png --out OUTDIR [--heads 64,53,66,67]
                            [--cell 320x512] [--anchor 160,504] [--scale 0.8]
                            [--key 00FF00] [--prefix red5-serve]

頭の高さは自動検出しない（首や腕と取り違えるため）。拡大画像で顎を確認して
測った値を、元画像スケールのpxで --heads にカンマ区切りで渡す。省略時は報告のみ空欄。
"""
import argparse
import sys
from pathlib import Path

import numpy as np
from PIL import Image


def key_out(img: Image.Image, key_hex: str) -> Image.Image:
    """指定色を透過化する。色距離に応じたαと、縁の混色の簡易除去を行う。"""
    a = np.asarray(img.convert("RGBA")).astype(np.int32)
    key = np.array([int(key_hex[i:i + 2], 16) for i in (0, 2, 4)], dtype=np.int32)
    dist = np.abs(a[:, :, :3] - key).sum(axis=2)
    alpha = np.clip((dist - 30) * 4, 0, 255)
    out = a.copy()
    out[:, :, 3] = np.minimum(out[:, :, 3], alpha)
    return Image.fromarray(out.astype(np.uint8), "RGBA")


def find_clusters(fg: np.ndarray, min_gap: int = 10, min_width: int = 20):
    """不透明ピクセルのある列の塊を返す。小さい隙間は同一コマとしてつなぐ。"""
    col = fg.any(axis=0)
    clusters = []
    in_c = False
    for x, v in enumerate(col):
        if v and not in_c:
            start = x
            in_c = True
        if not v and in_c:
            clusters.append([start, x - 1])
            in_c = False
    if in_c:
        clusters.append([start, len(col) - 1])
    merged = []
    for c in clusters:
        if merged and c[0] - merged[-1][1] <= min_gap:
            merged[-1][1] = c[1]
        else:
            merged.append(c)
    return [(x0, x1) for x0, x1 in merged if x1 - x0 >= min_width]


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("input")
    ap.add_argument("--out", required=True)
    ap.add_argument("--cell", default="320x512")
    ap.add_argument("--anchor", default="160,504")
    ap.add_argument("--scale", type=float, default=None,
                    help="一律倍率。省略時は セル高さ/画像高さ")
    ap.add_argument("--key", default="00FF00",
                    help="透過でない入力の場合に抜く背景色 (RRGGBB)")
    ap.add_argument("--heads", default=None,
                    help="元画像スケールの頭の高さpx, カンマ区切り (例: 64,53,66,67)")
    ap.add_argument("--prefix", default="frame")
    args = ap.parse_args()

    cw, ch = (int(v) for v in args.cell.lower().split("x"))
    ax, ay = (int(v) for v in args.anchor.split(","))
    heads = [float(v) for v in args.heads.split(",")] if args.heads else []

    img = Image.open(args.input).convert("RGBA")
    arr = np.asarray(img)
    transparent_ratio = (arr[:, :, 3] == 0).mean()
    keyed = False
    if transparent_ratio < 0.05:
        img = key_out(img, args.key)
        keyed = True
        arr = np.asarray(img)
    fg = arr[:, :, 3] > 10

    scale = args.scale if args.scale is not None else ch / img.size[1]

    clusters = find_clusters(fg)
    if not clusters:
        print("エラー: キャラの塊が検出できませんでした", file=sys.stderr)
        return 1

    outdir = Path(args.out)
    outdir.mkdir(parents=True, exist_ok=True)
    sheet = Image.new("RGBA", (cw * len(clusters), ch), (0, 0, 0, 0))
    rows = []

    for i, (x0, x1) in enumerate(clusters, 1):
        sub = fg[:, x0:x1 + 1]
        ys = np.where(sub.any(axis=1))[0]
        xs = np.where(sub.any(axis=0))[0]
        top, bottom = int(ys.min()), int(ys.max())
        fx0, fx1 = x0 + int(xs.min()), x0 + int(xs.max())
        crop = img.crop((fx0, top, fx1 + 1, bottom + 1))
        band = sub[bottom - 20:bottom + 1, :]
        bxs = np.where(band.any(axis=0))[0]
        sole_cx = fx0 + (int(bxs.min()) + int(bxs.max())) / 2

        nw = max(1, round(crop.size[0] * scale))
        nh = max(1, round(crop.size[1] * scale))
        crop2 = crop.resize((nw, nh), Image.LANCZOS)
        sole_x = (sole_cx - fx0) * scale
        sole_y = (bottom - top) * scale
        cell = Image.new("RGBA", (cw, ch), (0, 0, 0, 0))
        px = int(round(ax - sole_x))
        py = int(round(ay - sole_y))
        cell.alpha_composite(crop2, (px, py))
        cell.save(outdir / f"{args.prefix}-f{i}-cell.png")
        sheet.alpha_composite(cell, ((i - 1) * cw, 0))

        ca = np.asarray(cell)[:, :, 3] > 10
        cys = np.where(ca.any(axis=1))[0]
        cxs = np.where(ca.any(axis=0))[0]
        overflow = bool(cxs.min() == 0 or cxs.max() == cw - 1 or cys.min() == 0)
        head_cell = heads[i - 1] * scale if i - 1 < len(heads) else None
        rows.append({
            "i": i, "src_x": (fx0, fx1), "src_y": (top, bottom),
            "head_src": heads[i - 1] if i - 1 < len(heads) else None,
            "head_cell": head_cell,
            "cell_x": (int(cxs.min()), int(cxs.max())),
            "cell_y": (int(cys.min()), int(cys.max())),
            "feet_y": int(cys.max()),
            "overflow_touch": overflow,
        })

    sheet.save(outdir / f"{args.prefix}-sheet.png")
    chk = Image.new("RGB", sheet.size, (255, 255, 255))
    carr = np.array(chk)
    s = 16
    for yy in range(0, sheet.size[1], s):
        for xx in range(0, sheet.size[0], s):
            if (xx // s + yy // s) % 2 == 0:
                carr[yy:yy + s, xx:xx + s] = (200, 200, 200)
    chk = Image.fromarray(carr).convert("RGBA")
    chk.alpha_composite(sheet)
    chk.convert("RGB").save(outdir / f"{args.prefix}-sheet-checker.png")

    lines = [
        f"# 実測レポート: {Path(args.input).name}",
        "",
        f"- 入力サイズ: {img.size[0]}x{img.size[1]} / 背景処理: {'キー抜き実施' if keyed else '透過入力のためなし'}",
        f"- 一律倍率: {scale:.4f} / セル: {cw}x{ch} / アンカー: ({ax}, {ay})",
        "",
        "| コマ | 頭(元) | 頭(セル) | 足元y | 内容x | 内容y(上端) | 備考 |",
        "|---|---|---|---|---|---|---|",
    ]
    for r in rows:
        note = "端に接触（はみ出し確認要）" if r["overflow_touch"] else ""
        lines.append(
            f"| {r['i']} | {r['head_src'] if r['head_src'] is not None else '-'} | "
            f"{r['head_cell']:.0f} | {r['feet_y']} | {r['cell_x'][0]}-{r['cell_x'][1]} | "
            f"{r['cell_y'][0]} | {note} |".replace(" |  |", " |  |"))
    report = "\n".join(lines) + "\n"
    (outdir / "measure.md").write_text(report, encoding="utf-8")
    print(report)
    print(f"出力先: {outdir}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
