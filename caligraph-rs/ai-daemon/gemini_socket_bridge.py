#!/usr/bin/env python3
"""Companion Linux Unix Domain Socket AI Bridge for caligraph-rs.

Listens on `/tmp/caligraph-ai.sock` for newline-delimited JSON payloads
(`caligraph-ai-v1`), detects bounding-box proportions and sends stroke
clusters to Gemini (`GEMINI_API_KEY`) when configured, returning per-stroke
semantic roles (`x_height`, `ascender`, `descender`, `cap`, `operator`,
`accent_dot`, `diagram`) and `oversized_or_misplaced` corrections.
"""

import json
import os
import socket
import statistics
import sys
import urllib.error
import urllib.request

SOCK_PATH = os.environ.get("CALIGRAPH_AI_SOCK", "/tmp/caligraph-ai.sock")
GEMINI_API_KEY = os.environ.get("GEMINI_API_KEY", "")
GEMINI_MODEL = os.environ.get("CALIGRAPH_GEMINI_MODEL", "gemini-2.5-flash")


def stroke_bounds(pts):
    xs = [p[0] for p in pts]
    ys = [p[1] for p in pts]
    return min(xs), min(ys), max(xs), max(ys)


def fallback_geometric_analysis(payload):
    strokes = payload.get("strokes", [])
    heights = []
    meta = []
    for st in strokes:
        pts = st.get("points", [])
        if len(pts) < 2:
            continue
        x0, y0, x1, y1 = stroke_bounds(pts)
        h = max(y1 - y0, 1.0)
        w = max(x1 - x0, 1.0)
        heights.append(h)
        meta.append((st["id"], w, h))

    med_h = statistics.median(heights) if heights else 28.0
    corrections = []
    for sid, w, h in meta:
        oversized = h > med_h * 1.45
        role = "operator" if w > h * 2.3 and h < med_h * 0.45 else "x_height"
        corrections.append(
            {
                "id": sid,
                "glyph": "",
                "role": role,
                "oversized_or_misplaced": oversized,
                "target_height_ratio": 0.55 if role == "operator" else 1.0,
            }
        )
    return {
        "cluster_id": payload.get("cluster_id", 0),
        "recognized_text": None,
        "latex": None,
        "confidence": 0.65,
        "stroke_corrections": corrections,
    }


def query_gemini(payload):
    if not GEMINI_API_KEY:
        return fallback_geometric_analysis(payload)

    strokes = payload.get("strokes", [])[:40]
    summary = []
    for st in strokes:
        pts = st.get("points", [])
        if not pts:
            continue
        x0, y0, x1, y1 = stroke_bounds(pts)
        summary.append(
            {
                "id": st["id"],
                "min_x": round(x0, 1),
                "min_y": round(y0, 1),
                "max_x": round(x1, 1),
                "max_y": round(y1, 1),
                "points": [[round(p[0], 1), round(p[1], 1)] for p in pts[:20]],
            }
        )

    prompt = (
        "Analyze these handwritten strokes (ids + sampled coordinates). "
        "Infer recognized_text and return JSON matching keys: "
        "recognized_text (string), stroke_corrections (array of "
        "{id, glyph (1 char), role (x_height|ascender|descender|cap|operator|accent_dot|diagram), "
        "oversized_or_misplaced (bool), target_height_ratio (number)}).\n"
        + json.dumps(summary)
    )

    body = json.dumps(
        {
            "contents": [{"parts": [{"text": prompt}]}],
            "generationConfig": {"responseMimeType": "application/json"},
        }
    ).encode("utf-8")

    url = (
        f"https://generativelanguage.googleapis.com/v1beta/models/"
        f"{GEMINI_MODEL}:generateContent?key={GEMINI_API_KEY}"
    )
    req = urllib.request.Request(
        url, data=body, headers={"Content-Type": "application/json"}, method="POST"
    )
    try:
        with urllib.request.urlopen(req, timeout=4.0) as resp:
            data = json.loads(resp.read().decode("utf-8"))
            text = data["candidates"][0]["content"]["parts"][0]["text"]
            parsed = json.loads(text)
            return {
                "cluster_id": payload.get("cluster_id", 0),
                "recognized_text": parsed.get("recognized_text"),
                "latex": None,
                "confidence": 0.92,
                "stroke_corrections": parsed.get("stroke_corrections", []),
            }
    except (urllib.error.URLError, KeyError, json.JSONDecodeError, TimeoutError):
        return fallback_geometric_analysis(payload)


def main():
    if os.path.exists(SOCK_PATH):
        os.unlink(SOCK_PATH)

    srv = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)
    srv.bind(SOCK_PATH)
    srv.listen(8)
    print(f"[caligraph-ai-daemon] Listening on {SOCK_PATH}", flush=True)

    try:
        while True:
            conn, _ = srv.accept()
            with conn:
                buf = b""
                while not buf.endswith(b"\n"):
                    chunk = conn.recv(65536)
                    if not chunk:
                        break
                    buf += chunk
                if not buf.strip():
                    continue
                try:
                    payload = json.loads(buf.decode("utf-8"))
                    result = query_gemini(payload)
                    conn.sendall((json.dumps(result) + "\n").encode("utf-8"))
                except Exception as exc:
                    print(f"[caligraph-ai-daemon] error: {exc}", file=sys.stderr)
    finally:
        srv.close()
        if os.path.exists(SOCK_PATH):
            os.unlink(SOCK_PATH)


if __name__ == "__main__":
    main()
