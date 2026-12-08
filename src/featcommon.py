"""
Shared helpers for the batch feature extractors (numpy only).

- read manifest.csv
- resolve image paths (Windows/WSL differences are absorbed by --orig-root / --synth-root)
- resumable feature store: re-running skips images that were already processed
"""

import csv
import os
import time

import numpy as np


def load_manifest(path):
    with open(path, newline="", encoding="utf-8-sig") as f:
        return list(csv.DictReader(f))


def resolve_path(row, orig_root, synth_root):
    root = orig_root if row["dataset"] == "orig" else synth_root
    return os.path.join(root, *row["relpath"].split("/"))


class FeatureStore:
    """key -> 특징 벡터 저장소. <out_dir>/<name>.npz 와 <name>_failed.csv 로 저장."""

    def __init__(self, out_dir, name, retry_failed=False):
        os.makedirs(out_dir, exist_ok=True)
        self.npz_path = os.path.join(out_dir, f"{name}.npz")
        self.fail_path = os.path.join(out_dir, f"{name}_failed.csv")
        self.feats = {}
        self.failed = {}
        self.dirty = 0

        if os.path.exists(self.npz_path):
            d = np.load(self.npz_path, allow_pickle=False)
            for k, v in zip(d["keys"], d["feats"]):
                self.feats[str(k)] = v
        if os.path.exists(self.fail_path) and not retry_failed:
            with open(self.fail_path, newline="", encoding="utf-8-sig") as f:
                for r in csv.reader(f):
                    if r:
                        self.failed[r[0]] = r[1] if len(r) > 1 else ""

    def done(self, key):
        return key in self.feats or key in self.failed

    def add(self, key, vec):
        self.feats[key] = np.asarray(vec, dtype=np.float32).ravel()
        self.dirty += 1

    def fail(self, key, reason):
        self.failed[key] = reason
        self.dirty += 1

    def save(self):
        if self.feats:
            keys = np.array(list(self.feats.keys()))
            feats = np.stack(list(self.feats.values()))
        else:
            keys = np.array([], dtype="U1")
            feats = np.zeros((0, 1), dtype=np.float32)
        tmp = self.npz_path + ".tmp.npz"
        np.savez(tmp, keys=keys, feats=feats)
        os.replace(tmp, self.npz_path)
        with open(self.fail_path, "w", newline="", encoding="utf-8-sig") as f:
            csv.writer(f).writerows(self.failed.items())
        self.dirty = 0


def run_batch(rows, store, extract_fn, orig_root, synth_root,
              datasets=("orig", "synth"), limit=0, save_every=200, max_rank=0):
    """manifest 의 각 행에 extract_fn(path)->벡터 를 적용한다.
    extract_fn 이 예외를 던지면 해당 이미지는 실패로 기록하고 계속 진행한다."""
    todo = [r for r in rows if r["dataset"] in datasets and not store.done(r["key"])]
    if max_rank:  # 원본은 인당 rank < max_rank 인 프레임만 (rank는 표정/각도 코드를 번갈아 가며 매긴 순번)
        todo = [r for r in todo if r["dataset"] == "synth" or int(r["rank"]) < max_rank]
    # 합성 먼저, 원본은 rank 낮은 순(=모든 ID를 골고루) -> 중간에 멈춰도 결과가 쓸모 있게
    todo.sort(key=lambda r: (r["dataset"] == "orig", int(r["rank"] or 0)))
    if limit:
        todo = todo[:limit]
    total = len(todo)
    print(f"처리 대상 {total}장 (이미 완료 {len(store.feats)}장, 실패 기록 {len(store.failed)}장)")
    t0 = time.time()
    try:
        for i, r in enumerate(todo, 1):
            path = resolve_path(r, orig_root, synth_root)
            try:
                vec = extract_fn(path)
            except KeyboardInterrupt:
                raise
            except Exception as e:  # noqa: BLE001 - 이미지 단위로 실패를 기록
                store.fail(r["key"], f"{type(e).__name__}: {e}")
            else:
                store.add(r["key"], vec)

            if i % 50 == 0 or i == total:
                el = time.time() - t0
                eta = el / i * (total - i)
                print(f"  [{i}/{total}] 경과 {el/60:.1f}분, 남은 예상 {eta/60:.1f}분, "
                      f"실패 {len(store.failed)}장", flush=True)
            if store.dirty >= save_every:
                store.save()
    finally:
        store.save()
        print(f"저장 완료: {store.npz_path} (성공 {len(store.feats)}, 실패 {len(store.failed)})")
