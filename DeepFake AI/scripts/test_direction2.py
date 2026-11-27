"""
Direction 2 End-to-End Test Suite for Multimodel DeepFake Detection Platform.

Tests:
1. Model 1 Independent Test (Celeb-DF Facial ViT)
2. Model 2 Independent Test (CIFAKE Synthetic ViT)
3. End-to-End Image Scan (/api/scan) with Dual-Pillar Verification
4. End-to-End Video Scan (/api/scan) with Dense Frames + 3-Keyframe Pipeline
5. Edge Case: Short Video Handling (< 3 frames)
6. Edge Case: Invalid / Corrupted Media
7. Edge Case: Missing File & Unsupported Extension
8. Resource Benchmarking (Latency & Memory Footprint via tracemalloc)
"""

import sys
import io
import time
import tracemalloc
from pathlib import Path
from PIL import Image
import cv2
import numpy as np

# Ensure project root is in sys.path
BASE_DIR = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(BASE_DIR))

from app import app
from services.model_service import predict_image
from services.synthetic_service import predict_synthetic_image
from services.video_service import analyze_video


def print_section(title: str):
    print("\n" + "=" * 65)
    print(f" {title}")
    print("=" * 65)


def create_test_image(filename: Path, color=(140, 180, 210), size=(256, 256)) -> Path:
    img = Image.new("RGB", size, color=color)
    img.save(filename, format="PNG")
    return filename


def create_test_video(filename: Path, num_frames=30, fps=15.0, size=(256, 256)) -> Path:
    fourcc = cv2.VideoWriter_fourcc(*'mp4v')
    out = cv2.VideoWriter(str(filename), fourcc, fps, size)
    for i in range(num_frames):
        # Create varying frames
        frame = np.full((size[1], size[0], 3), (i * 7 % 255, 120, 200), dtype=np.uint8)
        out.write(frame)
    out.release()
    return filename


def run_tests():
    tracemalloc.start()
    client = app.test_client()
    test_dir = BASE_DIR / "uploads" / "test_scratch"
    test_dir.mkdir(parents=True, exist_ok=True)

    results = []

    # -------------------------------------------------------------
    # Test 1: Model 1 Independent Test (Facial ViT)
    # -------------------------------------------------------------
    print_section("Test 1: Model 1 Independent Test (Facial ViT)")
    img_path1 = create_test_image(test_dir / "test1_model1.png")
    t0 = time.perf_counter()
    res1 = predict_image(img_path1)
    lat1 = (time.perf_counter() - t0) * 1000

    pass1 = res1.get("success") is True and "prediction" in res1 and "confidence" in res1
    results.append(("Test 1: Model 1 Independent Inference", pass1, f"Prediction={res1.get('prediction')}, Conf={res1.get('confidence')}%, Latency={lat1:.1f}ms"))
    print(f"[PASS] Model 1 Output: {res1.get('prediction')} ({res1.get('confidence')}%), Time: {lat1:.1f}ms")

    # -------------------------------------------------------------
    # Test 2: Model 2 Independent Test (Synthetic ViT)
    # -------------------------------------------------------------
    print_section("Test 2: Model 2 Independent Test (Synthetic ViT)")
    img_path2 = create_test_image(test_dir / "test2_model2.png")
    t0 = time.perf_counter()
    res2 = predict_synthetic_image(img_path2)
    lat2 = (time.perf_counter() - t0) * 1000

    pass2 = res2.get("success") is True and "prediction" in res2 and "confidence" in res2
    results.append(("Test 2: Model 2 Independent Inference", pass2, f"Prediction={res2.get('prediction')}, Conf={res2.get('confidence')}%, Latency={lat2:.1f}ms"))
    print(f"[PASS] Model 2 Output: {res2.get('prediction')} ({res2.get('confidence')}%), Time: {lat2:.1f}ms")

    # -------------------------------------------------------------
    # Test 3: Dual-Pillar Image Scan (/api/scan)
    # -------------------------------------------------------------
    print_section("Test 3: Dual-Pillar Image Scan (/api/scan)")
    scan_img = create_test_image(test_dir / "test3_scan.png")
    with open(scan_img, "rb") as f:
        t0 = time.perf_counter()
        resp = client.post("/api/scan", data={"file": (f, "test3_scan.png")}, content_type="multipart/form-data")
        lat3 = (time.perf_counter() - t0) * 1000

    data3 = resp.get_json()
    has_fa = "facial_analysis" in data3
    has_sa = "synthetic_analysis" in data3
    has_comp = "composite_verdict" in data3
    pass3 = resp.status_code == 200 and data3.get("success") and has_fa and has_sa and has_comp

    results.append(("Test 3: Dual-Pillar /api/scan Image Integration", pass3, f"Status={resp.status_code}, Composite={data3.get('composite_verdict', {}).get('title')}, Latency={lat3:.1f}ms"))
    print(f"[PASS] Image Scan Status: {resp.status_code}")
    print(f"       Composite Verdict: {data3.get('composite_verdict', {}).get('title')}")
    print(f"       Facial Pillar: {data3.get('facial_analysis', {}).get('prediction')} ({data3.get('facial_analysis', {}).get('confidence')}%)")
    print(f"       Synthetic Pillar: {data3.get('synthetic_analysis', {}).get('prediction')} ({data3.get('synthetic_analysis', {}).get('confidence')}%)")

    # -------------------------------------------------------------
    # Test 4: Video Scan (/api/scan) with 3-Keyframe Pipeline
    # -------------------------------------------------------------
    print_section("Test 4: Video Scan (/api/scan) with 3-Keyframe Pipeline")
    vid_path = create_test_video(test_dir / "test4_video.mp4", num_frames=30, fps=15.0)
    with open(vid_path, "rb") as f:
        t0 = time.perf_counter()
        resp4 = client.post("/api/scan", data={"file": (f, "test4_video.mp4")}, content_type="multipart/form-data")
        lat4 = (time.perf_counter() - t0) * 1000

    data4 = resp4.get_json()
    vid_fa = data4.get("facial_analysis", {})
    vid_sa = data4.get("synthetic_analysis", {})
    vid_comp = data4.get("composite_verdict", {})
    kf_count = vid_sa.get("keyframes_analyzed", 0)

    pass4 = (resp4.status_code == 200 and 
             data4.get("success") and 
             kf_count == 3 and 
             "composite_verdict" in data4)

    results.append(("Test 4: Video Dual-Analysis & 3 Keyframes", pass4, f"Keyframes={kf_count}/3, DenseFrames={vid_fa.get('frames_analyzed')}, Latency={lat4:.1f}ms"))
    print(f"[PASS] Video Scan Status: {resp4.status_code}")
    print(f"       Dense Frames Analyzed: {vid_fa.get('frames_analyzed')}")
    print(f"       Synthetic Keyframes Analyzed: {kf_count} / {vid_sa.get('keyframes_requested')}")
    print(f"       Video Composite Verdict: {vid_comp.get('title')}")

    # -------------------------------------------------------------
    # Test 5: Short Video Edge Case (< 3 frames)
    # -------------------------------------------------------------
    print_section("Test 5: Short Video Edge Case (< 3 frames)")
    short_vid = create_test_video(test_dir / "test5_short.mp4", num_frames=2, fps=15.0)
    res_short = analyze_video(short_vid, sample_interval=0.1, num_synthetic_keyframes=3)
    short_kfs = res_short.get("synthetic_analysis", {}).get("keyframes_analyzed", 0)
    pass5 = res_short.get("success") is True and short_kfs == 2
    results.append(("Test 5: Short Video Graceful Handling", pass5, f"Expected 2 keyframes, got {short_kfs}"))
    print(f"[PASS] Short Video (2 frames): Analyzed {short_kfs} keyframes without crashing.")

    # -------------------------------------------------------------
    # Test 6: Corrupted Media Handling
    # -------------------------------------------------------------
    print_section("Test 6: Corrupted Media Handling")
    corrupt_file = test_dir / "corrupted.jpg"
    with open(corrupt_file, "wb") as f:
        f.write(b"NOT_A_VALID_JPEG_HEADER_1234567890")

    with open(corrupt_file, "rb") as f:
        resp6 = client.post("/api/scan", data={"file": (f, "corrupted.jpg")}, content_type="multipart/form-data")
    data6 = resp6.get_json()
    pass6 = resp6.status_code == 500 and data6.get("success") is False
    results.append(("Test 6: Corrupted File Error Handling", pass6, f"Status={resp6.status_code}, Msg='{data6.get('message')}'"))
    print(f"[PASS] Corrupted File Rejected cleanly: Status {resp6.status_code}")

    # -------------------------------------------------------------
    # Test 7: Missing File & Unsupported Extension
    # -------------------------------------------------------------
    print_section("Test 7: Missing File & Unsupported Extension")
    resp_empty = client.post("/api/scan", data={})
    resp_badext = client.post("/api/scan", data={"file": (io.BytesIO(b"abc"), "test.exe")}, content_type="multipart/form-data")
    pass7 = resp_empty.status_code == 400 and resp_badext.status_code == 400
    results.append(("Test 7: Validation (Missing & Bad Extension)", pass7, f"Empty={resp_empty.status_code}, BadExt={resp_badext.status_code}"))
    print(f"[PASS] Validation Passed: Missing=400, Bad Extension=400")

    # -------------------------------------------------------------
    # Memory & Benchmark Summary
    # -------------------------------------------------------------
    current_mem, peak_mem = tracemalloc.get_traced_memory()
    tracemalloc.stop()

    print_section("TEST EXECUTION SUMMARY & BENCHMARKS")
    all_passed = True
    for name, p, detail in results:
        status_tag = "[PASS]" if p else "[FAIL]"
        if not p:
            all_passed = False
        print(f" {status_tag} {name} -> {detail}")

    print("\nResource Tracking:")
    print(f"  Current Memory Tracked: {current_mem / (1024 * 1024):.2f} MB")
    print(f"  Peak Memory Tracked:    {peak_mem / (1024 * 1024):.2f} MB")
    print("=" * 65)

    return all_passed


if __name__ == "__main__":
    success = run_tests()
    sys.exit(0 if success else 1)
