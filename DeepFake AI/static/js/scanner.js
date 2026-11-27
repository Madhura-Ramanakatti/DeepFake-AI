document.addEventListener("DOMContentLoaded", () => {
    const fileInput = document.getElementById("media-file");
    const fileName = document.getElementById("file-name");
    const uploadForm = document.getElementById("upload-form");
    const analyzeButton = document.getElementById("analyze-button");

    const previewContainer = document.getElementById("preview-container");
    const imagePreview = document.getElementById("image-preview");
    const videoPreview = document.getElementById("video-preview");
    const resultMessage = document.getElementById("result-message");

    let previewUrl = null;

    fileInput.addEventListener("change", () => {
        const file = fileInput.files[0];

        resultMessage.innerHTML = "";
        imagePreview.hidden = true;
        videoPreview.hidden = true;
        previewContainer.hidden = true;

        if (previewUrl) {
            URL.revokeObjectURL(previewUrl);
            previewUrl = null;
        }

        if (!file) {
            fileName.textContent = "No file selected";
            return;
        }

        const isImage = file.type.startsWith("image/");
        const isVideo = file.type.startsWith("video/");

        if (!isImage && !isVideo) {
            fileInput.value = "";
            fileName.textContent = "No file selected";
            resultMessage.innerHTML =
                '<span style="color: #ff6b81;">Please select a supported image or video file.</span>';
            return;
        }

        const maxSize = 50 * 1024 * 1024; // 50 MB (matches Flask server limit)

        if (file.size > maxSize) {
            fileInput.value = "";
            fileName.textContent = "No file selected";
            resultMessage.innerHTML =
                '<span style="color: #ff6b81;">The file is too large. Please select a file under 50 MB.</span>';
            return;
        }

        fileName.textContent =
            `${file.name} (${(file.size / (1024 * 1024)).toFixed(2)} MB)`;

        previewUrl = URL.createObjectURL(file);

        if (isImage) {
            imagePreview.src = previewUrl;
            imagePreview.hidden = false;
        } else {
            videoPreview.src = previewUrl;
            videoPreview.hidden = false;
        }

        previewContainer.hidden = false;
        resultMessage.innerHTML =
            '<span style="color: var(--muted);">File ready. Click <strong>"Prepare Analysis →"</strong> to run dual-model detection.</span>';
    });

    uploadForm.addEventListener("submit", async (event) => {
        event.preventDefault();

        const file = fileInput.files[0];

        if (!file) {
            resultMessage.innerHTML =
                '<span style="color: #ff6b81;">Please choose an image or video before continuing.</span>';
            return;
        }

        const isVideo = file.type.startsWith("video/");
        analyzeButton.disabled = true;
        analyzeButton.textContent = isVideo
            ? "Extracting frames & running dual analysis..."
            : "Running dual-pillar AI analysis...";

        resultMessage.innerHTML = isVideo
            ? '<div style="padding: 14px; color: var(--accent-light);">Extracting dense video frames + 3 distributed keyframes across two neural networks... This may take a few moments.</div>'
            : '<div style="padding: 14px; color: var(--accent-light);">Running dual Vision Transformer inference (Facial Integrity + Generative AI Detection)...</div>';

        try {
            const formData = new FormData();
            formData.append("file", file);

            const response = await fetch("/api/scan", {
                method: "POST",
                body: formData
            });

            const data = await response.json();

            if (!response.ok || !data.success) {
                const errorMsg = data.message || "An unexpected error occurred during analysis.";
                resultMessage.innerHTML = `
                    <div style="padding: 16px; border-radius: 10px; background: rgba(255, 107, 129, 0.1); border: 1px solid rgba(255, 107, 129, 0.3); color: #ff6b81; text-align: left;">
                        <strong>Analysis Failed:</strong> ${errorMsg}
                    </div>
                `;
                return;
            }

            // -------------------------------------------------------------
            // RENDER IMAGE RESULTS (DUAL-PILLARS)
            // -------------------------------------------------------------
            if (data.media_type === "image") {
                const fa = data.facial_analysis || {};
                const sa = data.synthetic_analysis || {};
                const comp = data.composite_verdict || {};

                const fIsReal = fa.prediction === "REAL";
                const fColor = fIsReal ? "#42dfd0" : "#ff6b81";
                const fBg = fIsReal ? "rgba(66, 223, 208, 0.12)" : "rgba(255, 107, 129, 0.12)";
                const fBorder = fIsReal ? "rgba(66, 223, 208, 0.35)" : "rgba(255, 107, 129, 0.35)";

                const sIsReal = sa.prediction === "REAL_PHOTO";
                const sColor = sIsReal ? "#42dfd0" : "#a29bfe";
                const sBg = sIsReal ? "rgba(66, 223, 208, 0.12)" : "rgba(162, 155, 254, 0.15)";
                const sBorder = sIsReal ? "rgba(66, 223, 208, 0.35)" : "rgba(162, 155, 254, 0.4)";

                resultMessage.innerHTML = `
                    <div style="margin-top: 20px; text-align: left;">
                        <!-- Composite Verdict Banner -->
                        <div style="padding: 16px 20px; border-radius: 12px; background: rgba(24, 34, 53, 0.85); border: 1px solid var(--border); margin-bottom: 18px;">
                            <div style="display: flex; align-items: center; justify-content: space-between; margin-bottom: 6px; flex-wrap: wrap; gap: 8px;">
                                <span style="font-size: 11px; color: var(--muted); text-transform: uppercase; letter-spacing: 1.2px; font-weight: 700;">Composite Finding</span>
                                <span style="font-size: 12px; color: var(--accent-light);">Dual-Pillar Verified</span>
                            </div>
                            <h3 style="font-size: 18px; color: var(--text); margin-bottom: 6px;">
                                ${comp.title || data.prediction}
                            </h3>
                            <p style="color: var(--muted); font-size: 13px; line-height: 1.5; margin: 0;">
                                ${comp.explanation || data.message}
                            </p>
                        </div>

                        <!-- Two Separate Independent Result Cards -->
                        <div style="display: grid; grid-template-columns: repeat(auto-fit, minmax(280px, 1fr)); gap: 16px; margin-bottom: 14px;">
                            
                            <!-- Card 1: Facial Manipulation (Model 1) -->
                            <div style="padding: 18px; border-radius: 12px; background: var(--surface-light); border: 1px solid var(--border);">
                                <div style="display: flex; align-items: center; justify-content: space-between; margin-bottom: 10px; flex-wrap: wrap; gap: 6px;">
                                    <span style="font-size: 11px; color: var(--muted); text-transform: uppercase; letter-spacing: 1px; font-weight: 700;">Pillar 1: Facial Integrity</span>
                                    <span style="display: inline-block; padding: 4px 10px; border-radius: 16px; font-weight: 700; font-size: 11px; background: ${fBg}; color: ${fColor}; border: 1px solid ${fBorder};">
                                        ${fIsReal ? "✓ NO FACE TAMPERING" : "⚠ FACIAL DEEPFAKE"}
                                    </span>
                                </div>
                                <h4 style="font-size: 16px; color: var(--text); margin-bottom: 4px;">
                                    Facial Prediction: <span style="color: ${fColor}; font-weight: 800;">${fa.prediction || "N/A"}</span>
                                </h4>
                                <p style="color: var(--muted); font-size: 13px; margin-bottom: 10px;">
                                    Model Confidence: <strong style="color: var(--text);">${fa.confidence || 0}%</strong>
                                </p>
                                <div style="background: rgba(0,0,0,0.3); border-radius: 6px; height: 8px; overflow: hidden; margin-bottom: 12px; border: 1px solid var(--border);">
                                    <div style="height: 100%; width: ${fa.confidence || 0}%; background: ${fColor}; transition: width 0.6s ease;"></div>
                                </div>
                                <div style="display: flex; justify-content: space-between; font-size: 12px; color: var(--muted); border-top: 1px solid rgba(255,255,255,0.06); padding-top: 8px;">
                                    <span>Real: <strong style="color: var(--text);">${((fa.probabilities?.real || 0) * 100).toFixed(1)}%</strong></span>
                                    <span>Fake (Swap): <strong style="color: var(--text);">${((fa.probabilities?.fake || 0) * 100).toFixed(1)}%</strong></span>
                                </div>
                                <p style="font-size: 11px; color: var(--muted); margin-top: 10px; border-top: 1px solid rgba(255,255,255,0.06); padding-top: 6px;">
                                    * Evaluates facial boundary splicing and face-swap manipulation (Celeb-DF ViT).
                                </p>
                            </div>

                            <!-- Card 2: AI Generation (Model 2) -->
                            <div style="padding: 18px; border-radius: 12px; background: var(--surface-light); border: 1px solid var(--border);">
                                <div style="display: flex; align-items: center; justify-content: space-between; margin-bottom: 10px; flex-wrap: wrap; gap: 6px;">
                                    <span style="font-size: 11px; color: var(--muted); text-transform: uppercase; letter-spacing: 1px; font-weight: 700;">Pillar 2: AI Generation</span>
                                    <span style="display: inline-block; padding: 4px 10px; border-radius: 16px; font-weight: 700; font-size: 11px; background: ${sBg}; color: ${sColor}; border: 1px solid ${sBorder};">
                                        ${sIsReal ? "✓ REAL PHOTO" : "⚠ AI-GENERATED"}
                                    </span>
                                </div>
                                <h4 style="font-size: 16px; color: var(--text); margin-bottom: 4px;">
                                    AI Prediction: <span style="color: ${sColor}; font-weight: 800;">${sa.prediction || "N/A"}</span>
                                </h4>
                                <p style="color: var(--muted); font-size: 13px; margin-bottom: 10px;">
                                    Model Confidence: <strong style="color: var(--text);">${sa.confidence || 0}%</strong>
                                </p>
                                <div style="background: rgba(0,0,0,0.3); border-radius: 6px; height: 8px; overflow: hidden; margin-bottom: 12px; border: 1px solid var(--border);">
                                    <div style="height: 100%; width: ${sa.confidence || 0}%; background: ${sColor}; transition: width 0.6s ease;"></div>
                                </div>
                                <div style="display: flex; justify-content: space-between; font-size: 12px; color: var(--muted); border-top: 1px solid rgba(255,255,255,0.06); padding-top: 8px;">
                                    <span>Real Photo: <strong style="color: var(--text);">${((sa.probabilities?.real_photo || 0) * 100).toFixed(1)}%</strong></span>
                                    <span>AI Generated: <strong style="color: var(--text);">${((sa.probabilities?.ai_generated || 0) * 100).toFixed(1)}%</strong></span>
                                </div>
                                <p style="font-size: 11px; color: var(--muted); margin-top: 10px; border-top: 1px solid rgba(255,255,255,0.06); padding-top: 6px;">
                                    * Evaluates full-canvas diffusion synthesis & AI art patterns (CIFAKE ViT).
                                </p>
                            </div>

                        </div>

                        <div style="font-size: 12px; color: var(--muted); text-align: right; padding-right: 4px;">
                            Total Inference Speed: <strong>${data.inference_time_ms || 0} ms</strong> (Both models evaluated independently; scores are never averaged)
                        </div>
                    </div>
                `;

            // -------------------------------------------------------------
            // RENDER VIDEO RESULTS (DUAL-PILLARS)
            // -------------------------------------------------------------
            } else if (data.media_type === "video") {
                const fa = data.facial_analysis || {};
                const sa = data.synthetic_analysis || {};
                const comp = data.composite_verdict || {};
                const s = data.summary || {};

                const fIsReal = fa.prediction === "REAL";
                const fColor = fIsReal ? "#42dfd0" : "#ff6b81";
                const fBg = fIsReal ? "rgba(66, 223, 208, 0.12)" : "rgba(255, 107, 129, 0.12)";
                const fBorder = fIsReal ? "rgba(66, 223, 208, 0.35)" : "rgba(255, 107, 129, 0.35)";

                const sIsReal = sa.prediction === "REAL_PHOTO";
                const sColor = sIsReal ? "#42dfd0" : "#a29bfe";
                const sBg = sIsReal ? "rgba(66, 223, 208, 0.12)" : "rgba(162, 155, 254, 0.15)";
                const sBorder = sIsReal ? "rgba(66, 223, 208, 0.35)" : "rgba(162, 155, 254, 0.4)";

                resultMessage.innerHTML = `
                    <div style="margin-top: 20px; text-align: left;">
                        <!-- Composite Verdict Banner -->
                        <div style="padding: 16px 20px; border-radius: 12px; background: rgba(24, 34, 53, 0.85); border: 1px solid var(--border); margin-bottom: 18px;">
                            <div style="display: flex; align-items: center; justify-content: space-between; margin-bottom: 6px; flex-wrap: wrap; gap: 8px;">
                                <span style="font-size: 11px; color: var(--muted); text-transform: uppercase; letter-spacing: 1.2px; font-weight: 700;">Video Composite Finding</span>
                                <span style="font-size: 12px; color: var(--accent-light);">Dual Analysis Active</span>
                            </div>
                            <h3 style="font-size: 18px; color: var(--text); margin-bottom: 6px;">
                                ${comp.title || data.prediction}
                            </h3>
                            <p style="color: var(--muted); font-size: 13px; line-height: 1.5; margin: 0;">
                                ${comp.explanation || data.message}
                            </p>
                        </div>

                        <!-- Two Separate Independent Result Cards -->
                        <div style="display: grid; grid-template-columns: repeat(auto-fit, minmax(280px, 1fr)); gap: 16px; margin-bottom: 14px;">
                            
                            <!-- Card 1: Facial Manipulation (Dense Sampling) -->
                            <div style="padding: 18px; border-radius: 12px; background: var(--surface-light); border: 1px solid var(--border);">
                                <div style="display: flex; align-items: center; justify-content: space-between; margin-bottom: 10px; flex-wrap: wrap; gap: 6px;">
                                    <span style="font-size: 11px; color: var(--muted); text-transform: uppercase; letter-spacing: 1px; font-weight: 700;">Pillar 1: Video Facial Integrity</span>
                                    <span style="display: inline-block; padding: 4px 10px; border-radius: 16px; font-weight: 700; font-size: 11px; background: ${fBg}; color: ${fColor}; border: 1px solid ${fBorder};">
                                        ${fIsReal ? "✓ NO FACE TAMPERING" : "⚠ FACIAL DEEPFAKE"}
                                    </span>
                                </div>
                                <h4 style="font-size: 16px; color: var(--text); margin-bottom: 4px;">
                                    Facial Verdict: <span style="color: ${fColor}; font-weight: 800;">${fa.prediction || "N/A"}</span>
                                </h4>
                                <p style="color: var(--muted); font-size: 13px; margin-bottom: 10px;">
                                    Model Confidence: <strong style="color: var(--text);">${fa.confidence || 0}%</strong>
                                </p>
                                <div style="background: rgba(0,0,0,0.3); border-radius: 6px; height: 8px; overflow: hidden; margin-bottom: 12px; border: 1px solid var(--border);">
                                    <div style="height: 100%; width: ${fa.confidence || 0}%; background: ${fColor}; transition: width 0.6s ease;"></div>
                                </div>

                                <div style="display: grid; grid-template-columns: 1fr 1fr; gap: 8px; padding: 10px; background: rgba(0,0,0,0.25); border-radius: 6px; font-size: 12px; border: 1px solid var(--border); margin-bottom: 10px;">
                                    <div><span style="color: var(--muted);">Duration:</span> <strong>${s.video_duration_seconds || 0}s</strong></div>
                                    <div><span style="color: var(--muted);">Dense Frames:</span> <strong>${fa.frames_analyzed || s.frames_analyzed || 0}</strong></div>
                                    <div><span style="color: var(--muted);">Tampered:</span> <strong style="color: ${fa.fake_frames > 0 ? '#ff6b81' : 'var(--text)'};">${fa.fake_frames || 0}</strong></div>
                                    <div><span style="color: var(--muted);">Ratio:</span> <strong>${fa.fake_frame_ratio || 0}%</strong></div>
                                </div>

                                <div style="display: flex; justify-content: space-between; font-size: 12px; color: var(--muted); border-top: 1px solid rgba(255,255,255,0.06); padding-top: 8px;">
                                    <span>Avg Real: <strong style="color: var(--text);">${((fa.probabilities?.real || 0) * 100).toFixed(1)}%</strong></span>
                                    <span>Avg Fake: <strong style="color: var(--text);">${((fa.probabilities?.fake || 0) * 100).toFixed(1)}%</strong></span>
                                </div>
                            </div>

                            <!-- Card 2: AI Generation (Distributed Keyframes) -->
                            <div style="padding: 18px; border-radius: 12px; background: var(--surface-light); border: 1px solid var(--border);">
                                <div style="display: flex; align-items: center; justify-content: space-between; margin-bottom: 10px; flex-wrap: wrap; gap: 6px;">
                                    <span style="font-size: 11px; color: var(--muted); text-transform: uppercase; letter-spacing: 1px; font-weight: 700;">Pillar 2: Video AI Generation</span>
                                    <span style="display: inline-block; padding: 4px 10px; border-radius: 16px; font-weight: 700; font-size: 11px; background: ${sBg}; color: ${sColor}; border: 1px solid ${sBorder};">
                                        ${sIsReal ? "✓ REAL PHOTOGRAPHY" : "⚠ AI-GENERATED"}
                                    </span>
                                </div>
                                <h4 style="font-size: 16px; color: var(--text); margin-bottom: 4px;">
                                    Synthetic Verdict: <span style="color: ${sColor}; font-weight: 800;">${sa.prediction || "N/A"}</span>
                                </h4>
                                <p style="color: var(--muted); font-size: 13px; margin-bottom: 10px;">
                                    Model Confidence: <strong style="color: var(--text);">${sa.confidence || 0}%</strong>
                                </p>
                                <div style="background: rgba(0,0,0,0.3); border-radius: 6px; height: 8px; overflow: hidden; margin-bottom: 12px; border: 1px solid var(--border);">
                                    <div style="height: 100%; width: ${sa.confidence || 0}%; background: ${sColor}; transition: width 0.6s ease;"></div>
                                </div>

                                <div style="padding: 10px; background: rgba(0,0,0,0.25); border-radius: 6px; font-size: 12px; border: 1px solid var(--border); margin-bottom: 10px;">
                                    <div style="display: flex; justify-content: space-between; margin-bottom: 4px;">
                                        <span style="color: var(--muted);">Keyframes Analyzed:</span>
                                        <strong>${sa.keyframes_analyzed || 0} of ${sa.keyframes_requested || 3} distributed frames</strong>
                                    </div>
                                    <div style="display: flex; justify-content: space-between;">
                                        <span style="color: var(--muted);">Keyframe Intervals:</span>
                                        <span>~15%, ~50%, ~85% duration</span>
                                    </div>
                                </div>

                                <div style="display: flex; justify-content: space-between; font-size: 12px; color: var(--muted); border-top: 1px solid rgba(255,255,255,0.06); padding-top: 8px;">
                                    <span>Avg Real Photo: <strong style="color: var(--text);">${((sa.probabilities?.real_photo || 0) * 100).toFixed(1)}%</strong></span>
                                    <span>Avg AI Generated: <strong style="color: var(--text);">${((sa.probabilities?.ai_generated || 0) * 100).toFixed(1)}%</strong></span>
                                </div>

                                <p style="font-size: 11px; color: var(--muted); margin-top: 10px; border-top: 1px solid rgba(255,255,255,0.06); padding-top: 6px; line-height: 1.4;">
                                    * ${sa.keyframe_scope_note || '3 sample frames evaluated.'}
                                </p>
                            </div>

                        </div>

                        <div style="font-size: 12px; color: var(--muted); text-align: right; padding-right: 4px;">
                            Total Analysis Time: <strong>${((data.inference_time_ms || 0) / 1000).toFixed(1)}s</strong> (Dense facial analysis + 3 keyframes evaluated independently)
                        </div>
                    </div>
                `;
            }

        } catch (error) {
            resultMessage.innerHTML = `
                <div style="padding: 16px; border-radius: 10px; background: rgba(255, 107, 129, 0.1); border: 1px solid rgba(255, 107, 129, 0.3); color: #ff6b81; text-align: left; margin-top: 15px;">
                    <strong>Connection Error:</strong> Could not reach backend server. Please verify Flask application is running.
                </div>
            `;
        } finally {
            analyzeButton.disabled = false;
            analyzeButton.textContent = "Prepare Analysis →";
        }
    });

    window.addEventListener("beforeunload", () => {
        if (previewUrl) {
            URL.revokeObjectURL(previewUrl);
        }
    });
});
