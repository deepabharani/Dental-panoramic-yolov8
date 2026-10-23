"""
inference.py
------------
Two-stage dental abnormality detection pipeline with LLM clinical summary.

Stage 1 — Tooth Enumeration Model:
    Detects all visible teeth and assigns FDI numbers.
    Infers missing teeth from expected vs detected positions.
    Removes duplicate detections — keeps highest confidence per tooth.

Stage 2 — Disease Detection Model:
    Detects dental pathologies — caries, deep caries,
    impaction, periapical lesion.

Stage 3 — Matching:
    Matches each pathology bounding box to the nearest
    tooth number using IoU and centre distance fallback.

Stage 4 — Structured Report Generation:
    Text report with confidence scores for detected teeth,
    low confidence warnings, and pathology findings.

Stage 5 — LLM Clinical Summary (optional):
    Passes structured findings to GPT-4o-mini for a
    clinical narrative with priority findings and
    suggested follow-up. Requires OpenAI API key.

Dataset: DENTEX (Hamamci et al., 2023), CC BY-NC-SA 4.0.
Non-commercial research use only.
Author: Deepa Bharani
"""

import os
import cv2
from datetime import datetime
from ultralytics import YOLO

# ── class mappings ───────────────────────────────────────────────────────────

DISEASE_CLASS_NAMES = {
    0: 'Impacted',
    1: 'Caries',
    2: 'Periapical Lesion',
    3: 'Deep Caries'
}

FDI_MAP = {
    0:'11', 1:'12', 2:'13', 3:'14', 4:'15', 5:'16', 6:'17', 7:'18',
    8:'21', 9:'22', 10:'23', 11:'24', 12:'25', 13:'26', 14:'27', 15:'28',
    16:'31', 17:'32', 18:'33', 19:'34', 20:'35', 21:'36', 22:'37', 23:'38',
    24:'41', 25:'42', 26:'43', 27:'44', 28:'45', 29:'46', 30:'47', 31:'48'
}

ALL_TEETH = [
    '11','12','13','14','15','16','17','18',
    '21','22','23','24','25','26','27','28',
    '31','32','33','34','35','36','37','38',
    '41','42','43','44','45','46','47','48'
]

# ── helper functions ─────────────────────────────────────────────────────────

def _get_iou(box1, box2):
    """Calculate IoU between two boxes in [x1,y1,x2,y2] format"""
    x1 = max(box1[0], box2[0])
    y1 = max(box1[1], box2[1])
    x2 = min(box1[2], box2[2])
    y2 = min(box1[3], box2[3])
    intersection = max(0, x2 - x1) * max(0, y2 - y1)
    area1 = (box1[2] - box1[0]) * (box1[3] - box1[1])
    area2 = (box2[2] - box2[0]) * (box2[3] - box2[1])
    union = area1 + area2 - intersection
    return intersection / union if union > 0 else 0


def _remove_duplicate_teeth(teeth_with_boxes):
    """
    For each FDI tooth number keep only the detection
    with the highest confidence score.
    """
    best_per_fdi = {}
    for tooth in teeth_with_boxes:
        fdi = tooth['fdi']
        if fdi not in best_per_fdi:
            best_per_fdi[fdi] = tooth
        else:
            if tooth['confidence'] > best_per_fdi[fdi]['confidence']:
                best_per_fdi[fdi] = tooth
    return list(best_per_fdi.values())


def apply_clahe(image_path):
    """
    Apply CLAHE (Contrast Limited Adaptive Histogram Equalization)
    to improve visibility of teeth in low contrast X-rays.
    Works on grayscale — preserves radiographic appearance.

    Args:
        image_path: path to image file

    Returns:
        path to a new temporary enhanced image. The original file is
        never modified. The caller should delete the temporary file.
    """
    import tempfile

    img = cv2.imread(image_path)
    if img is None:
        return image_path

    # convert to LAB colour space to apply CLAHE only to luminance
    lab = cv2.cvtColor(img, cv2.COLOR_BGR2LAB)
    l_channel, a_channel, b_channel = cv2.split(lab)

     # clip top 1% brightness to reduce metallic artifact dominance
    # this helps when bright fillings dominate the image
    #p99 = np.percentile(l_channel, 99)
    #if p99 > 0:
        #l_channel = np.clip(l_channel, 0, p99)
        #l_channel = ((l_channel / p99) * 255).astype(np.uint8)


    # apply CLAHE to luminance channel
    clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8))
    l_enhanced = clahe.apply(l_channel)

    # merge back and convert to BGR
    lab_enhanced = cv2.merge([l_enhanced, a_channel, b_channel])
    enhanced_img = cv2.cvtColor(lab_enhanced, cv2.COLOR_LAB2BGR)

    # write to a new temporary file so the original image is not overwritten
    tmp = tempfile.NamedTemporaryFile(suffix=".png", delete=False)
    tmp.close()
    cv2.imwrite(tmp.name, enhanced_img)
    return tmp.name


def _generate_structured_report(image_path, teeth, missing, findings):
    """
    Generate structured clinical text report with confidence scores.
    """
    report = []
    report.append("=" * 60)
    report.append("DENTAL ABNORMALITY DETECTION REPORT")
    report.append("=" * 60)
    report.append(f"Image:     {os.path.basename(image_path)}")
    report.append(f"Generated: {datetime.now().strftime('%d %B %Y %H:%M')}")
    report.append("Model:     DentEX-YOLOv8 Two-Stage Pipeline")
    report.append(
        "Version:   YOLOv8s | "
        "Disease (mAP50: 0.558) | "
        "Enumeration (mAP50: 0.942)"
    )
    report.append("")

    # teeth detected by quadrant with confidence scores
    report.append("TEETH DETECTED:")
    by_quadrant = {1: [], 2: [], 3: [], 4: []}
    for tooth in teeth:
        q = int(tooth['fdi'][0])
        by_quadrant[q].append(tooth)

    for q in range(1, 5):
        q_names = {
            1: "Upper Right", 2: "Upper Left",
            3: "Lower Left",  4: "Lower Right"
        }
        if by_quadrant[q]:
            sorted_teeth = sorted(by_quadrant[q], key=lambda x: x['fdi'])
            teeth_str = ', '.join(
                f"{t['fdi']} ({t['confidence']*100:.0f}%)"
                for t in sorted_teeth
            )
            report.append(f"  Quadrant {q} ({q_names[q]}): {teeth_str}")
        else:
            report.append(f"  Quadrant {q} ({q_names[q]}): None detected")
    report.append("")

    # low confidence warning
    low_conf_teeth = [t for t in teeth if t['confidence'] < 0.50]
    if low_conf_teeth:
        report.append(
            "  Note: Teeth below 50% confidence "
            "should be verified clinically:"
        )
        for t in sorted(low_conf_teeth, key=lambda x: x['confidence']):
            report.append(
                f"    - Tooth {t['fdi']} -- "
                f"{t['confidence']*100:.0f}% confidence"
            )
        report.append("")

    # missing teeth by quadrant
    report.append("MISSING / NOT DETECTED:")
    if missing:
        missing_by_q = {1: [], 2: [], 3: [], 4: []}
        for t in missing:
            missing_by_q[int(t[0])].append(t)
        for q in range(1, 5):
            if missing_by_q[q]:
                report.append(
                    f"  Quadrant {q}: "
                    f"{', '.join(sorted(missing_by_q[q]))}"
                )
    else:
        report.append("  None -- full dentition detected")
    report.append("")

    # pathology findings
    report.append("PATHOLOGY FINDINGS:")
    if findings:
        findings_sorted = sorted(findings, key=lambda x: x['tooth'])
        for f in findings_sorted:
            report.append(
                f"  * Tooth {f['tooth']:>2} -- "
                f"{f['pathology']:<20} "
                f"(Confidence: {f['confidence']*100:.0f}%)"
            )
    else:
        report.append(
            "  No pathologies detected above confidence threshold"
        )
    report.append("")

    # summary
    report.append("SUMMARY:")
    report.append(f"  Total teeth detected:      {len(teeth)}")
    report.append(f"  Missing / not detected:    {len(missing)}")
    report.append(f"  Total pathologies flagged: {len(findings)}")
    if low_conf_teeth:
        report.append(
            f"  Low confidence detections: "
            f"{len(low_conf_teeth)} (verify clinically)"
        )
    report.append("")
    report.append("=" * 60)
    report.append("DISCLAIMER: This report is generated by an AI research")
    report.append("tool for educational and research purposes only.")
    report.append("Not for clinical diagnosis. All findings must be")
    report.append("verified by a qualified dental professional.")
    report.append("=" * 60)

    return '\n'.join(report)


def generate_llm_clinical_summary(detected_fdi, missing, findings, api_key):
    """
    Generate a clinical narrative summary using GPT-4o-mini.
    """
    try:
        from openai import OpenAI
    except ImportError:
        return (
            "LLM summary unavailable -- "
            "install openai: pip install openai"
        )

    client = OpenAI(api_key=api_key)

    findings_text = f"Teeth detected: {', '.join(sorted(detected_fdi))}\n"
    if missing:
        findings_text += (
            f"Missing / not detected: {', '.join(sorted(missing))}\n"
        )
    else:
        findings_text += "Missing / not detected: None\n"

    findings_text += "\nPathology findings:\n"
    if findings:
        for f in sorted(findings, key=lambda x: x['tooth']):
            findings_text += (
                f"- Tooth {f['tooth']}: {f['pathology']} "
                f"(confidence {f['confidence']*100:.0f}%)\n"
            )
    else:
        findings_text += "- No pathologies detected\n"

    prompt = f"""You are a dental report writer summarising the output of an automated detection model for a qualified dentist.

The findings below come from a research model with limited accuracy, and each
finding has a confidence value. Findings below 50% confidence are low-confidence
and may be false detections.

Write a short structured summary with exactly three sections:

1. CLINICAL OBSERVATIONS
Describe what the model flagged, using FDI tooth notation. Say "flagged" or
"detected by the model", not "observed" or "present". Comment on the overall
pattern and on any tooth the model did not detect.

2. PRIORITY FINDINGS
List the flagged findings in order of detection confidence, highest first, and
state each confidence. Describe low-confidence findings (below 50%) as
"possible" and say they need verification. Use language like "suggestive of" or
"warrants investigation". Do not make diagnoses, and do not use words such as
"urgent" or "immediate".

3. SUGGESTED FOLLOW-UP
Suggest only that the flagged teeth are checked clinically and radiographically.
Do not recommend specific treatment.

Keep the entire summary under 250 words.
Use professional dental terminology.

AI Detection Findings:
{findings_text}

End with exactly this disclaimer on a new line:
"Note: This summary is AI-generated based on automated image analysis. All findings must be clinically verified by a qualified dental professional before any treatment decisions are made."
"""

    try:
        response = client.chat.completions.create(
            model="gpt-4o-mini",
            messages=[
                {
                    "role": "system",
                    "content": (
                        "You are a professional dental clinical report "
                        "writer. You write concise, accurate clinical "
                        "summaries in professional dental language."
                    )
                },
                {
                    "role": "user",
                    "content": prompt
                }
            ],
            max_tokens=600,
            temperature=0.3
        )
        return response.choices[0].message.content

    except Exception as e:
        return f"LLM summary unavailable: {str(e)}"


# ── main detector class ───────────────────────────────────────────────────────

class DentalDetector:
    """
    Loads both models once and reuses them for multiple inferences.
    Loading models is expensive -- always reuse this object.
    """

    def __init__(self, disease_weights, enum_weights):
        print("Loading disease model...")
        self.disease_model = YOLO(disease_weights)
        print("Loading enumeration model...")
        self.enum_model    = YOLO(enum_weights)
        print("Both models loaded successfully")

    def run(
        self,
        image_path,
        enum_conf=0.20,
        disease_conf=0.30,
        openai_api_key=None,
        enhance_contrast=False
    ):
        """
        Run full pipeline on a single image.

        Args:
            image_path:       path to panoramic X-ray image
            enum_conf:        confidence threshold for enumeration model
                              lower = detects more teeth, default 0.20
            disease_conf:     confidence threshold for disease model
                              lower = detects more pathologies, default 0.30
            openai_api_key:   optional OpenAI API key for LLM summary
            enhance_contrast: apply CLAHE before inference
                              helps with low contrast external X-rays

        Returns:
            dict with keys:
                teeth               -- list of detected tooth dicts
                missing             -- list of missing FDI strings
                findings            -- list of matched pathology dicts
                detected_fdi        -- list of detected FDI strings
                structured_report   -- formatted text report string
                llm_summary         -- LLM clinical summary string or None
                full_report         -- structured + LLM combined
                enum_annotated      -- annotated enumeration image (numpy RGB)
                disease_annotated   -- annotated disease image (numpy RGB)
        """

        # optional contrast enhancement for external X-rays
        # (works on a temporary copy; the original image is never changed)
        original_path = image_path
        temp_path = None
        if enhance_contrast:
            print("  Applying CLAHE contrast enhancement...")
            image_path = apply_clahe(image_path)
            if image_path != original_path:
                temp_path = image_path

        # stage 1 -- enumeration (lower threshold to catch more teeth)
        enum_results = self.enum_model(image_path, conf=enum_conf)

        teeth_with_boxes = []
        for box in enum_results[0].boxes:
            class_id   = int(box.cls)
            confidence = float(box.conf)
            fdi        = FDI_MAP[class_id]
            bbox       = box.xyxy[0].tolist()
            teeth_with_boxes.append({
                'fdi'       : fdi,
                'confidence': confidence,
                'bbox'      : bbox
            })

        # remove duplicates -- keep highest confidence per tooth
        teeth_with_boxes = _remove_duplicate_teeth(teeth_with_boxes)

        detected_fdi = [t['fdi'] for t in teeth_with_boxes]
        missing      = [t for t in ALL_TEETH if t not in detected_fdi]

        # stage 2 -- disease detection
        disease_results = self.disease_model(image_path, conf=disease_conf)

        pathologies_with_boxes = []
        for box in disease_results[0].boxes:
            class_id   = int(box.cls)
            confidence = float(box.conf)
            pathology  = DISEASE_CLASS_NAMES[class_id]
            bbox       = box.xyxy[0].tolist()
            pathologies_with_boxes.append({
                'pathology' : pathology,
                'confidence': confidence,
                'bbox'      : bbox
            })

        # stage 3 -- match pathologies to teeth
        findings = []
        for path in pathologies_with_boxes:
            best_tooth     = None
            best_iou_score = 0

            for tooth in teeth_with_boxes:
                iou_score = _get_iou(path['bbox'], tooth['bbox'])
                if iou_score > best_iou_score:
                    best_iou_score = iou_score
                    best_tooth     = tooth['fdi']

            # fallback -- nearest tooth by centre distance
            if best_tooth is None or best_iou_score < 0.01:
                path_cx  = (path['bbox'][0] + path['bbox'][2]) / 2
                path_cy  = (path['bbox'][1] + path['bbox'][3]) / 2
                min_dist = float('inf')
                best_tooth = 'Unassigned'

                for tooth in teeth_with_boxes:
                    tooth_cx = (tooth['bbox'][0] + tooth['bbox'][2]) / 2
                    tooth_cy = (tooth['bbox'][1] + tooth['bbox'][3]) / 2
                    dist = ((path_cx - tooth_cx)**2 +
                            (path_cy - tooth_cy)**2) ** 0.5
                    if dist < min_dist:
                        min_dist   = dist
                        best_tooth = tooth['fdi']

            findings.append({
                'tooth'     : best_tooth,
                'pathology' : path['pathology'],
                'confidence': path['confidence'],
                'iou'       : best_iou_score
            })

        # stage 4 -- structured report
        structured_report = _generate_structured_report(
            original_path, teeth_with_boxes, missing, findings
        )

        # stage 5 -- llm clinical summary (optional)
        llm_summary = None
        if openai_api_key:
            print("  Generating LLM clinical summary...")
            llm_summary = generate_llm_clinical_summary(
                detected_fdi, missing, findings, openai_api_key
            )

        # combine into full report
        if llm_summary:
            full_report = (
                structured_report
                + "\n\n"
                + "=" * 60 + "\n"
                + "AI CLINICAL SUMMARY\n"
                + "=" * 60 + "\n"
                + llm_summary
            )
        else:
            full_report = structured_report

        # annotated images
        enum_annotated    = cv2.cvtColor(
            enum_results[0].plot(), cv2.COLOR_BGR2RGB)
        disease_annotated = cv2.cvtColor(
            disease_results[0].plot(), cv2.COLOR_BGR2RGB)

        # remove the temporary enhanced copy, if one was made
        if temp_path is not None and os.path.exists(temp_path):
            os.remove(temp_path)

        return {
            'teeth'             : teeth_with_boxes,
            'missing'           : missing,
            'findings'          : findings,
            'detected_fdi'      : detected_fdi,
            'structured_report' : structured_report,
            'llm_summary'       : llm_summary,
            'full_report'       : full_report,
            'enum_annotated'    : enum_annotated,
            'disease_annotated' : disease_annotated
        }

    def run_batch(
        self,
        image_folder,
        output_folder,
        enum_conf=0.20,
        disease_conf=0.30,
        openai_api_key=None,
        enhance_contrast=False
    ):
        """
        Run pipeline on all images in a folder.
        """
        os.makedirs(output_folder, exist_ok=True)

        valid_extensions = {'.png', '.jpg', '.jpeg'}
        image_files = [
            f for f in os.listdir(image_folder)
            if os.path.splitext(f)[1].lower() in valid_extensions
        ]

        if len(image_files) == 0:
            print(f"No images found in {image_folder}")
            return []

        print(f"Found {len(image_files)} images in {image_folder}")
        print(f"Results will be saved to: {output_folder}")
        print(f"Enumeration confidence: {enum_conf}")
        print(f"Disease confidence:     {disease_conf}")
        print(f"CLAHE enhancement:      {enhance_contrast}")
        if openai_api_key:
            print("LLM summaries: enabled")
        print("-" * 50)

        all_results = []

        for i, image_file in enumerate(image_files):
            image_path = os.path.join(image_folder, image_file)
            print(f"\n[{i+1}/{len(image_files)}] Processing: {image_file}")

            try:
                results = self.run(
                    image_path,
                    enum_conf=enum_conf,
                    disease_conf=disease_conf,
                    openai_api_key=openai_api_key,
                    enhance_contrast=enhance_contrast
                )

                stem = os.path.splitext(image_file)[0]

                cv2.imwrite(
                    os.path.join(output_folder, f"{stem}_enumeration.jpg"),
                    cv2.cvtColor(
                        results['enum_annotated'], cv2.COLOR_RGB2BGR)
                )
                cv2.imwrite(
                    os.path.join(output_folder, f"{stem}_disease.jpg"),
                    cv2.cvtColor(
                        results['disease_annotated'], cv2.COLOR_RGB2BGR)
                )
                with open(
                    os.path.join(output_folder, f"{stem}_report.txt"),
                    'w', encoding='utf-8'
                ) as f:
                    f.write(results['full_report'])

                print(f"  Teeth detected:  {len(results['teeth'])}")
                print(f"  Missing teeth:   {len(results['missing'])}")
                print(f"  Pathologies:     {len(results['findings'])}")

                low_conf = [
                    t for t in results['teeth']
                    if t['confidence'] < 0.50
                ]
                if low_conf:
                    print(
                        f"  Low confidence:  {len(low_conf)} teeth "
                        f"below 50% -- verify clinically"
                    )

                all_results.append({
                    'image'  : image_file,
                    'results': results
                })

            except Exception as e:
                print(f"  ERROR processing {image_file}: {e}")
                continue

        # batch summary
        summary_path = os.path.join(output_folder, 'batch_summary.txt')
        with open(summary_path, 'w', encoding='utf-8') as f:
            f.write("BATCH PROCESSING SUMMARY\n")
            f.write("=" * 60 + "\n")
            f.write(f"Total images processed: {len(all_results)}\n")
            f.write(
                f"Generated: "
                f"{datetime.now().strftime('%d %B %Y %H:%M')}\n"
            )
            f.write(f"Enumeration confidence: {enum_conf}\n")
            f.write(f"Disease confidence:     {disease_conf}\n")
            f.write(
                f"LLM summaries: "
                f"{'enabled' if openai_api_key else 'disabled'}\n\n"
            )

            for r in all_results:
                f.write(f"\n{'='*40}\n")
                f.write(f"Image: {r['image']}\n")
                f.write(
                    f"Teeth detected: {len(r['results']['teeth'])}\n"
                )
                missing_str = (
                    ', '.join(r['results']['missing'])
                    if r['results']['missing'] else 'None'
                )
                f.write(f"Missing teeth:  {missing_str}\n")
                f.write(
                    f"Pathologies:    "
                    f"{len(r['results']['findings'])}\n"
                )
                if r['results']['findings']:
                    f.write("Findings:\n")
                    for finding in sorted(
                        r['results']['findings'],
                        key=lambda x: x['tooth']
                    ):
                        f.write(
                            f"  * Tooth {finding['tooth']} -- "
                            f"{finding['pathology']} "
                            f"({finding['confidence']*100:.0f}%)\n"
                        )

        print(f"\n{'='*50}")
        print(f"Batch complete. Processed: {len(all_results)} images")
        print(f"Saved to: {output_folder}")

        return all_results


# ── run directly for testing ──────────────────────────────────────────────────

if __name__ == '__main__':

    # paths are relative to the repository root
    DISEASE_WEIGHTS = "models/disease-yolov8s-100ep-1024_best.pt"
    ENUM_WEIGHTS    = "models/enum-yolov8s-50ep-640_best.pt"
    TEST_FOLDER     = "test_images"      # put panoramic X-rays here
    OUTPUT_FOLDER   = "test_results"

    # Optional LLM summary: set the OPENAI_API_KEY environment variable.
    # Never write a key into this file. Leave it unset to get the
    # structured report only.
    OPENAI_API_KEY  = os.environ.get("OPENAI_API_KEY")

    detector = DentalDetector(DISEASE_WEIGHTS, ENUM_WEIGHTS)

    if os.path.exists(TEST_FOLDER):
        print("\nRunning batch test...")
        all_results = detector.run_batch(
            image_folder     = TEST_FOLDER,
            output_folder    = OUTPUT_FOLDER,
            enum_conf        = 0.20,
            disease_conf     = 0.30,
            openai_api_key   = OPENAI_API_KEY,
            enhance_contrast = False
        )
    else:
        print(f"Test folder not found: {TEST_FOLDER}")
