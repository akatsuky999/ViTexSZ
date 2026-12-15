import os
import re
import json
import torch
from PIL import Image
from tqdm import tqdm
from transformers import AutoProcessor, AutoModelForImageTextToText


SRC_ROOT = "./SubData/Dual-CS/Subimage"
DST_ROOT = "./Embeddings/Qwen3_VL/Dual-CS_patientprompt"
MODEL_PATH = "./Models/Qwen3-VL-4B-Instruct"
PROMPT_JSON = "./EEG_dataset/Prompt/patient_prompts.json"
DEFAULT_PROMPT = "请结合患者背景与当前脑电图像进行判断。只把患者背景当作辅助信息，重点依据当前图像中的脑电模式，判断该片段更倾向于发作期还是非发作期，并给出简要依据。"
TARGET_DIRS = ["Normal_IEEG", "Normal_ScalpEEG", "Seizure_IEEG", "Seizure_ScalpEEG"]
STRICT_MATCH = True
SAVE_MATCH_REPORT = True


def ensure_dir(path):
    if not os.path.exists(path):
        os.makedirs(path, exist_ok=True)


def normalize_name(name: str) -> str:
    if name is None:
        return ""

    s = str(name).strip()

    s = re.sub(r"[\s~～\-_—·•.。,/\\|]+", "", s)

    s = s.lower()
    return s


def build_prompt_map(json_path):
    with open(json_path, "r", encoding="utf-8") as f:
        data = json.load(f)

    prompt_map = {}
    meta_map = {}

    if isinstance(data, list):
        items = data
    elif isinstance(data, dict):
        items = list(data.values()) if all(isinstance(v, dict) for v in data.values()) else []
    else:
        items = []

    for item in items:
        if not isinstance(item, dict):
            continue

        prompt = str(item.get("prompt", "")).strip()
        if not prompt:
            continue

        case_id = str(item.get("case_id", "")).strip()
        name = str(item.get("name", "")).strip()

        candidate_keys = set()

        if name:
            candidate_keys.add(normalize_name(name))

            if len(name) >= 2:
                alias = f"{name[0]}~{name[1:]}"
                candidate_keys.add(normalize_name(alias))

        if case_id:
            candidate_keys.add(normalize_name(case_id))

        for key in candidate_keys:
            if key:
                prompt_map[key] = prompt
                meta_map[key] = {
                    "name": name,
                    "case_id": case_id,
                }

    return prompt_map, meta_map


def get_prompt_for_patient(patient_name, prompt_map):
    key = normalize_name(patient_name)
    prompt = prompt_map.get(key, "")
    if prompt:
        return prompt, key

    if STRICT_MATCH:
        raise KeyError(f"未找到病人 `{patient_name}` 对应的 prompt")

    return DEFAULT_PROMPT, "__default__"


def collect_patient_dirs(src_root, target_dirs):
    patient_dirs = {}
    for subdir in target_dirs:
        subdir_path = os.path.join(src_root, subdir)
        if not os.path.exists(subdir_path):
            continue
        for patient_name in sorted(os.listdir(subdir_path)):
            patient_path = os.path.join(subdir_path, patient_name)
            if not os.path.isdir(patient_path):
                continue
            patient_dirs.setdefault(patient_name, []).append(subdir)
    return patient_dirs


def save_match_report(dst_root, patient_dirs, prompt_map, meta_map):
    report = []
    for patient_name, subdirs in sorted(patient_dirs.items()):
        norm_name = normalize_name(patient_name)
        matched = norm_name in prompt_map
        meta = meta_map.get(norm_name, {})
        report.append(
            {
                "dir_name": patient_name,
                "normalized_dir_name": norm_name,
                "matched": matched,
                "json_name": meta.get("name", ""),
                "case_id": meta.get("case_id", ""),
                "subdirs": subdirs,
            }
        )

    report_path = os.path.join(dst_root, "patient_prompt_match_report.json")
    with open(report_path, "w", encoding="utf-8") as f:
        json.dump(report, f, ensure_ascii=False, indent=2)
    print(f"Match report saved to: {report_path}")


def main():
    ensure_dir(DST_ROOT)

    print(f"Loading prompt json from {PROMPT_JSON}...")
    prompt_map, meta_map = build_prompt_map(PROMPT_JSON)
    print(f"Loaded {len(prompt_map)} prompt keys.")

    patient_dirs = collect_patient_dirs(SRC_ROOT, TARGET_DIRS)
    print(f"Found {len(patient_dirs)} unique patient directories.")

    matched_count = 0
    missing_names = []
    for patient_name in sorted(patient_dirs.keys()):
        if normalize_name(patient_name) in prompt_map:
            matched_count += 1
        else:
            missing_names.append(patient_name)

    print(f"Matched patients: {matched_count}/{len(patient_dirs)}")
    if missing_names:
        print("Patients without prompt:")
        for name in missing_names:
            print(f" - {name}")

    if SAVE_MATCH_REPORT:
        save_match_report(DST_ROOT, patient_dirs, prompt_map, meta_map)

    print(f"Loading model from {MODEL_PATH}...")
    dtype = torch.bfloat16 if torch.cuda.is_bf16_supported() else torch.float16
    device = "cuda" if torch.cuda.is_available() else "cpu"

    try:
        processor = AutoProcessor.from_pretrained(MODEL_PATH, trust_remote_code=True)
        if hasattr(processor.image_processor, "max_pixels"):
            processor.image_processor.max_pixels = 800 * 800

        model = AutoModelForImageTextToText.from_pretrained(
            MODEL_PATH,
            trust_remote_code=True,
            torch_dtype=dtype,
            device_map="auto",
        ).eval()
    except Exception as e:
        print(f"Error loading model: {e}")
        return

    print("Start processing...")
    total_files = 0
    skipped_files = 0
    missing_prompt_patients = []

    for subdir in TARGET_DIRS:
        src_subdir_path = os.path.join(SRC_ROOT, subdir)
        dst_subdir_path = os.path.join(DST_ROOT, subdir)

        if not os.path.exists(src_subdir_path):
            continue

        ensure_dir(dst_subdir_path)
        patients = sorted(os.listdir(src_subdir_path))

        for patient_name in tqdm(patients, desc=f"Folder: {subdir}"):
            src_patient_path = os.path.join(src_subdir_path, patient_name)
            dst_patient_path = os.path.join(dst_subdir_path, patient_name)

            if not os.path.isdir(src_patient_path):
                continue
            ensure_dir(dst_patient_path)

            try:
                patient_prompt, matched_key = get_prompt_for_patient(patient_name, prompt_map)
            except KeyError as e:
                print(f"[Missing Prompt] {e}")
                missing_prompt_patients.append(patient_name)
                continue

            files = sorted(
                [
                    f
                    for f in os.listdir(src_patient_path)
                    if f.lower().endswith((".png", ".jpg", ".jpeg"))
                ]
            )

            for file_name in files:
                total_files += 1
                file_base_name = os.path.splitext(file_name)[0]
                save_path = os.path.join(dst_patient_path, f"{file_base_name}.pt")

                if os.path.exists(save_path):
                    skipped_files += 1
                    continue

                src_image_path = os.path.join(src_patient_path, file_name)

                try:
                    image = Image.open(src_image_path).convert("RGB")
                    messages = [
                        {
                            "role": "user",
                            "content": [
                                {"type": "image"},
                                {"type": "text", "text": patient_prompt},
                            ],
                        }
                    ]

                    text_input = processor.apply_chat_template(
                        messages,
                        tokenize=False,
                        add_generation_prompt=True,
                    )
                    inputs = processor(
                        text=[text_input],
                        images=[image],
                        return_tensors="pt",
                        padding=True,
                    ).to(device)

                    with torch.no_grad():
                        with torch.autocast(device_type="cuda", dtype=dtype):
                            outputs = model.model(**inputs, return_dict=True)
                            last_hidden = outputs.last_hidden_state
                            mask = inputs.attention_mask
                            valid_len = mask[0].sum().item()
                            feature_tensor = last_hidden[0, :valid_len, :].cpu()

                    torch.save(feature_tensor, save_path)

                except Exception as e:
                    print(f"Error processing {src_image_path}: {e}")
                    if os.path.exists(save_path):
                        os.remove(save_path)

    print(f"Done! Saved to {DST_ROOT}.")
    print(f"Total files: {total_files}, skipped existing: {skipped_files}")

    if missing_prompt_patients:
        print("Missing prompt patients during processing:")
        for name in sorted(set(missing_prompt_patients)):
            print(f" - {name}")


if __name__ == "__main__":
    main()
