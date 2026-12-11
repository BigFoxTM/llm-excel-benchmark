import json
import re
import subprocess
import time
from pathlib import Path
from typing import Literal, Optional

import pandas as pd
from openai import OpenAI
from pydantic import BaseModel, Field, ValidationError

ROOT_DIR = Path(r"C:\Users\L_enovo\Desktop\project\llm-excel-benchmark")
RESULTS_DIR = ROOT_DIR / "results"
HOST_PROFILE = "PC2_Ryzen7_8845H_32GB"
RUN_TAG = "PC2_v2"

TARGET_MODELS = ["qwen2:5:7b", "qwen2.5:3b", "llama3.1:8b"]


class RequestRecordV2(BaseModel):
    category: Literal["hardware", "software_license", "maintenance", "cloud_infra"]
    item_name: str = Field(min_length=2)
    quantity: Optional[int] = Field(default=None, gt=0)
    duration_months: Optional[int] = Field(default=None, gt=0)
    budget: Optional[float] = Field(default=None, gt=0)
    currency: Optional[Literal["EUR", "USD", "RUB"]] = None
    is_urgent: bool


DATASET = [
    {
        "id": 1,
        "text": "Нужно срочно закупить 4 ноута ThinkPad T14 для новых аналитиков в Милан, бюджет примерно 4800 евро, дедлайн пятница",
        "gt": {"category": "hardware", "quantity": 4, "duration_months": None, "budget": 4800.0, "currency": "EUR", "is_urgent": True},
    },
    {
        "id": 2,
        "text": "Продление лицензий JetBrains All Products Pack на 12 человек, оплата по счету от юрлица, не горит, до конца месяца",
        "gt": {"category": "software_license", "quantity": 12, "duration_months": None, "budget": None, "currency": None, "is_urgent": False},
    },
    {
        "id": 3,
        "text": "Сломался МФУ на 3 этаже в переговорке, нужна диагностика или замена картриджа, контакт: Марко",
        "gt": {"category": "maintenance", "quantity": 1, "duration_months": None, "budget": None, "currency": None, "is_urgent": False},
    },
    {
        "id": 4,
        "text": "Заказ 2 мониторов Dell 27 4K + 2 док-станции, доставка в офис Венеции, ориентир 1100 EUR",
        "gt": {"category": "hardware", "quantity": 4, "duration_months": None, "budget": 1100.0, "currency": "EUR", "is_urgent": False},
    },
    {
        "id": 5,
        "text": "Уточнить стоимость подписки на облачный сервер GPU на 3 месяца для тестов ML-моделей",
        "gt": {"category": "cloud_infra", "quantity": 1, "duration_months": 3, "budget": None, "currency": None, "is_urgent": False},
    },
    {
        "id": 6,
        "text": "Аварийная замена коммутатора в серверной, бюджет согласован до 950 долларов, сделать сегодня",
        "gt": {"category": "hardware", "quantity": 1, "duration_months": None, "budget": 950.0, "currency": "USD", "is_urgent": True},
    },
]

SYSTEM_PROMPT = """Ты — парсер корпоративных заявок. Извлеки данные из текста и верни ТОЛЬКО валидный JSON строго со следующими ключами:
- "category":
  * "hardware" — покупка или физическая замена оборудования (ноутбуки, мониторы, коммутаторы);
  * "maintenance" — ремонт, диагностика неисправностей, заправка/замена расходников (картриджи);
  * "software_license" — покупка или продление ПО и лицензий;
  * "cloud_infra" — аренда облачных серверов, GPU, хостинга.
- "item_name": краткое название объекта/услуги СТРОГО на языке исходного текста (не переводить на английский).
- "quantity": общее количество единиц товара/лицензий/устройств (целое число > 0). Если объект указан в единственном числе без числительного («МФУ», «коммутатор», «сервер»), ставь 1. Ставь null только если количество невозможно определить.
- "duration_months": срок подписки/аренды в месяцах (целое число > 0) или null, если срок не указан.
- "budget": сумма бюджета (число или null, если бюджет не указан).
- "currency": одно из ["EUR", "USD", "RUB"] или null, если бюджет не указан.
- "is_urgent": true, если есть слова срочно/аварийно/сегодня/дедлайн на этой неделе, иначе false.
Не выдумывай бюджет, если его нет в тексте."""

client = OpenAI(base_url="http://localhost:11434/v1", api_key="ollama", timeout=600.0)


def clean_json_text(raw: str) -> str:
    cleaned = re.sub(r"<think>.*?</think>", "", raw, flags=re.DOTALL).strip()
    cleaned = re.sub(r"^```(?:json)?\s*", "", cleaned)
    cleaned = re.sub(r"\s*```$", "", cleaned)
    return cleaned.strip()


def unload_model(model_name: str) -> None:
    subprocess.run(["ollama", "stop", model_name], check=False, capture_output=True, text=True)


def get_vram_split(model_name: str) -> str:
    res = subprocess.run(["ollama", "ps"], check=False, capture_output=True, text=True)
    for line in res.stdout.splitlines():
        if model_name in line:
            parts = [p.strip() for p in re.split(r"\s{2,}", line.strip())]
            for part in parts:
                if "GPU" in part or "CPU" in part:
                    return part
    return "unknown"


def warmup_model(model_name: str) -> tuple[float, str]:
    print(f"[{model_name}] Прогрев...")
    t0 = time.perf_counter()
    client.chat.completions.create(
        model=model_name,
        temperature=0.0,
        max_tokens=32,
        messages=[{"role": "user", "content": "Ответь одним словом: готов"}],
    )
    warmup_sec = round(time.perf_counter() - t0, 2)
    processor_split = get_vram_split(model_name)
    print(f"[{model_name}] Прогрев: {warmup_sec} сек | {processor_split}")
    return warmup_sec, processor_split


def evaluate_model(model_name: str) -> tuple[dict, list[dict]]:
    unload_model(model_name)
    try:
        warmup_sec, processor_split = warmup_model(model_name)
        rows_out = []
        valid_json_count = 0
        total_fields = 0
        matched_fields = 0
        total_tokens = 0
        total_time = 0.0

        print(f"[{model_name}] Прогон v2 на {len(DATASET)} строках...")
        for row in DATASET:
            t0 = time.perf_counter()
            try:
                resp = client.chat.completions.create(
                    model=model_name,
                    temperature=0.0,
                    response_format={"type": "json_object"},
                    messages=[
                        {"role": "system", "content": SYSTEM_PROMPT},
                        {"role": "user", "content": row["text"]},
                    ],
                )
                elapsed = time.perf_counter() - t0
                cleaned = clean_json_text(resp.choices[0].message.content or "")
                tokens = resp.usage.completion_tokens if resp.usage else 0
                total_tokens += tokens
                total_time += elapsed

                parsed = RequestRecordV2.model_validate_json(cleaned)
                valid_json_count += 1
                pred = parsed.model_dump()
                status = "OK"
            except (ValidationError, Exception) as exc:
                elapsed = time.perf_counter() - t0
                total_time += elapsed
                pred = {}
                status = f"ERR: {type(exc).__name__}"

            row_matches = 0
            for key, gt_val in row["gt"].items():
                total_fields += 1
                if pred.get(key) == gt_val:
                    matched_fields += 1
                    row_matches += 1

            rows_out.append({
                "host": HOST_PROFILE,
                "model": model_name,
                "id": row["id"],
                "status": status,
                "field_score": f"{row_matches}/6",
                "latency_sec": round(elapsed, 2),
                "predicted": pred,
            })

        n = len(DATASET)
        summary = {
            "Host": HOST_PROFILE,
            "Model": model_name,
            "Processor": processor_split,
            "Warmup_sec": warmup_sec,
            "Schema_Validity_pct": round(valid_json_count / n * 100, 1),
            "Field_Accuracy_pct": round(matched_fields / total_fields * 100, 1),
            "Warm_Avg_Latency_sec": round(total_time / n, 2),
            "Throughput_tok_s": round(total_tokens / total_time, 2) if total_time > 0 else 0.0,
        }
        return summary, rows_out
    finally:
        unload_model(model_name)
        print(f"[{model_name}] Выгружена из VRAM.")


def df_to_md_table(df: pd.DataFrame) -> str:
    cols = list(df.columns)
    header = "| " + " | ".join(cols) + " |"
    sep = "| " + " | ".join(["---"] * len(cols)) + " |"
    rows = ["| " + " | ".join(str(r[c]) for c in cols) + " |" for _, r in df.iterrows()]
    return "\n".join([header, sep] + rows)


if __name__ == "__main__":
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    available = {m.id for m in client.models.list().data}
    models_to_run = [m for m in TARGET_MODELS if m in available]

    summaries = []
    all_details = []
    for model_name in models_to_run:
        s, d = evaluate_model(model_name)
        summaries.append(s)
        all_details.extend(d)

    df_summary = pd.DataFrame(summaries)
    df_flat = pd.DataFrame([
        {**{k: v for k, v in item.items() if k != "predicted"},
         "predicted_json": json.dumps(item["predicted"], ensure_ascii=False)}
        for item in all_details
    ])

    print("\n=== ИТОГОВАЯ ТАБЛИЦА БЕНЧМАРКА V2 ===")
    print(df_summary.to_string(index=False))

    (RESULTS_DIR / f"benchmark_{RUN_TAG}.json").write_text(
        json.dumps({"host": HOST_PROFILE, "version": "v2", "summary": summaries, "details": all_details}, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )
    df_flat.to_csv(RESULTS_DIR / f"benchmark_{RUN_TAG}.csv", index=False, encoding="utf-8")
    (RESULTS_DIR / f"EXPERIMENT_LOG_{RUN_TAG}.md").write_text(
        f"# Прогон v2: {HOST_PROFILE}\n\n{df_to_md_table(df_summary)}\n",
        encoding="utf-8",
    )