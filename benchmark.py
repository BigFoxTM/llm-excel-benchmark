import json
import re
import subprocess
import time
from pathlib import Path
from typing import Literal, Optional

import pandas as pd
from openai import OpenAI
from pydantic import BaseModel, Field, ValidationError

ROOT_DIR = Path(r"D:\EconTask")
RESULTS_DIR = ROOT_DIR / "results"
HOST_PROFILE = "PC1_RTX3060_12GB"

# Строгий белый список моделей (сторонние модели вроде nuqta-ocr не затрагиваются)
TARGET_MODELS = ["qwen3:8b", "gemma3:12b", "qwen2.5:14b"]


class RequestRecord(BaseModel):
    category: Literal["hardware", "software_license", "maintenance", "cloud_infra"]
    item_name: str = Field(min_length=2)
    quantity: Optional[int] = Field(default=None, gt=0)
    budget: Optional[float] = Field(default=None, gt=0)
    currency: Optional[Literal["EUR", "USD", "RUB"]] = None
    is_urgent: bool


DATASET = [
    {
        "id": 1,
        "text": "Нужно срочно закупить 4 ноута ThinkPad T14 для новых аналитиков в Милан, бюджет примерно 4800 евро, дедлайн пятница",
        "gt": {"category": "hardware", "quantity": 4, "budget": 4800.0, "currency": "EUR", "is_urgent": True},
    },
    {
        "id": 2,
        "text": "Продление лицензий JetBrains All Products Pack на 12 человек, оплата по счету от юрлица, не горит, до конца месяца",
        "gt": {"category": "software_license", "quantity": 12, "budget": None, "currency": None, "is_urgent": False},
    },
    {
        "id": 3,
        "text": "Сломался МФУ на 3 этаже в переговорке, нужна диагностика или замена картриджа, контакт: Марко",
        "gt": {"category": "maintenance", "quantity": 1, "budget": None, "currency": None, "is_urgent": False},
    },
    {
        "id": 4,
        "text": "Заказ 2 мониторов Dell 27 4K + 2 док-станции, доставка в офис Венеции, ориентир 1100 EUR",
        "gt": {"category": "hardware", "quantity": 4, "budget": 1100.0, "currency": "EUR", "is_urgent": False},
    },
    {
        "id": 5,
        "text": "Уточнить стоимость подписки на облачный сервер GPU на 3 месяца для тестов ML-моделей",
        "gt": {"category": "cloud_infra", "quantity": 1, "budget": None, "currency": None, "is_urgent": False},
    },
    {
        "id": 6,
        "text": "Аварийная замена коммутатора в серверной, бюджет согласован до 950 долларов, сделать сегодня",
        "gt": {"category": "hardware", "quantity": 1, "budget": 950.0, "currency": "USD", "is_urgent": True},
    },
]

SYSTEM_PROMPT = """Ты — парсер корпоративных заявок. Извлеки данные из текста и верни ТОЛЬКО валидный JSON строго со следующими ключами:
- "category": строго одно из ["hardware", "software_license", "maintenance", "cloud_infra"]
- "item_name": краткое название объекта/услуги (строка)
- "quantity": общее количество единиц товара/лицензий (целое число > 0 или null, если не применимо)
- "budget": сумма бюджета (число или null, если бюджет не указан)
- "currency": одно из ["EUR", "USD", "RUB"] или null, если бюджет не указан
- "is_urgent": true, если есть слова срочно/аварийно/сегодня/дедлайн на этой неделе, иначе false.
Не выдумывай бюджет, если его нет в тексте."""

# Увеличенный таймаут (300 с) на случай холодной подгрузки 9 ГБ весов с HDD в VRAM
client = OpenAI(base_url="http://localhost:11434/v1", api_key="ollama", timeout=300.0)


def clean_json_text(raw: str) -> str:
    """Удаляет <think>...</think> (Qwen3) и обёртки ```json ... ``` (Gemma3)."""
    cleaned = re.sub(r"<think>.*?</think>", "", raw, flags=re.DOTALL).strip()
    cleaned = re.sub(r"^```(?:json)?\s*", "", cleaned)
    cleaned = re.sub(r"\s*```$", "", cleaned)
    return cleaned.strip()


def unload_model(model_name: str) -> None:
    """Принудительно выгружает модель из VRAM."""
    subprocess.run(
        ["ollama", "stop", model_name],
        check=False,
        capture_output=True,
        text=True,
    )


def get_vram_split(model_name: str) -> str:
    """Считывает из `ollama ps` распределение слоёв между GPU и CPU."""
    res = subprocess.run(
        ["ollama", "ps"],
        check=False,
        capture_output=True,
        text=True,
    )
    for line in res.stdout.splitlines():
        if model_name in line:
            parts = [p.strip() for p in re.split(r"\s{2,}", line.strip())]
            for part in parts:
                if "GPU" in part or "CPU" in part:
                    return part
    return "unknown"


def warmup_model(model_name: str) -> tuple[float, str]:
    """Холодный прогрев: загрузка весов с HDD в VRAM с замером времени."""
    print(f"[{model_name}] Холодный прогрев (загрузка весов с HDD в VRAM)...")
    t0 = time.perf_counter()
    client.chat.completions.create(
        model=model_name,
        temperature=0.0,
        max_tokens=32,
        messages=[{"role": "user", "content": "Ответь одним словом: готов"}],
    )
    warmup_sec = round(time.perf_counter() - t0, 2)
    processor_split = get_vram_split(model_name)
    print(f"[{model_name}] Прогрев: {warmup_sec} сек | Размещение: {processor_split}")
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

        print(f"[{model_name}] Прогон на {len(DATASET)} строках...")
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
                raw_content = resp.choices[0].message.content or ""
                cleaned = clean_json_text(raw_content)
                tokens = resp.usage.completion_tokens if resp.usage else 0
                total_tokens += tokens
                total_time += elapsed

                parsed = RequestRecord.model_validate_json(cleaned)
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
                "field_score": f"{row_matches}/5",
                "latency_sec": round(elapsed, 2),
                "predicted": pred,
            })

        n = len(DATASET)
        summary = {
            "Host": HOST_PROFILE,
            "Model": model_name,
            "Processor": processor_split,
            "Warmup_HDD_to_VRAM_sec": warmup_sec,
            "Schema_Validity_pct": round(valid_json_count / n * 100, 1),
            "Field_Accuracy_pct": round(matched_fields / total_fields * 100, 1),
            "Warm_Avg_Latency_sec": round(total_time / n, 2),
            "Throughput_tok_s": round(total_tokens / total_time, 2) if total_time > 0 else 0.0,
        }
        return summary, rows_out
    finally:
        # Гарантированная выгрузка модели из VRAM по завершении или при сбое
        unload_model(model_name)
        print(f"[{model_name}] Выгружена из VRAM.")


def write_utf8_nobom(path: Path, content: str) -> None:
    """Строгая запись UTF-8 без BOM согласно регламенту."""
    path.write_text(content, encoding="utf-8")


if __name__ == "__main__":
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)

    # Проверяем наличие только целевых моделей из белого списка
    available = {m.id for m in client.models.list().data}
    models_to_run = [m for m in TARGET_MODELS if m in available]
    missing = [m for m in TARGET_MODELS if m not in available]
    if missing:
        print(f"Внимание: не найдены модели из списка: {missing}")

    # Сохраняем исходный датасет в UTF-8 без BOM
    df_in = pd.DataFrame([{"id": r["id"], "request_text": r["text"]} for r in DATASET])
    df_in.to_csv(RESULTS_DIR / "incoming_requests.csv", index=False, encoding="utf-8")

    summaries = []
    all_details = []
    for model_name in models_to_run:
        s, d = evaluate_model(model_name)
        summaries.append(s)
        all_details.extend(d)

    df_summary = pd.DataFrame(summaries)
    df_flat_details = pd.DataFrame([
        {**{k: v for k, v in item.items() if k != "predicted"},
         "predicted_json": json.dumps(item["predicted"], ensure_ascii=False)}
        for item in all_details
    ])

    print("\n=== ИТОГОВАЯ ТАБЛИЦА БЕНЧМАРКА ===")
    print(df_summary.to_string(index=False))

    # 1. JSON (UTF-8 без BOM)
    json_payload = {
        "host": HOST_PROFILE,
        "summary": summaries,
        "details": all_details,
    }
    write_utf8_nobom(
        RESULTS_DIR / "benchmark_PC1.json",
        json.dumps(json_payload, ensure_ascii=False, indent=2),
    )

    # 2. CSV (UTF-8 без BOM)
    df_flat_details.to_csv(RESULTS_DIR / "benchmark_PC1.csv", index=False, encoding="utf-8")

    # 3. Markdown-лог (UTF-8 без BOM)
    md_lines = [
        f"# Журнал прогона: {HOST_PROFILE}",
        "",
        "## Сводная таблица метрик",
        "",
        df_summary.to_markdown(index=False) if hasattr(df_summary, "to_markdown") else df_summary.to_string(index=False),
        "",
    ]
    write_utf8_nobom(RESULTS_DIR / "EXPERIMENT_LOG.md", "\n".join(md_lines))

    # 4. Excel
    with pd.ExcelWriter(RESULTS_DIR / "benchmark_PC1.xlsx", engine="openpyxl") as writer:
        df_summary.to_excel(writer, sheet_name="Summary", index=False)
        df_flat_details.to_excel(writer, sheet_name="Detailed_Predictions", index=False)

    print(f"\nАртефакты сохранены в {RESULTS_DIR} (UTF-8 без BOM + XLSX).")