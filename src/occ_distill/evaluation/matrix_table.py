"""A single paired comparison with explicit provenance and complete-only sections."""

import io
import os
import csv
import html
import json
import uuid
from pathlib import Path

MODELS = ("OCC", "Loop-57", "Loop-60", "MLX-BF16", "MLX-8", "MLX-6", "MLX-4")
SCOPES = {
    "core": [
        "tinyArc",
        "tinyHellaswag",
        "tinyMMLU",
        "tinyTruthfulQA",
        "tinyWinogrande",
        "tinyGSM8k",
        "RULER",
    ],
    "reason": ["GSM8K", "GSM8K-new", "MATH-clean"],
    "agents": ["BFCL-Python", "BFCL-40", "BFCL-First", "BFCL-History", "BrowseComp-Plus"],
}
SIZES = [100, 100, 100, 100, 100, 100, 120, 1319, 1219, 497, 1000, 40, 160, 40, 40]
N = dict(zip(sum(SCOPES.values(), []), SIZES, strict=True))
TITLES = {
    "tinyTruthfulQA": "tinyTruthfulQA · MC2",
    "GSM8K-new": "GSM8K без tiny",
    "MATH-clean": "MATH-500 · очищенный",
    "BFCL-Python": "BFCL · Python, 1 ход",
    "BFCL-40": "BFCL · 40 одиночных",
    "BFCL-First": "BFCL · первое действие",
    "BFCL-History": "BFCL · память по истории",
    "BrowseComp-Plus": "BrowseComp-Plus · EM",
}


def scored(records):
    ids = {}
    for r in records:
        i = str(r["id"])
        if i in ids or not 0 <= float(r["score"]) <= 1.000001:
            raise ValueError("Invalid or duplicate score")
        ids[i] = (float(r["score"]), str(r.get("cluster", r.get("scenario", i))))
    return ids


def pair(base, after):
    import numpy as np

    if not base or set(base) != set(after) or any(base[i][1] != after[i][1] for i in base):
        raise ValueError("Different paired inputs")
    v = np.array([after[i][0] - base[i][0] for i in base])
    a = 100 * sum(x[0] for x in after.values()) / len(base)
    _, groups = np.unique([base[i][1] for i in base], return_inverse=True)
    count = np.bincount(groups)
    d = np.bincount(groups, weights=v)
    rng = np.random.default_rng(2926)
    if np.any(v):
        values = []
        for _ in range(40):
            idx = rng.integers(0, len(count), size=(250, len(count)))
            values.extend(100 * d[idx].sum(1) / count[idx].sum(1))
        ci = np.percentile(values, [2.5, 97.5]).tolist()
    else:
        ci = [0.0, 0.0]
    return dict(
        n=len(v),
        clusters=len(count),
        raw=a,
        pp=100 * float(v.mean()),
        ci=ci,
        won=int((v > 1e-8).sum()),
        lost=int((v < -1e-8).sum()),
    )


def checked(data):
    part = data["section"]
    if set(data["models"]) != set(MODELS) or set(data["tasks"]) != set(SCOPES[part]):
        raise ValueError("Inconsistent section")
    if any(
        set(rows) != set(MODELS)
        or any(r["n"] != N[t] or not -1e-6 <= r["raw"] <= 100.00001 for r in rows.values())
        for t, rows in data["tasks"].items()
    ):
        raise ValueError("Incomplete arm")
    return data


def atomic(path, body):
    stage = path.with_name(path.name + "." + uuid.uuid4().hex + ".tmp")
    with stage.open("x", encoding="utf8", newline="") as f:
        f.write(body)
        f.flush()
        os.fsync(f.fileno())
    stage.replace(path)


def fmt(n, sign=False):
    return (
        (f"{n:+.2f}" if sign and abs(n) >= 0.005 else f"{n:.2f}")
        .replace(".", ",")
        .replace("-", "−")
    )


def write_report(folder, parts):
    out = Path(folder)
    out.mkdir(exist_ok=True, parents=True)
    frames = {d["section"]: checked(d) for d in parts}
    if len(frames) != len(parts) or len({p["release"] for p in parts}) > 1:
        raise ValueError("Incompatible snapshots")
    buf = io.StringIO()
    writer = csv.writer(buf)
    writer.writerow(
        [
            "Part",
            "Run",
            "Test",
            "Model",
            "N",
            "Clusters",
            "Raw_%",
            "Change_pp",
            "CI95_low",
            "CI95_high",
            "Won",
            "Lost",
        ]
    )
    table = []
    notes = []
    for code, names in SCOPES.items():
        frame = frames.get(code)
        if frame:
            notes.append(f"{html.escape(frame['job'])} · {html.escape(frame['gpu'])}")
        for task in names:
            cells = [f"<th>{TITLES.get(task, task)}</th><td>{N[task]}</td>"]
            for name in MODELS:
                if not frame:
                    cells.append("<td class='pending'>…</td>")
                    continue
                row = frame["tasks"][task][name]
                writer.writerow(
                    [
                        code,
                        frame["job"],
                        task,
                        name,
                        N[task],
                        row["clusters"],
                        round(row["raw"], 6),
                        round(row["pp"], 6),
                        *(round(t, 6) for t in row["ci"]),
                        row["won"],
                        row["lost"],
                    ]
                )
                cls = (
                    "down"
                    if row["pp"] < -10 - 1e-8
                    else ("loss" if row["pp"] < -0.005 else "gain" if row["pp"] > 0.005 else "")
                )
                lo, hi = row["ci"]
                cells.append(
                    f"""<td class="{cls}"
title="95% ДИ от {fmt(lo, True)} до {fmt(hi, True)} п. п. ·
{row["won"]} улучшений · {row["lost"]} потерь">
<strong>{fmt(row["raw"])}</strong>
<small>{fmt(row["pp"], True) if name != "OCC" else "база"}</small></td>"""
                )
            table.append("<tr>" + "".join(cells) + "</tr>")
    latency = []
    if "core" in frames:
        records = frames["core"]["models"]
        for name in MODELS:
            r = records[name]
            row = [
                name,
                fmt(r["weights"] / 2**30),
                fmt(r["file_bytes"] / 1e9) if r.get("file_bytes") else "—",
                fmt(r["language_storage_bytes"] / 2**30)
                if r.get("language_storage_bytes")
                else "—",
            ]
            for b, length in ((1, 512), (8, 4096), (1, 16384)):
                t = next(v for v in r["timing"] if (v["batch"], v["length"]) == (b, length))
                row.extend([fmt(t["peak_gib"]), fmt(t["tps"])])
            latency.append("<tr>" + "".join("<td>" + c + "</td>" for c in row) + "</tr>")
    heading = "".join(f"<th>{v}</th>" for v in ("Задание", "N", *MODELS))
    ready = len(frames)
    perf = "".join(latency) or '<tr><td colspan="10">Ожидаются замеры</td></tr>'
    body = f"""<!doctype html><html lang="ru"><meta charset="utf-8"><meta name="viewport"
content="width=device-width,initial-scale=1">
<title>OCC · MLX и Loop</title><style>
body{{background:#f3f6fa;color:#132946;font:15px/1.45 system-ui;margin:3% auto;padding:0
2%;max-width:1410px}}
h1{{font-size:clamp(22px,3vw,38px);letter-spacing:-.75px;margin:8px
0}}h2{{font-size:21px;margin-top:32px}}
section{{overflow:auto;border:1px solid #cad7e6;border-radius:14px;margin:18px
0;background:white}}
table{{width:100%;font-variant-numeric:tabular-nums;border-collapse:collapse;white-space:nowrap}}
td,th{{text-align:right;padding:10px 15px;border-bottom:1px solid #e0e8f0}}
th:first-child,td:first-child{{text-align:left;position:sticky;left:0;background:#fff}}thead
th,thead th:first-child{{color:white;background:#14345c}}
td small{{display:block;font-size:12px;color:#5a6b82}}
.gain{{background:#e8f8f1}}
.gain
small{{color:#006647}}
.loss{{background:#fff8ee}}
.down{{background:#ffe1de}}
.down
small{{color:#a52d24}}
.pending{{color:#92a1b4}}
p{{max-width:1100px}}header{{color:#005baa;font-weight:700}}a{{color:#14599f}}
</style><header>OCC-4B · Проверено разделов {ready} из 3</header>
<h1>Сравнение OCC, Loop и MLX</h1>
<p>Верхнее число — результат в процентах, нижнее — изменение относительно исходной OCC в
процентных пунктах. Наведите курсор на ячейку, чтобы увидеть парный 95% интервал. Многоточие
означает, что проверка раздела ещё не завершена.</p>
<section><table><thead><tr>{heading}</tr></thead><tbody>{"".join(table)}</tbody></table></section>
<p>По 10 000 парных повторных выборок. Совпадающие запросы BFCL учитываются вместе, память
сгруппирована по пяти сценариям. На малых выборках оценки неопределённости ориентировочные.
При падении более чем на 10 п. п. ячейка окрашена в
красный.</p>
<p>GSM8K без tiny исключает 100 ранее виденных вопросов. Для MATH исключены три близких
примера, оценивается нормализованный финальный ответ в рамке. Одиночные BFCL частично
пересекаются с Python. В тесте первого действия оценивается только первый вызов или отсутствие
вызова. Память проверяется по полной истории. Интерактивные Multi-Turn и Memory-KV требуют
отдельного протокола. BrowseComp-Plus использует поиск по полному корпусу и точное совпадение
после нормализации.</p>
<h2>Инференс на NVIDIA</h2>
<p>В каждой паре столбцов указаны пик выделенной памяти в ГиБ и суммарная скорость
декодирования в токенах/с. Формат нагрузки — размер батча × длина входа. Веса MLX распакованы
для сравнения качества на CUDA. Время и память нативного MLX на Apple здесь не измерялись.
Размер файлов включает визуальный энкодер.</p>
<section><table><thead><tr><th>Модель</th>
<th>Веса CUDA, ГиБ</th>
<th>Файлы MLX, ГБ</th>
<th>Текст MLX, ГиБ</th>
<th colspan="2">1 × 512</th>
<th colspan="2">8 × 4096</th>
<th colspan="2">1 × 16384</th></tr></thead>
<tbody>{perf}</tbody></table></section>
<p>№57 — заранее выбранная модель. №60 — дополнительный вариант с шестибитными весами и
восьмибитным кэшем. Все модели используют одинаковые текстовые запросы и лимиты
генерации.</p>
<p>{"<br>".join(notes)}</p></html>"""
    atomic(out / "OCC-MLX.html", body)
    atomic(out / "OCC-MLX.csv", "\ufeff" + buf.getvalue())
    atomic(out / "OCC-MLX.json", json.dumps(frames, allow_nan=False, ensure_ascii=False, indent=2))
