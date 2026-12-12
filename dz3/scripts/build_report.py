from pathlib import Path
import json
import platform
import importlib.metadata
import pandas as pd
import torch
from datasets import load_dataset
from scripts.train_text import SCENARIOS

RUNS = ("scratch", "frozen", "finetune")
ROOT = Path("results/nlp")


def number(value, digits=4):
    return f"{value:.{digits}f}".replace(".", ",")


def explain_pair(label, pred):
    topics = {
        "alarm": "будильников", "audio": "управления звуком", "calendar": "встреч и напоминаний",
        "cooking": "приготовления еды", "datetime": "даты и времени", "email": "почты",
        "general": "общения с ассистентом", "iot": "управления устройствами", "lists": "списков",
        "music": "сведений о музыке и плеере", "news": "новостей", "play": "включения контента",
        "qa": "вопросов о фактах", "recommendation": "рекомендаций", "social": "соцсетей",
        "takeaway": "заказа еды", "transport": "поездок", "weather": "погоды",
    }
    specific = {
        frozenset(("music", "play")): "Фразы о музыке используют общие слова, граница проходит между запросом сведений о композиции и командой включить контент",
        frozenset(("audio", "play")): "Команды воспроизведения и управления звуком относятся к одному пользовательскому действию, но размечаются разными сценариями",
        frozenset(("calendar", "alarm")): "Будильник и напоминание оба задают действие на определенное время, поэтому одних слов о времени недостаточно",
        frozenset(("datetime", "qa")): "В обоих сценариях пользователь задает вопрос, а сценарий зависит от того, относится ли ответ к времени или к общим фактам",
        frozenset(("qa", "news")): "Вопрос о событии может требовать свежей новости или справочного факта, короткая формулировка не всегда явно задает эту границу",
        frozenset(("recommendation", "qa")): "Вопросы о местах и занятиях похожи по форме, но отличаются запросом совета или проверяемого факта",
        frozenset(("cooking", "takeaway")): "Оба сценария связаны с едой, различие определяется намерением приготовить ее или заказать",
        frozenset(("lists", "calendar")): "Добавление дела в список и создание напоминания используют похожие глаголы и названия задач",
    }
    return specific.get(frozenset((label, pred)), f"Это ошибка на границе тем {topics[label]} и {topics[pred]}, короткая фраза может содержать общие слова для обоих сценариев, точную причину нужно проверять по ее формулировке")


def main():
    test = load_dataset("mteb/amazon_massive_scenario", "ru")["test"].to_pandas()
    test["id"] = test["id"].astype(str)
    assert len(test) == 2974 and test["id"].is_unique
    gold = test.set_index("id")["label"]
    metrics = {}
    predictions = {}
    summary = []
    thresholds = {"scratch": 0.70, "frozen": 0.60, "finetune": 0.85}
    for run in (*RUNS, "frozen_cls"):
        folder = ROOT / run
        for name in ("metrics.json", "loss_curve.png", "confusion_matrix.png", "predictions.csv"):
            assert (folder / name).is_file(), str(folder / name)
        m = json.loads((folder / "metrics.json").read_text())
        c = m["config"]
        assert c["fast"] is False and c["epochs"] == 10
        assert c["batch_size"] == 64 and c["max_len"] == 64 and c["seed"] == 42
        assert all(len(m[k]) == c["epochs"] for k in ("train_loss", "val_loss", "val_acc"))
        frame = pd.read_csv(folder / "predictions.csv", dtype={"id": str})
        assert list(frame.columns) == ["id", "label", "pred"]
        assert len(frame) == len(test) and frame["id"].is_unique
        assert set(frame["id"]) == set(test["id"])
        assert frame.set_index("id")["label"].to_dict() == gold.to_dict()
        assert set(frame["pred"]) <= set(SCENARIOS)
        accuracy = float((frame["label"] == frame["pred"]).mean())
        assert abs(accuracy - m["test_acc"]) < 1e-6
        metrics[run] = m
        predictions[run] = frame
        summary.append({"run": run, "test_accuracy": accuracy, "training_time_sec": m["training_time_sec"], "trainable_params": m["num_trainable_params"], "threshold": thresholds.get(run), "threshold_passed": accuracy >= thresholds[run] if run in thresholds else None})
    pd.DataFrame(summary).to_csv(ROOT / "comparison.csv", index=False)
    best = max(RUNS, key=lambda run: metrics[run]["test_acc"])
    errors = predictions[best].merge(test[["id", "text"]], on="id", validate="one_to_one")
    errors = errors.loc[errors["label"] != errors["pred"]].copy()
    errors.to_csv(ROOT / "errors.csv", index=False)
    pairs = errors.groupby(["label", "pred"]).size().sort_values(ascending=False)
    pairs.rename("count").to_csv(ROOT / "error_pairs.csv")
    examples = []
    for label, pred in list(pairs.index[:3]):
        examples.append(errors[(errors["label"] == label) & (errors["pred"] == pred)].iloc[0])
    if len(examples) < 3:
        used = {row["id"] for row in examples}
        examples.extend(row for _, row in errors.iterrows() if row["id"] not in used)
        examples = examples[:3]
    majority = float((test["label"] == "calendar").mean())
    device = torch.cuda.get_device_name(0) if torch.cuda.is_available() else "CPU"
    lines = ["# Отчет по ДЗ 3 NLP", "", "Макар Зыков 489608", "", f"Устройство Google Colab {device}", "", "## Результаты запусков", "", "| Запуск | Test accuracy | Время обучения в секундах | Обучаемых параметров |", "|---|---:|---:|---:|"]
    for run in (*RUNS, "frozen_cls"):
        m = metrics[run]
        lines.append(f"| {run} | {number(m['test_acc'])} | {number(m['training_time_sec'], 1)} | {m['num_trainable_params']} |")
    lines.extend(["", f"Константный ответ calendar дает accuracy {number(majority)} на {len(test)} фразах test", "", "Обязательные запуски выполнены на полных сплитах, по 10 эпох с batch size 64 и seed 42", "", "## 1 Что дает предобучение и полное дообучение", ""])
    ranking = sorted(RUNS, key=lambda r: metrics[r]["test_acc"], reverse=True)
    lines.append("Порядок качества в этом прогоне " + ", ".join(f"{run} {number(metrics[run]['test_acc'])}" for run in ranking) + "  ")
    lines.append(f"У замороженного энкодера уже есть языковые признаки из предобучения, а {metrics['frozen']['num_trainable_params']} параметров головы обучаются сопоставлять их сценариям  ")
    lines.append(f"Свой encoder учит признаки и классификацию одновременно по 11514 фразам, разность frozen и scratch в этом прогоне равна {number(metrics['frozen']['test_acc']-metrics['scratch']['test_acc'])}  ")
    lines.append(f"Полное дообучение адаптирует все {metrics['finetune']['num_trainable_params']} параметров к задаче, разность finetune и frozen равна {number(metrics['finetune']['test_acc']-metrics['frozen']['test_acc'])}, для него используется меньший lr  ")
    lines.append("Сравнение выполнено с одним токенизатором, общими сплитами и одним seed, архитектуры scratch и rubert различаются, поэтому изолировать эффект одних только начальных весов нельзя")
    lines.extend(["", "## 2 Ошибки лучшей модели", "", f"Максимальная test accuracy у {best}, матрица ошибок [confusion matrix]({best}/confusion_matrix.png), динамика обучения [loss curve]({best}/loss_curve.png)", ""])
    lines.append("Частые направления ошибок " + ", ".join(f"{a} → {b} {int(count)}" for (a, b), count in pairs.head(3).items()))
    lines.extend(["", "| Фраза из test | Верный сценарий | Предсказание |", "|---|---|---|"])
    for row in examples:
        text = str(row["text"]).replace("|", "/").replace("\n", " ")
        lines.append(f"| {text} | {row['label']} | {row['pred']} |")
    lines.append("")
    for row in examples:
        lines.append(explain_pair(row["label"], row["pred"]) + "  ")
    lines.append("Сходство тем является гипотезой разбора ошибок, сам список фраз и пар получен из реальных предсказаний, проверка причин потребовала бы дополнительных экспериментов")
    delta = metrics["frozen_cls"]["test_acc"] - metrics["frozen"]["test_acc"]
    lines.extend(["", "## 3 Замена mean на cls", "", f"При замороженном rubert mean дает accuracy {number(metrics['frozen']['test_acc'])}, cls дает {number(metrics['frozen_cls']['test_acc'])}, изменение cls относительно mean равно {number(delta)}  ", "Mean усредняет контекстные векторы всех настоящих токенов, cls использует только первую позицию  ", "У замороженного энкодера веса не могут приспособить эту позицию к классификации, поэтому качество определяется тем, как предобучение распределило информацию между токенами  ", "Оба запуска используют одни сплиты, seed и гиперпараметры, один прогон не показывает устойчивость разницы к случайной инициализации головы", "", "## Проверка результатов", ""])
    for row in summary[:3]:
        status = "пройден" if row["threshold_passed"] else "не пройден"
        lines.append(f"Порог {row['run']} {number(row['threshold'], 2)} {status}  ")
    lines.extend(["", "Проверены покрытие всего test, уникальность id, истинные метки, формат файлов и совпадение accuracy из CSV с metrics", "", "## Источники", "", "[Условия ДЗ 3](https://github.com/L1st3ner/dl_sem5_hw03_aie/blob/main/docs/homework.md)  ", "[rubert tiny2](https://huggingface.co/cointegrated/rubert-tiny2), лицензия MIT  ", "[MASSIVE в MTEB](https://huggingface.co/datasets/mteb/amazon_massive_scenario), лицензия Apache 2  ", "При подготовке кода использован Codex", ""])
    (ROOT / "report.md").write_text("\n".join(lines), encoding="utf-8")
    versions = {name: importlib.metadata.version(name) for name in ("torch", "numpy", "transformers", "datasets", "scikit-learn", "matplotlib", "pandas")}
    environment = {"python": platform.python_version(), "gpu": device, "cuda": torch.version.cuda, "packages": versions}
    (ROOT / "environment.json").write_text(json.dumps(environment, indent=2, ensure_ascii=False))
    print(pd.DataFrame(summary).to_string(index=False))
    print("Отчет сохранен в results/nlp/report.md")


if __name__ == "__main__":
    main()
