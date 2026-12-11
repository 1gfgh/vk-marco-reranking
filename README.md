# Переранжирование VK MARCO

- Ник на Kaggle — Gfgh_ml
- Модель — LambdaMART на девяти текстовых признаках и оценке BGE. Для первых 12 документов BGE повторно читает более длинный фрагмент.
- Окружение — Python 3.12, macOS, Apple M4 Pro, 48 ГиБ объединённой памяти.
- nDCG@10 на Kaggle — 0,65167 на публичной части, 0,65585 на приватной.
- Полный запуск на тесте — около 24,0 мин, пик RSS около 3,7 ГиБ. При повторном запуске драйвер Metal занимал до 2,3 ГиБ объединённой памяти.

## Запуск

В каталоге данных нужны `objects.csv`, `vkmarco-doceval-queries.tsv` и `vkmarco-docs.tsv` из соревнования. Обученное дерево находится в `weights/ranker.txt`. Веса BGE (2,3 ГБ) скачиваются один раз. Для LightGBM на macOS нужен OpenMP, его можно установить командой `brew install libomp`. [Данные](https://www.kaggle.com/competitions/search-project-vk-ir-hse-fall-2026/data) · [Веса BGE](https://huggingface.co/BAAI/bge-reranker-v2-m3/tree/953dc6f6f85a1b2dbfca4c34a2796e7dde08d41e)

```bash
python3.12 -m venv .venv
.venv/bin/python -m pip install -r requirements.txt
.venv/bin/hf download BAAI/bge-reranker-v2-m3 \
  --revision 953dc6f6f85a1b2dbfca4c34a2796e7dde08d41e \
  --include 'model.safetensors' 'config.json' 'tokenizer*' 'special_tokens_map.json' 'sentencepiece.bpe.model' \
  --local-dir weights/bge
.venv/bin/python solution.py --submission_file=submission.csv /путь/к/данным
```

Полный запуск измерен на GPU Apple через MPS. Программа также поддерживает CUDA и CPU. На GPU используется FP16, на CPU — FP32. CPU проверен на примере из 31 документа. Два полных запуска на MPS дали побайтово одинаковые CSV. Один проход по корпусу даёт статистики BM25 и временный файл страниц-кандидатов. После записи выдачи временный файл удаляется.

[Отчёт](REPORT.md) · [Презентация](slides.pdf) · [ТЗ проекта](https://github.com/RuslanAllayarov/ir-course-hse-2026/blob/main/project/README.md)
