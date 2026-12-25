---
title: Ask classic books
emoji: 📚
colorFrom: indigo
colorTo: yellow
sdk: gradio
sdk_version: 5.50.0
python_version: 3.12.12
app_file: app.py
license: mit
short_description: Cited answers from 99 Project Gutenberg books
---

# Ask classic books

Questions are answered only from passages of 99 Project Gutenberg books, with citations.
They come from [GutenQA](https://huggingface.co/datasets/LumberChunker/GutenQA), leaving out one
sexually explicit novel.
The code is in [agentic-RAG-system](https://github.com/NicolaDiSalvatore/agentic-RAG-system).

Questions are sent to Groq to write the answer. This demo does not store or trace them.
There are hourly limits per visitor and in total. Once the daily language model budget is
spent, the demo quotes the retrieved passages instead.
