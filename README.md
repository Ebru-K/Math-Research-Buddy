# 📚 Math Research Buddy (by Ebru Kara)

Human-friendly Streamlit app that uses a small crew of AI helpers to answer math questions with sourced context.

---

## 🚀 Quick Start

```bash
pip install -r requirements.txt
streamlit run math_rag_crewai_app.py
```

Open the app, drop in your OpenAI API key, ask a question, and get a clear answer plus a short summary.

---

## What It Does

- Searches a local math notebook (RAG) before calling the model
- Uses a coordinator + four focused agents to plan, research, review, and summarize
- Learns your preferred style and tone from quick feedback buttons
- Keeps everything local: knowledge lives in `knowledge/`, feedback in `db/`

---

## How to Customize

- Add or edit `.txt` files in `knowledge/`, then delete `math_db/` to rebuild embeddings on the next run
- Pick your answer style (concise/balanced/detailed) and tone (neutral/friendly/academic) via the feedback section
- Tweak agent wording or thresholds in `math_rag_crewai_app.py` if you want a different personality

---

## Troubleshooting

- Dependencies: `pip install -r requirements.txt`
- Reset the vector DB: `Remove-Item -Recurse -Force math_db` (PowerShell)
- API key issues: make sure it starts with `sk-` and has credits

---

## Contact

Built and maintained by **Ebru Kara** — [github.com/Ebru-K](https://github.com/Ebru-K)

This is a personal project; feel free to fork and adapt.
