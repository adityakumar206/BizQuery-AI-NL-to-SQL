# BizQuery AI — Natural Language to SQL System

**Course:** IE 7265 Applied Generative AI | Northeastern University  


---

## Overview

BizQuery AI enables non-technical users to query structured 
business databases using plain English — no SQL knowledge required. 
The system translates natural language questions into executable 
SQL queries using GPT-4 and LangChain, with results displayed 
through an interactive Streamlit interface.

---

## Architecture

User Input → LangChain Prompt Template → GPT-4 → 
SQL Query → SQLite Database → Results → Streamlit UI

---

## Features

- Natural language to SQL translation using GPT-4
- Multi-turn conversational memory for follow-up queries
- Interactive Streamlit UI for real-time query execution
- Retail sales database for demonstration queries
- Prompt engineering with LangChain templates

---

## Tech Stack

| Component | Technology |
|---|---|
| LLM | GPT-4 (OpenAI API) |
| Orchestration | LangChain |
| Frontend | Streamlit |
| Database | SQLite |
| Language | Python |

---

## How to Run

```bash
pip install -r requirements.txt
streamlit run GenAI_Project_App_UI.py
```

Add your OpenAI API key to the environment:
```bash
export OPENAI_API_KEY=your_key_here
```

---

## Files

| File | Description |
|---|---|
| `GenAI_Project_App_UI.py` | Main Streamlit application |
| `Team9_BizQuery_AI_Final_Project.ipynb` | Full project notebook |
| `retail_sales.db` | SQLite demo database |
