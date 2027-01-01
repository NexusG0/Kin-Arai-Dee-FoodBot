# 🍽️ Kin-Arai-Dee FoodBot

An AI-powered Thai & international food recommendation web application built with **Streamlit**, **LiteLLM**, and **SentenceTransformers**. Users can describe what they feel like eating in natural language to get structured, criteria-filtered recommendations via **LLM Function Calling**, or trigger an **embedding-based semantic recommender** when they have no idea what to eat.

Developed as a 4-person team project for **Course 204203**, Department of Computer Science, **Chiang Mai University**.

---

## ✨ Key Features

- **Multi-Model LLM Switching (LiteLLM):** Seamlessly switch between cloud LLM providers through a unified interface:
  - OpenAI `gpt-4o-mini`
  - Groq `llama-3.1-8b-instant`
  - Groq `llama-3.3-70b-versatile`
- **Two-Stage LLM Function Calling (`search_menu`):** Parses free-form user prompts (e.g., *"อยากกินอะไรแซ่บๆ ที่ไม่ใช่ทะเล"*, *"หาของกินคลีนๆ แคลอรี่ต่ำ"*) into structured tool parameters and queries a curated **105-dish JSON dataset** (`foodlist.json`) across:
  - `spicy` (boolean), `seafood` (boolean), `meat` (e.g., pork, chicken, shrimp)
  - `cuisine` (e.g., thai, japanese, healthy)
  - `green_level` (`vegetarian` / `vegan`)
  - `max_calories` (kcal upper bound)
  - Feeds matching dishes and calorie counts back to the LLM to synthesize a natural response.
- **Embedding-Based Semantic Recommendation (RAG):** Encodes menu descriptions from `menu.txt` with `SentenceTransformer` (`all-MiniLM-L6-v2`) using normalized embeddings and dot-score similarity (`@st.cache_resource` / `@st.cache_data`) to suggest meals with descriptions and images.

---

## 🏗️ Architecture & Flow

```text
User Prompt (Streamlit UI)
  ├──► [AI Mode] LiteLLM (OpenAI / Groq) with tool_choice="auto"
  │       └─► Calls local search_menu(...) on foodlist.json (105 dishes)
  │       └─► Returns filtered dishes + calories to LLM ─► Final recommendation
  │
  └──► [Quick Pick Mode] SentenceTransformer (all-MiniLM-L6-v2)
          └─► Dot-score similarity against cached menu embeddings (menu.txt)
          └─► Returns matched dish description + image
```

---

## 🛠️ Tech Stack

- **Frontend / App Framework:** [Streamlit](https://streamlit.io/)
- **LLM Orchestration & Providers:** [LiteLLM](https://www.litellm.ai/), OpenAI API, Groq API
- **Semantic Embeddings:** `sentence-transformers` (`all-MiniLM-L6-v2`)
- **Language & Config:** Python, `python-dotenv`, JSON structured dataset

---

## 🚀 Running Locally

1. **Create and activate a virtual environment:**

   ```bash
   # macOS / Linux
   python3 -m venv .venv
   source .venv/bin/activate

   # Windows
   python3 -m venv .venv
   .venv\Scripts\activate
   ```

2. **Install dependencies:**

   ```bash
   pip install -r requirements.txt
   ```

3. **Configure environment variables:** Create a `.env` file in the project root with your API keys:

   ```env
   OPENAI_API_KEY=your_openai_api_key
   GROQ_API_KEY=your_groq_api_key
   ```

4. **Run the application:**

   ```bash
   streamlit run streamlit_app.py
   ```
   *(Or run `streamlit run local_app.py` for the local variant.)*

---

## 👥 Project Contributors

| Student ID | Name | GitHub | Role |
| :--- | :--- | :--- | :--- |
| 670510729 | Suvisit Kitchon | [@NexusG0](https://github.com/NexusG0) | Backend Developer, Code Integration |
| 670510727 | Siriwat Tidsuksai | [@siriwat951](https://github.com/siriwat951) | Backend Developer, Tester |
| 670510652 | Nawat Watthanawong | [@Vector033](https://github.com/Vector033) | Backend Developer, Slide Presentation |
| 670510731 | Sahapan Lankapin | [@aomaomnoob](https://github.com/aomaomnoob) | Backend Developer, Menu Dataset (`foodlist.json`) |
