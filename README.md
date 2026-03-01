# 🎪 EventOps AI — Event Planning & Operations Explainer Bot

An AI-powered educational assistant for understanding event management planning, venue setup, coordination workflows, and event-day operations.

---

## 🚀 Quick Start

### 1. Install Dependencies

```bash
pip install -r requirements.txt
```

### 2. Run the Application

```bash
streamlit run app.py
```

### 3. Configure Credentials (in the sidebar)

| Credential | Where to Get |
|---|---|
| **Groq API Key** | [console.groq.com](https://console.groq.com) |
| **Astra DB Token** | [astra.datastax.com](https://astra.datastax.com) → Database → Connect |
| **Astra DB ID** | Astra Console → Database overview page |

### 4. Upload Documents & Start Asking!

---

## 🏗️ Architecture

```
User Question
     │
     ▼
Streamlit UI
     │
     ▼
HuggingFace MiniLM Embeddings
     │
     ▼
Astra DB (CassIO) — Semantic Search
     │ (top-4 relevant chunks)
     ▼
LangChain + Groq LLaMA-3-70B
     │
     ▼
Explanation Response + Source Citations
```

---

## ✨ Features

| Feature | Description |
|---|---|
| 📂 **Document RAG** | Upload PDFs → Chunk → Embed → Store in Astra DB |
| 💬 **Chat Interface** | Ask any event planning question |
| 👤 **Role-Based Guidance** | Organizer, Volunteer, Vendor, Security, Attendee |
| ⚡ **Quick Buttons** | One-click common queries |
| ✅ **Checklists** | Auto-generate event checklists |
| 📋 **Summarization** | Summarize uploaded documents |
| 🌍 **Multilingual** | English, Hindi, Telugu output |
| 📚 **Source Citations** | Shows which document/page each answer came from |
| 🛡️ **Safety Guardrails** | Explanation-only, no bookings/scheduling |
| ⚡ **Caching** | LLM, embeddings, vector store all cached |

---

## 📁 Recommended Documents to Upload

- Event planning manuals
- Venue setup guides
- Volunteer handbooks
- Safety & emergency protocols
- Event schedules & run-of-show documents
- Vendor management guides

---

## 🛡️ Safety Design

EventOps AI is designed to be **explanation-only**:
- ❌ Will NOT book venues or register attendees
- ❌ Will NOT approve vendors or make decisions  
- ❌ Will NOT give operational commands
- ✅ WILL explain processes, workflows, and procedures
- ✅ WILL provide educational content based on your documents

---

## 🧑‍💻 Tech Stack

- **LLM**: Groq API (LLaMA-3 70B)
- **Vector DB**: DataStax Astra DB via CassIO
- **Framework**: LangChain
- **Embeddings**: sentence-transformers/all-MiniLM-L6-v2
- **PDF Processing**: PyPDF (via LangChain)
- **UI**: Streamlit
- **Language**: Python

---

## 💡 Example Questions

- *"Explain the main stages of event planning"*
- *"What happens on event day operations?"*
- *"What are volunteer responsibilities?"*
- *"Generate a venue setup checklist"*
- *"What are emergency procedures at an event?"*
- *"Explain coordinator roles for a large conference"*

---

*Built for hackathon demonstration of safe, responsible Generative AI in event operations.*
