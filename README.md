# 🏥 HealthRAG – AI-Powered Healthcare PDF Chatbot

HealthRAG is an AI-powered chatbot that uses Retrieval-Augmented Generation (RAG) to answer healthcare-related questions from uploaded medical PDF documents.

It retrieves relevant information from the knowledge base and generates context-based responses using an AI language model.

## ✨ Features

- Ask questions about healthcare documents.
- Upload and process healthcare PDF files.
- Extract and split document content into smaller chunks.
- Generate embeddings for document retrieval.
- Retrieve relevant information based on user queries.
- Generate AI-powered answers using retrieved context.
- Use OpenRouter API for language model integration.

## 🛠️ Technologies Used

- Python
- Retrieval-Augmented Generation (RAG)
- Large Language Models (LLMs)
- OpenRouter API
- Embeddings
- PDF Processing
- Streamlit (if used in the application)

## 📂 Project Structure

```text
HealthRag/
│
├── data/                  # Healthcare PDF documents
├── utils/                 # Utility modules
├── app.py                 # Main application
├── build_knowledge.py     # Knowledge base creation
├── chunking.py            # Document chunking
├── config.py              # Configuration
├── embeddings.py           # Embedding generation
├── README.md
└── .gitignore
```

## ⚙️ Installation and Setup

1. Clone the repository:

   ```bash
   git clone https://github.com/velpurimahesh/HealthRag.git
   ```

2. Navigate to the project folder:

   ```bash
   cd HealthRag
   ```

3. Install the required dependencies:

   ```bash
   pip install -r requirements.txt
   ```

   If your repository does not contain a `requirements.txt` file, install the dependencies listed in your project configuration.

4. Configure your API key in the `.env` file:

   ```env
   OPENROUTER_API_KEY=your_api_key_here
   ```

5. Run the application using the command specified in your project setup.

## 🎯 Project Objective

The main objective of HealthRAG is to make healthcare information in PDF documents easier to access through a conversational AI interface.

## 👨‍💻 Developer

**Mahesh Babu Velpuri**

GitHub: [velpurimahesh](https://github.com/velpurimahesh)
