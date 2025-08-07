import os
import groq
from flask import current_app
from dotenv import load_dotenv

# --- Load environment variables ---
load_dotenv()


# --- GROQ API Initialization ---
def initialize_groq_client():
    """Initializes the Groq client with the API key from environment variables."""
    api_key = os.getenv("GROQ_API_KEY")
    if not api_key:
        try:
            current_app.logger.error("GROQ_API_KEY not found in environment variables.")
        except RuntimeError:
            print("ERROR: GROQ_API_KEY not found. Please set it in your .env file.")
        return None
    return groq.Client(api_key=api_key)


# --- Keyword Extraction for Recommendations ---
def extract_keywords(message):
    """Extracts keywords from a user's message, ignoring common words."""
    ignore_words = {
        "book",
        "books",
        "recommend",
        "suggest",
        "me",
        "some",
        "please",
        "can",
        "you",
        "a",
        "an",
        "the",
        "for",
        "about",
        "of",
        "is",
        "are",
    }
    return [word for word in message.lower().split() if word not in ignore_words]


# --- AI-Powered General Book Suggestions ---
def generate_ai_suggestion(keywords, client):
    """Generates general book recommendations based on keywords."""
    try:
        prompt = (
            f"Suggest 3-5 popular books about {', '.join(keywords)}. "
            "Format each suggestion as: '- [Title] by [Author] (Reason for recommendation)'. "
            "Provide only the list."
        )
        response = client.chat.completions.create(
            messages=[
                {
                    "role": "system",
                    "content": "You are a book recommendation assistant.",
                },
                {"role": "user", "content": prompt},
            ],
            model="llama3-8b-8192",  # Changed back to the correct, working model
            temperature=0.7,
            max_tokens=512,
        )
        return response.choices[0].message.content
    except Exception as e:
        current_app.logger.error(f"Groq API error (recommendation): {e}")
        # Restored original error handling
        return "I couldn't come up with any recommendations right now."


# --- RAG-Based Response Generation ---
def generate_rag_response(context, question, client):
    """
    Generates a response using the Groq LLM based on the user's question and retrieved context.
    """
    try:
        prompt = f"""
        You are an intelligent library assistant. Your task is to answer the user's question based *only* on the provided context from a book.
        - Analyze the context and the user's question carefully.
        - Formulate a concise and direct answer. For example, if the user asks for a quiz, create a quiz from the context.
        - If the information needed to answer the question is not in the context, you MUST respond with: "I'm sorry, I couldn't find information about that in the provided text."
        - Do not use any external knowledge or make up information.
        CONTEXT FROM THE BOOK:
        ---
        {context}
        ---
        USER'S QUESTION:
        "{question}"
        """
        response = client.chat.completions.create(
            messages=[
                {
                    "role": "system",
                    "content": "You are a helpful library assistant that answers questions using only the provided context from a book.",
                },
                {"role": "user", "content": prompt},
            ],
            model="llama3-8b-8192",  # Changed back to the correct, working model
            temperature=0.2,
            max_tokens=1024,
        )
        return response.choices[0].message.content
    except Exception as e:
        current_app.logger.error(f"Groq API error (RAG response): {e}")
        # Restored original error handling
        return "I'm having trouble connecting to my knowledge base at the moment. Please try again."


# --- Main Chatbot Logic ---
def generate_response(user_message, book_title=None, vector_stores=None):
    """
    Determines the type of user request and provides an appropriate response.
    """
    user_message_lower = user_message.lower().strip()

    if not user_message_lower:
        return "Please ask a question."

    greetings = {"hi", "hello", "hey"}
    if user_message_lower in greetings:
        return "Hello! I'm your library assistant. Ask me for book recommendations or select a book to ask questions about its content."

    if "hours" in user_message_lower:
        return "Our library is open Mon-Fri 9AM-8PM, and Sat-Sun 10AM-5PM."

    client = initialize_groq_client()
    if not client:
        return "My AI services are currently unavailable. Please try again later."

    if book_title and vector_stores:
        store = vector_stores.get(book_title.lower())
        if store:
            docs = store.similarity_search(user_message, k=5)
            if docs:
                context = "\n\n".join([d.page_content for d in docs])
                return generate_rag_response(context, user_message, client)
            else:
                return f"I couldn't find any relevant sections in '{book_title}' to answer your question. Try rephrasing it."
        else:
            return f"It seems there's no searchable content for '{book_title}'. Please ensure a PDF has been uploaded and processed."

    if "recommend" in user_message_lower or "suggest" in user_message_lower:
        keywords = extract_keywords(user_message)
        if not keywords:
            return "Of course! What topics or genres are you interested in? (e.g., 'suggest science fiction books')"

        suggestions = generate_ai_suggestion(keywords, client)
        return (
            f"Here are some recommendations for you:\n{suggestions}"
            if suggestions
            else "I couldn't come up with any recommendations right now."
        )

    return "I can help with general book recommendations. To ask questions about a specific book's content, please select it from the dropdown menu first."
