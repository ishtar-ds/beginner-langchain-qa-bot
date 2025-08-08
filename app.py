#!/usr/bin/env python3
import os
import sys
from dotenv import load_dotenv, find_dotenv
from typing import Dict

from langchain_openai import ChatOpenAI
from langchain_core.prompts import ChatPromptTemplate, MessagesPlaceholder
from langchain_core.output_parsers import StrOutputParser
from langchain_core.chat_history import InMemoryChatMessageHistory
from langchain_core.runnables.history import RunnableWithMessageHistory


def build_chain(model: str | None = None, temperature: float = 0.2, system_prompt: str | None = None):
    """
    Build a simple Q&A chatbot chain with conversational memory using LangChain LCEL.

    - Model defaults to env OPENAI_MODEL or 'gpt-4o-mini'
    - Requires env OPENAI_API_KEY (and optional OPENAI_BASE_URL)
    """
    if not system_prompt:
        system_prompt = (
            "You are a helpful Q&A assistant. Be concise. If you don't know, say you don't know."
        )

    model = model or os.getenv("OPENAI_MODEL", "gpt-4o-mini")

    api_key = os.getenv("OPENAI_API_KEY")
    if not api_key:
        raise RuntimeError("Missing OPENAI_API_KEY. Create a .env with OPENAI_API_KEY=<your_key> or export it.")

    base_url = os.getenv("OPENAI_BASE_URL")  # optional, e.g., for Azure/OpenRouter/self-hosted

    llm = ChatOpenAI(
        model=model,
        temperature=temperature,
        api_key=api_key,
        base_url=base_url,
    )

    prompt = ChatPromptTemplate.from_messages([
        ("system", system_prompt),
        MessagesPlaceholder("history"),
        ("human", "{input}"),
    ])

    # LCEL chain: prompt -> llm -> parse to string
    chain = prompt | llm | StrOutputParser()

    # In-memory chat history per session id
    store: Dict[str, InMemoryChatMessageHistory] = {}

    def get_session_history(session_id: str) -> InMemoryChatMessageHistory:
        if session_id not in store:
            store[session_id] = InMemoryChatMessageHistory()
        return store[session_id]

    with_history = RunnableWithMessageHistory(
        chain,
        get_session_history,
        input_messages_key="input",
        history_messages_key="history",
    )

    return with_history


def chat_loop(with_history, session_id: str = "default") -> None:
    print("Simple Q&A Chatbot (LangChain + OpenAI)")
    print("Type 'exit' or 'quit' to stop.\n")
    while True:
        try:
            user = input("You: ").strip()
        except (EOFError, KeyboardInterrupt):
            print("\nBye.")
            break

        if user.lower() in {"exit", "quit"}:
            print("Bye.")
            break
        if not user:
            continue

        try:
            response = with_history.invoke(
                {"input": user},
                config={"configurable": {"session_id": session_id}},
            )
            print(f"Bot: {response}\n")
        except Exception as e:
            print(f"Error: {e}", file=sys.stderr)


def main() -> None:
    # Load .env preferring the current working directory (where you run the script)
    # This avoids picking up an empty .env sitting next to the script.
    env_path = find_dotenv(usecwd=True)
    if env_path:
        load_dotenv(env_path)
    else:
        load_dotenv()  # fallback to default search

    model = os.getenv("OPENAI_MODEL", "gpt-4o-mini")
    session_id = os.getenv("SESSION_ID", "default")
    system_prompt = os.getenv("SYSTEM_PROMPT")

    with_history = build_chain(model=model, system_prompt=system_prompt)
    chat_loop(with_history, session_id=session_id)


if __name__ == "__main__":
    main()
